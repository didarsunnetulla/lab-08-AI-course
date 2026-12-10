"""Versioned JSON checkpoints and atomic replacement."""

import json
from math import isinf
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask

from .training import Settings, TrainingRun

FORMAT_VERSION = 1


def save_checkpoint(path: Path, run: TrainingRun) -> None:
    mask = legal_mask(run.env.params)
    settings = run.settings
    data = {
        "version": FORMAT_VERSION,
        "settings": {
            "fee": settings.fee,
            "seed": settings.seed,
            "alpha": settings.alpha,
            "half_life": "inf" if isinf(settings.half_life) else settings.half_life,
            "epsilon": settings.epsilon,
        },
        "days_trained": run.days_trained,
        "q": run.q[mask].tolist(),
        "visits": run.visits[mask].tolist(),
        "environment": run.env.get_state(),
        "agent_rng": run.agent_rng.bit_generator.state,
    }
    temporary_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                prefix=".shoplearn-", delete=False) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(data, temporary, allow_nan=False)
            temporary.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_checkpoint(path: Path) -> TrainingRun:
    try:
        with path.open(encoding="utf-8") as file:
            data = json.load(file)
        if type(data) is not dict or "version" not in data:
            raise ValueError("missing format version")
        if type(data["version"]) is not int or data["version"] != FORMAT_VERSION:
            raise ValueError("unsupported format version")
        return _restore(data)
    except FileNotFoundError as exc:
        raise ValueError(f"checkpoint '{path}' does not exist") from exc
    except (OSError, KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError(f"invalid checkpoint '{path}': {exc}") from exc


def _restore(data: dict) -> TrainingRun:
    stored = data["settings"]
    fee, seed = stored["fee"], stored["seed"]
    if any(type(value) is not int or value < 0 for value in (fee, seed)):
        raise ValueError("fee and seed must be non-negative integers")
    alpha, half_life, epsilon = stored["alpha"], stored["half_life"], stored["epsilon"]
    if half_life == "inf":
        half_life = float("inf")
    elif type(half_life) not in (int, float) or not 0 < half_life < float("inf"):
        raise ValueError("invalid half-life")
    if type(alpha) not in (int, float) or not 0 < alpha <= 1:
        raise ValueError("invalid alpha")
    if type(epsilon) not in (int, float) or not 0 <= epsilon <= 1:
        raise ValueError("invalid epsilon")
    settings = Settings(fee, seed, alpha, half_life, epsilon)

    days = data["days_trained"]
    if type(days) is not int or days < 1:
        raise ValueError("invalid day count")
    env = InventoryEnv(ShopParams(order_fixed_cost=fee))
    env_state = data["environment"]
    if (type(env_state["stock"]) is not int or type(env_state["day"]) is not int
            or env_state["day"] != days % env.params.horizon
            or (env_state["day"] == 0 and env_state["stock"] != env.params.start_stock)):
        raise ValueError("inconsistent environment state")
    _require_rng_state(env_state["rng"])
    env.set_state(env_state)
    agent_rng = np.random.default_rng(0)
    _require_rng_state(data["agent_rng"])
    agent_rng.bit_generator.state = data["agent_rng"]

    mask = legal_mask(env.params)
    size = int(mask.sum())
    q_values = _read_values(data["q"], size, "Q table")
    visit_values = _read_values(data["visits"], size, "visit counts")
    if any(value < 0 or not value.is_integer() for value in visit_values):
        raise ValueError("visit counts must be non-negative integers")
    if sum(int(value) for value in visit_values) != days:
        raise ValueError("visit counts do not match days trained")
    q = np.full(mask.shape, -np.inf)
    q[mask] = q_values
    visits = np.zeros(mask.shape)
    visits[mask] = visit_values
    return TrainingRun(settings, env, agent_rng, q, visits, days)


def _read_values(values: list, size: int, name: str) -> np.ndarray:
    if (type(values) is not list or len(values) != size
            or any(type(value) not in (int, float) for value in values)):
        raise ValueError(f"invalid {name}")
    array = np.asarray(values, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError(f"non-finite {name}")
    return array


def _require_rng_state(state: dict) -> None:
    if (state["bit_generator"] != "PCG64"
            or any(type(state["state"][key]) is not int or not 0 <= state["state"][key] < 2**128
                   for key in ("state", "inc"))
            or state["state"]["inc"] % 2 != 1
            or type(state["has_uint32"]) is not int or state["has_uint32"] not in (0, 1)
            or type(state["uinteger"]) is not int or not 0 <= state["uinteger"] < 2**32):
        raise ValueError("invalid random generator state")
