"""Command-line interface for the inventory learner."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from lab08_core import (
    ShopParams, compare_strategies, greedy_policy, legal_mask, run_value_iteration, score_policy,
)

from .checkpoint import load_checkpoint, save_checkpoint
from .learners import bellman_backup, epsilon_greedy, q_update
from .training import DEFAULT_ALPHA, DEFAULT_EPSILON, DEFAULT_HALF_LIFE, GAMMA, Settings, TrainingRun


def train(args: argparse.Namespace) -> None:
    if args.fee < 0 or args.seed < 0:
        raise ValueError("--fee and --seed must be non-negative")
    if args.days < 1:
        raise ValueError("--days must be at least 1")
    if args.alpha is not None and not 0 < args.alpha <= 1:
        raise ValueError("--alpha must be in (0, 1]")
    if args.half_life is not None and not args.half_life > 0:
        raise ValueError("--half-life must be positive")
    if args.epsilon is not None and not 0 <= args.epsilon <= 1:
        raise ValueError("--epsilon must be in [0, 1]")

    if args.resume is None:
        run = TrainingRun.start(Settings(
            fee=args.fee,
            seed=args.seed,
            alpha=DEFAULT_ALPHA if args.alpha is None else args.alpha,
            half_life=DEFAULT_HALF_LIFE if args.half_life is None else args.half_life,
            epsilon=DEFAULT_EPSILON if args.epsilon is None else args.epsilon,
        ))
    else:
        run = load_checkpoint(args.resume)
        for setting in ("fee", "seed", "alpha", "half_life", "epsilon"):
            supplied = getattr(args, setting)
            if supplied is not None and supplied != getattr(run.settings, setting):
                flag = setting.replace("_", "-")
                raise ValueError(f"--{flag} does not match the checkpoint")
    run.train(args.days)
    save_checkpoint(args.out, run)


def evaluate(args: argparse.Namespace) -> None:
    run = load_checkpoint(args.file)
    params = run.env.params
    policy = greedy_policy(run.q, legal_mask(params))
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    q_bytes = np.ascontiguousarray(run.q, dtype="<f8").tobytes()
    print(json.dumps({
        "days_trained": run.days_trained,
        "fee": run.settings.fee,
        "seed": run.settings.seed,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": policy.probs.argmax(axis=1).tolist(),
        "q_sha256": hashlib.sha256(q_bytes).hexdigest(),
    }, allow_nan=False))


def compare(args: argparse.Namespace) -> None:
    if args.fee < 0:
        raise ValueError("--fee must be non-negative")
    if args.days < 1:
        raise ValueError("--days must be at least 1")
    if args.n_seeds < 2:
        raise ValueError("--n-seeds must be at least 2")
    result = compare_strategies(
        ShopParams(order_fixed_cost=args.fee), GAMMA, backup=bellman_backup,
        choose_action=epsilon_greedy, update=q_update, q_steps=args.days,
        seeds=tuple(range(args.n_seeds)),
    )
    route_fields = ("route", "runs", "regret_mean", "score_sd")
    print(json.dumps({
        "fee": args.fee,
        "days": args.days,
        "n_seeds": args.n_seeds,
        "optimum": result.optimum,
        "routes": [{key: row[key] for key in route_fields} for row in result.rows()],
    }, allow_nan=False))


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m shoplearn", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="train and save a checkpoint")
    train_parser.add_argument("--fee", type=int, required=True)
    train_parser.add_argument("--days", type=int, required=True, help="days to train in this run")
    train_parser.add_argument("--seed", type=int, required=True)
    train_parser.add_argument("--out", type=Path, required=True)
    train_parser.add_argument("--resume", type=Path, help="continue from this checkpoint")
    train_parser.add_argument("--alpha", type=float)
    train_parser.add_argument("--half-life", type=float)
    train_parser.add_argument("--epsilon", type=float)
    train_parser.set_defaults(handler=train)

    evaluate_parser = commands.add_parser("evaluate", help="score the saved policy")
    evaluate_parser.add_argument("file", type=Path)
    evaluate_parser.set_defaults(handler=evaluate)

    compare_parser = commands.add_parser("compare", help="compare the three learning routes")
    compare_parser.add_argument("--fee", type=int, required=True)
    compare_parser.add_argument("--days", type=int, required=True)
    compare_parser.add_argument("--n-seeds", type=int, required=True)
    compare_parser.set_defaults(handler=compare)

    args = parser.parse_args()
    try:
        args.handler(args)
    except (OSError, ValueError, OverflowError, RuntimeError, np.linalg.LinAlgError) as exc:
        print(f"{args.command}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
