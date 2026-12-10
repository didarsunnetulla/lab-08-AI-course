# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Fee and seed | Saved | The fee rebuilds the shop settings. The seed identifies the run and is checked on resume. |
| Initial step size, half-life, and exploration probability | Saved | Continuing with the same settings preserves how the agent learns and explores. |
| Learned Q values | Saved for legal orders | They carry forward what the agent has learned. The shop's legality mask supplies `-inf` for orders that exceed capacity. |
| Visits for each legal stock and order pair | Saved | The next step size depends on how often that pair has already been updated. |
| Total days trained | Saved | It is reported by `evaluate` and checked against the visit counts and the day within the episode. |
| Stock, day within the episode, and demand generator state | Saved through `InventoryEnv.get_state()` | These determine the observation, the next demand draw, and when to reset the shop. |
| Exploration generator state | Saved | The next random draw determines whether to explore and which order to pick when exploring. |
| Format version | Saved | The reader checks how the stored fields should be interpreted. |
| Shop defaults, discount factor, and legality mask | Recomputed from the program and saved fee | They are fixed by the model and the lab contract. |
| Greedy policy, score, optimum, regret, and Q digest | Recomputed by `evaluate` | They are derived from the current Q table and shop model. The optimum comes from value iteration. |

Replay would take one shop step and one Q update for every day already trained before reaching the next new day. Even with the same seed, replay depends on the original learning settings, shop rules, random streams, and update order. A change in any of those could turn the seed into a different training history. A checkpoint lets the program start from the saved stock and generator positions and do work proportional to the new days.

At fee `200` and seed `7`, `evaluate` reported `days_trained` of `137` for the first checkpoint. After resuming, it reported `3000` days, a score of `5929.960366764378`, an optimum of `6065.478214693592`, and regret of `135.51784792921444` tenge. The uninterrupted run printed the same evaluation, including `q_sha256` of `560f0993fd42ca802b53599e75a62b2303298bdcd49d640f14a44a7acae94d13`. The checkpoint files also matched byte for byte.

With the same fee and day budget, `compare` reported `n_seeds` of `3`. Mean regret was `983.2682699422103` tenge for the order-up-to sweep, `0.0` for value iteration, and `566.1801403258914` for Q-learning. Q-learning had a score standard deviation of `222.80583972877596` tenge across those seeds.

## 2. Tools and storage

| Choice | Alternative considered | Why |
|---|---|---|
| Versioned JSON checkpoint | NumPy compressed archive | JSON can store the settings and both generator states alongside the tables and is easy to inspect. The program writes only legal Q values and encodes an infinite half-life as a string so the file stays valid JSON. |
| `argparse` | Click | The standard library covers subcommands, typed arguments, and usage errors without an extra dependency. |
| `unittest` | pytest | The standard library supplies test discovery, subtests for split points, and mocks to count shop steps and simulate a write failure. |
| Exact NumPy pin in `requirements.txt` | `uv.lock` | A single dependency can be pinned directly, and both the local virtual environment and CI install it using the same pip command. |
| GitHub Actions | A local test script | Actions uses a clean runner on every push and shows the result on the pull request. It runs the same test command as the README. |

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Missing, truncated, malformed, or unsupported checkpoint | Exits with an error on standard error and no traceback. A failed resume leaves the output path untouched. | `test_evaluate_rejects_missing_and_invalid_checkpoints`, `test_bad_resume_does_not_create_output` |
| Missing required argument or out-of-range option | Exits with an error that names the argument and leaves the output path untouched. | `test_rejects_invalid_arguments` |
| Resume settings disagree with the checkpoint | Names the mismatched option on standard error and preserves the original checkpoint, including when it is also the output. | `test_resume_rejects_mismatched_settings_without_overwriting` |
| Replacing the output file fails | Keeps the previous checkpoint and removes the temporary file. The CLI reports the write error and exits. | `test_failed_replacement_leaves_existing_checkpoint` |

Concurrent training jobs targeting the same output can each write a complete checkpoint. The last successful replacement wins. Preventing lost progress would require coordination such as a lock covering the read, training, and replacement, or checking that the source revision still matches before publishing under a lock.

## 4. AI-use declaration

OpenAI Codex ported the learner functions from my completed Lab 07 notebook, implemented the Lab 08 training loop, checkpoint handling and CLI, and wrote the tests, dependency pin, workflow, README, and this design draft. It ran the tests and the training, evaluation, and comparison commands and transcribed their outputs for the evidence above. The course supplied `lab08_core.py`, which was kept as provided.
