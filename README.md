# ShopLearn

ShopLearn trains a tabular Q-learning policy for a simulated inventory shop. It saves a checkpoint and scores the resulting ordering policy against the model-based optimum.

## Install and run

From a fresh clone, run these commands from the repository root with Python 3.12.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Train and evaluate a policy, then compare the three Lab 07 strategies on the same shop.

```sh
python -m shoplearn train --fee 200 --days 137 --seed 7 --out shop.checkpoint.json
python -m shoplearn evaluate shop.checkpoint.json
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

`train` accepts `--alpha` (default `0.5`), `--half-life` (default `50`, or `inf` for a fixed step size), and `--epsilon` (default `0.2`). `evaluate` prints JSON containing the greedy order for each stock level, its discounted score, the optimum, the regret in tenge, and the SHA-256 of the Q table. `compare` prints JSON with the mean regret and score standard deviation for the order-up-to sweep, value iteration, and Q-learning.
