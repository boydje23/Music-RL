"""
Runs every experiment and saves the raw numbers to results/raw.json.

Experiments (all agents train on the "default" listener only):
  main         : Q-learning, SARSA, DQN with epsilon-greedy, skip-only reward
  exploration  : same three methods with softmax instead of epsilon-greedy
  reward       : same three methods trained with the session-bonus reward
Every trained agent is then tested on all 3 listener types, so the
"unseen listener" results come from the same runs.
Baselines are tested the same way. 3 seeds everywhere.

Usage:  python run_experiments.py            (full run, about 10-15 min)
        python run_experiments.py --quick    (tiny run, to check it works)
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import torch

from agents import train_tabular, tabular_policy, train_dqn, dqn_policy
from baselines import POLICIES
from catalog import build_catalog
from evaluate import evaluate
from listening_env import ListeningSessionEnv, LISTENER_TYPES

CSV = "data/data.csv"
SEEDS = [0, 1, 2]
TAB_EPISODES = 5000
DQN_EPISODES = 3000
EVAL_EPISODES = 500
QUICK = False


def get_catalog():
    # same catalog for every run (catalog seed is fixed at 0)
    cat = build_catalog(CSV, n_tracks=400, n_clusters=8, seed=0)
    return cat, cat["popularity"].to_numpy()


def eval_everywhere(policy, cat, pop, seed, n_eval):
    out = {}
    for lt in LISTENER_TYPES:
        env = ListeningSessionEnv(cat, listener_type=lt, seed=seed)
        out[lt] = evaluate(env, policy, seed, n_eval, pop)
    return out


def block_means(curve, size=100):
    c = np.array(curve)
    return [float(c[i:i + size].mean()) for i in range(0, len(c) - size + 1, size)]


def run_job(job):
    """One training run (one method, one exploration rule, one reward, one seed)."""
    exp, method, explore, reward_mode, seed = job
    torch.set_num_threads(1)
    cat, pop = get_catalog()
    n_eval = 50 if QUICK else EVAL_EPISODES
    env = ListeningSessionEnv(cat, "default", reward_mode=reward_mode, seed=seed)
    start = time.time()

    if method == "dqn":
        eps = 40 if QUICK else DQN_EPISODES
        net, curve = train_dqn(env, explore, eps, seed)
        policy = dqn_policy(net)
    else:
        eps = 100 if QUICK else TAB_EPISODES
        Q, curve = train_tabular(env, method, explore, eps, seed)
        policy = tabular_policy(Q)

    res = eval_everywhere(policy, cat, pop, seed, n_eval)
    print(f"done {exp:12s} {method:6s} {explore:8s} {reward_mode:13s} seed {seed} "
          f"({time.time() - start:.0f}s) default return {res['default']['ret']:.2f}",
          flush=True)
    return dict(exp=exp, method=method, explore=explore, reward_mode=reward_mode,
                seed=seed, results=res, curve=block_means(curve))


def run_baselines():
    cat, pop = get_catalog()
    n_eval = 50 if QUICK else EVAL_EPISODES
    rows = []
    for name, pol in POLICIES.items():
        for seed in SEEDS:
            rows.append(dict(exp="baseline", method=name, explore="-",
                             reward_mode="-", seed=seed,
                             results=eval_everywhere(pol, cat, pop, seed, n_eval),
                             curve=[]))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    QUICK = args.quick

    jobs = []
    for method in ["q", "sarsa", "dqn"]:
        for seed in SEEDS:
            jobs.append(("main", method, "eps", "skip_only", seed))
            jobs.append(("exploration", method, "softmax", "skip_only", seed))
            jobs.append(("reward", method, "eps", "session_bonus", seed))
    # slow DQN jobs first so the two workers stay busy
    jobs.sort(key=lambda j: j[1] != "dqn")

    os.makedirs("results", exist_ok=True)
    rows = run_baselines()
    with Pool(2, initializer=lambda: None) as pool:
        for row in pool.imap_unordered(run_job, jobs):
            rows.append(row)
            with open("results/raw.json", "w") as f:
                json.dump(rows, f)
    with open("results/raw.json", "w") as f:
        json.dump(rows, f)
    print("saved results/raw.json with", len(rows), "records")
