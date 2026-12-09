"""
Environment-difficulty experiment: what if fatigue matters much more?

If the agents only failed because the difference between good and bad play was
tiny compared to the noise, they should learn when the difference is bigger.
Here we train AND test on a "strong_fatigue" listener (repeats hurt a lot).

Usage: python run_strong.py        (about 4 min)
"""
import json
import time
from multiprocessing import Pool

import numpy as np
import torch

import listening_env
from agents import train_tabular, tabular_policy, train_dqn, dqn_policy
from baselines import POLICIES
from evaluate import evaluate
from listening_env import ListeningSessionEnv
from run_experiments import get_catalog, SEEDS, TAB_EPISODES, DQN_EPISODES, EVAL_EPISODES

# register the new listener type (the main experiments do not use it)
listening_env.LISTENER_TYPES["strong_fatigue"] = dict(
    fatigue_decay=0.85, fatigue_boost=0.6, a=-1.6, b=2.5, c=3.0, d=1.0)
LT = "strong_fatigue"


def run_job(job):
    method, seed = job
    torch.set_num_threads(1)
    cat, pop = get_catalog()
    env = ListeningSessionEnv(cat, LT, seed=seed)
    start = time.time()
    if method == "dqn":
        net, _ = train_dqn(env, "eps", DQN_EPISODES, seed)
        policy = dqn_policy(net)
    else:
        Q, _ = train_tabular(env, method, "eps", TAB_EPISODES, seed)
        policy = tabular_policy(Q)
    res = evaluate(ListeningSessionEnv(cat, LT, seed=seed), policy, seed, EVAL_EPISODES, pop)
    print(f"done {method:5s} seed {seed} ({time.time() - start:.0f}s) return {res['ret']:.2f}",
          flush=True)
    return dict(method=method, seed=seed, results=res)


if __name__ == "__main__":
    cat, pop = get_catalog()
    base = []
    for name in ["random", "genre_rule", "oracle_greedy", "oracle_diverse"]:
        for s in SEEDS:
            r = evaluate(ListeningSessionEnv(cat, LT, seed=s), POLICIES[name], s, EVAL_EPISODES, pop)
            base.append(dict(method=name, seed=s, results=r))
        print(name, round(np.mean([b["results"]["ret"] for b in base if b["method"] == name]), 2),
              flush=True)

    jobs = [(m, s) for m in ["dqn", "q", "sarsa"] for s in SEEDS]
    with Pool(2) as pool:
        runs = list(pool.imap_unordered(run_job, jobs))
    json.dump(dict(baselines=base, runs=runs), open("results/strong.json", "w"))
    print("saved results/strong.json")
