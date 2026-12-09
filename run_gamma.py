"""
Controlled experiment on the discount factor (gamma), plus a noise measurement.

Why: in the main results the agents did not beat random. Our guess is that the
real differences between actions are tiny compared to the noise in the returns.
A smaller gamma makes the returns less noisy, so if the guess is right it should help.

Usage: python run_gamma.py          (about 5 min)
"""
import json
import time
from multiprocessing import Pool

import numpy as np
import torch

from agents import train_tabular, tabular_policy, train_dqn, dqn_policy
from baselines import POLICIES
from run_experiments import get_catalog, eval_everywhere, SEEDS, TAB_EPISODES, DQN_EPISODES, EVAL_EPISODES
from listening_env import ListeningSessionEnv


def run_job(job):
    method, gamma, seed = job
    torch.set_num_threads(1)
    cat, pop = get_catalog()
    env = ListeningSessionEnv(cat, "default", seed=seed)
    start = time.time()
    if method == "dqn":
        net, _ = train_dqn(env, "eps", DQN_EPISODES, seed, gamma=gamma)
        policy = dqn_policy(net)
    else:
        Q, _ = train_tabular(env, method, "eps", TAB_EPISODES, seed, gamma=gamma)
        policy = tabular_policy(Q)
    res = eval_everywhere(policy, cat, pop, seed, EVAL_EPISODES)
    print(f"done {method:5s} gamma {gamma} seed {seed} ({time.time() - start:.0f}s) "
          f"default return {res['default']['ret']:.2f}", flush=True)
    return dict(method=method, gamma=gamma, seed=seed, results=res)


def noise_check():
    """How big is the noise compared to the real difference between policies?"""
    cat, pop = get_catalog()
    out = {}
    for name in ["random", "genre_rule"]:
        env = ListeningSessionEnv(cat, "default", seed=0)
        rng = np.random.default_rng(0)
        rets, steps = [], 0
        step_rewards = []
        for ep in range(1000):
            obs, _ = env.reset(seed=900000 + ep)
            done, ret = False, 0
            while not done:
                obs, r, term, trunc, info = env.step(POLICIES[name](env, obs, rng))
                done = term or trunc
                ret += r
                step_rewards.append(r)
            rets.append(ret)
        out[name] = dict(mean_return=float(np.mean(rets)), std_return=float(np.std(rets)),
                         mean_step_reward=float(np.mean(step_rewards)),
                         std_step_reward=float(np.std(step_rewards)))
    return out


if __name__ == "__main__":
    noise = noise_check()
    print("noise check:", json.dumps(noise, indent=1), flush=True)

    jobs = [("dqn", 0.8, s) for s in SEEDS]
    jobs += [(m, g, s) for m in ["q", "sarsa"] for g in [0.5, 0.8] for s in SEEDS]
    with Pool(2) as pool:
        rows = list(pool.imap_unordered(run_job, jobs))
    json.dump(dict(noise=noise, runs=rows), open("results/gamma.json", "w"))
    print("saved results/gamma.json")
