"""
Sanity check for the environment, run before any RL.

What we expect to see:
  - random < genre_rule < oracle_diverse for the default listener
  - for the repetition-tolerant listener (no fatigue), oracle_greedy >= oracle_diverse
If that is not true, the environment is not testing sequential decisions.

Usage: python sanity_check.py
"""
import numpy as np
from baselines import POLICIES
from catalog import build_catalog
from evaluate import evaluate
from listening_env import ListeningSessionEnv, LISTENER_TYPES

CSV = "data/data.csv"

if __name__ == "__main__":
    cat = build_catalog(CSV, n_tracks=400, n_clusters=8, seed=0)
    pop = cat["popularity"].to_numpy()
    seeds = [0, 1, 2]
    for lt in LISTENER_TYPES:
        print(f"\n=== listener: {lt} ===")
        print(f"{'policy':20s} {'skip':>6s} {'length':>7s} {'return':>8s} {'art_ent':>8s}")
        for name, pol in POLICIES.items():
            rows = []
            for s in seeds:
                env = ListeningSessionEnv(cat, listener_type=lt, seed=s)
                rows.append(evaluate(env, pol, s, n_episodes=200, popularity=pop))
            m = {k: np.mean([r[k] for r in rows]) for k in rows[0]}
            print(f"{name:20s} {m['skip']:6.3f} {m['length']:7.1f} {m['ret']:8.2f} {m['art_ent']:8.2f}")
