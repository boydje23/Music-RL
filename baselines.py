"""
Baseline policies. Each one takes (env, obs, rng) and returns an action (0 to K-1).
"""
import numpy as np


def random_policy(env, obs, rng):
    return int(rng.integers(env.k))


def genre_rule(env, obs, rng):
    # pick randomly among candidates whose genre is not in the last 2 plays
    recent_g = {env.genre[i] for i in env.history[-2:]}
    ok = [a for a, i in enumerate(env.cand) if env.genre[i] not in recent_g]
    return int(rng.choice(ok)) if ok else int(rng.integers(env.k))


def heuristic_diverse(env, obs, rng):
    # uses only the agent's taste estimate, and avoids recent genres
    taste_est = env.taste_acc / (len(env.history) + 1)
    recent_g = {env.genre[i] for i in env.history[-3:]}
    scores = []
    for i in env.cand:
        s = float(env.Zn[i] @ taste_est)
        if env.genre[i] in recent_g:
            s -= 1.0
        scores.append(s)
    return int(np.argmax(scores))


# The two oracles peek at the hidden listener, so they are NOT real baselines.
# They are just reference points for how good a policy could be.

def oracle_greedy(env, obs, rng):
    return int(np.argmax([env._affinity(i) for i in env.cand]))


def oracle_diverse(env, obs, rng):
    recent_g = {env.genre[i] for i in env.history[-3:]}
    scores = [env._affinity(i) - (1.0 if env.genre[i] in recent_g else 0.0)
              for i in env.cand]
    return int(np.argmax(scores))


POLICIES = dict(random=random_policy, genre_rule=genre_rule,
                heuristic_diverse=heuristic_diverse,
                oracle_greedy=oracle_greedy, oracle_diverse=oracle_diverse)
