"""
Runs a policy for many episodes and collects the metrics.

Every method gets the same listeners: episode number i with seed s always uses
the same reset seed, so methods are compared under the same conditions.
"""
import numpy as np

EVAL_BASE = 100000


def artist_entropy(artists):
    # higher = plays are spread over more artists
    if not artists:
        return 0.0
    _, counts = np.unique(artists, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


def evaluate(env, policy, seed, n_episodes=300, popularity=None):
    rng = np.random.default_rng(seed)
    skips = plays = 0
    repeats = pairs = 0
    lengths, returns, ents, pops = [], [], [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=EVAL_BASE + seed * 1000 + ep)
        done = False
        n = n_skips = 0
        arts, genres = [], []
        while not done:
            a = policy(env, obs, rng)
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
            n += 1
            n_skips += info["skipped"]
            arts.append(info["artist"])
            genres.append(info["genre"])
            if popularity is not None:
                pops.append(popularity[info["track"]])
        skips += n_skips
        plays += n
        # how often a track is in the same genre as the one before it
        repeats += sum(1 for i in range(1, n) if genres[i] == genres[i - 1])
        pairs += max(0, n - 1)
        lengths.append(n)
        # return counted the same way for every reward mode: +1 listen, -1 skip
        returns.append(n - 2 * n_skips)
        ents.append(artist_entropy(arts))
    out = dict(skip=skips / plays, length=float(np.mean(lengths)),
               ret=float(np.mean(returns)), art_ent=float(np.mean(ents)),
               repeat=repeats / max(1, pairs))
    if popularity is not None:
        out["pop"] = float(np.mean(pops))
    return out
