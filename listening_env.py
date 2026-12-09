"""
Gymnasium environment for the listening-session problem.

Each step the agent picks one of K candidate tracks. A hidden simulated
listener either listens or skips it. The tracks are real Spotify audio
features. There are no real skip labels, so the listener's behavior is an
assumed model (see the README).
"""

import ast
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

FEATURE_COLS = [
    "valence", "acousticness", "danceability", "energy",
    "instrumentalness", "liveness", "loudness", "speechiness", "tempo",
]
F = len(FEATURE_COLS)

# Listener types. Each one is just a different set of numbers for the
# fatigue and skip formulas. We train on "default" and test on the others.
LISTENER_TYPES = {
    # normal listener: repeats make them a bit tired
    "default": dict(fatigue_decay=0.85, fatigue_boost=0.35,
                    a=-1.6, b=2.5, c=1.0, d=0.5),
    # gets bored fast
    "novelty_seeking": dict(fatigue_decay=0.90, fatigue_boost=0.55,
                            a=-1.6, b=2.5, c=1.6, d=1.0),
    # likes repeats, no fatigue at all
    "repetition_tolerant": dict(fatigue_decay=0.85, fatigue_boost=0.0,
                                a=-1.6, b=2.5, c=0.0, d=-0.5),
}

# the agent's fatigue guess always uses the default listener's numbers
NOMINAL = LISTENER_TYPES["default"]


def _first_artist(s):
    # the artists column looks like "['A', 'B']", we only keep the first one
    try:
        return ast.literal_eval(s)[0]
    except Exception:
        return str(s)


class ListeningSessionEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, catalog, listener_type="default", k=10, max_len=40,
                 reward_mode="skip_only", session_bonus=0.1, seed=0):
        super().__init__()
        assert reward_mode in ("skip_only", "session_bonus")
        self.k = k
        self.max_len = max_len
        self.reward_mode = reward_mode
        self.session_bonus = session_bonus
        self.listener_type = listener_type
        self.params = LISTENER_TYPES[listener_type]
        self.rng = np.random.default_rng(seed)

        # normalized features, and unit-length copies for cosine similarity
        z_cols = [f"{c}_z" for c in FEATURE_COLS]
        self.Z = catalog[z_cols].to_numpy(dtype=np.float32)
        self.Zn = self.Z / (np.linalg.norm(self.Z, axis=1, keepdims=True) + 1e-8)
        self.genre = catalog["pseudo_genre"].to_numpy(dtype=int)
        self.n_clusters = int(self.genre.max()) + 1
        self.artist = pd.factorize(catalog["artists"].map(_first_artist))[0]
        self.n_tracks = len(catalog)

        self.action_space = spaces.Discrete(k)
        # observation = candidates (K*F) + recent mean (F) + taste estimate (F)
        #               + 6 extra numbers
        obs_dim = k * F + 2 * F + 6
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)

    # ---- helper functions ----

    def _sample_candidates(self):
        self.cand = self.rng.choice(self.n_tracks, size=self.k, replace=False)

    def _affinity(self, idx):
        # how much the hidden listener likes this track (0 to 1 ish)
        cos = float(self.Zn[idx] @ self.taste_n)
        g = self.genre_pref[self.genre[idx]]
        return 0.7 * (cos + 1) / 2 + 0.3 * g

    def _sim_to_recent(self, idx):
        # how similar this track is to the last 3 played
        if not self.history:
            return 0.0
        sims = (self.Zn[self.history[-3:]] @ self.Zn[idx] + 1) / 2
        return float(sims.mean())

    def _obs(self):
        recent = self.history[-3:]
        if recent:
            recent_mean = self.Z[recent].mean(axis=0)
        else:
            recent_mean = np.zeros(F, dtype=np.float32)
        # taste estimate: +features for listens, -features for skips
        taste_est = self.taste_acc / (len(self.history) + 1)
        # last 3 outcomes (1 = listened, 0 = skipped, -1 = nothing yet)
        outs = [-1.0] * 3
        for i, o in enumerate(self.outcomes[-3:][::-1]):
            outs[i] = float(o)
        extra = np.array(outs + [self.consec_skips, self.t / self.max_len,
                                 self.fatigue_proxy], dtype=np.float32)
        return np.concatenate([self.Z[self.cand].ravel(), recent_mean,
                               taste_est, extra]).astype(np.float32)

    # ---- gym functions ----

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        # new random listener every episode (hidden from the agent)
        taste = self.rng.normal(0, 1, size=F)
        self.taste_n = (taste / np.linalg.norm(taste)).astype(np.float32)
        pref = self.rng.dirichlet(np.ones(self.n_clusters) * 2.0)
        self.genre_pref = pref / pref.max()
        self.fatigue = 0.0          # true fatigue (hidden)
        self.fatigue_proxy = 0.0    # the agent's own guess at fatigue
        self.history = []
        self.outcomes = []
        self.taste_acc = np.zeros(F, dtype=np.float32)
        self.consec_skips = 0
        self.t = 0
        self._sample_candidates()
        return self._obs(), {}

    def step(self, action):
        p = self.params
        idx = int(self.cand[action])
        aff = self._affinity(idx)
        sim = self._sim_to_recent(idx)

        # fatigue goes up with similar tracks and fades over time
        self.fatigue = p["fatigue_decay"] * self.fatigue + p["fatigue_boost"] * sim
        self.fatigue_proxy = (NOMINAL["fatigue_decay"] * self.fatigue_proxy
                              + NOMINAL["fatigue_boost"] * sim)

        # chance of skipping
        x = p["a"] - p["b"] * aff + p["c"] * self.fatigue + p["d"] * sim
        p_skip = 1.0 / (1.0 + np.exp(-x))
        skipped = bool(self.rng.random() < p_skip)

        self.consec_skips = self.consec_skips + 1 if skipped else 0
        self.taste_acc += (-1.0 if skipped else 1.0) * self.Z[idx]
        self.history.append(idx)
        self.outcomes.append(0 if skipped else 1)
        self.t += 1

        reward = -1.0 if skipped else 1.0
        if self.reward_mode == "session_bonus":
            reward += self.session_bonus

        # listener can quit after skips or when very tired
        p_quit = min(0.9, 0.01 + 0.12 * self.consec_skips
                     + 0.10 * max(0.0, self.fatigue - 1.0))
        terminated = bool(self.rng.random() < p_quit)
        truncated = self.t >= self.max_len

        self._sample_candidates()
        info = dict(skipped=skipped, p_skip=p_skip, affinity=aff,
                    fatigue=self.fatigue, genre=int(self.genre[idx]),
                    artist=int(self.artist[idx]), track=idx)
        return self._obs(), reward, terminated, truncated, info
