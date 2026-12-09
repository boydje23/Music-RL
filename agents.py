"""
RL agents: tabular Q-learning, tabular SARSA, and a DQN (PyTorch).

Problem: the K candidates change every step, so "action 3" has no fixed
meaning. So the agents score the candidates themselves:
  - tabular: each candidate is put in 1 of 9 groups, and the Q-table has one
    column per group
  - DQN: one small network scores each candidate (given the state), and the
    agent picks the best score
"""
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from listening_env import F

K = 10

# ----------------------------------------------------------------------
# Tabular agents
# ----------------------------------------------------------------------

# 9 abstract actions = (relation to recent genres) x (how well it matches taste)
N_REL = 3
N_RANK = 3
N_ACTIONS = N_REL * N_RANK
N_STATES = 4 * 3 * 3   # skips in last 3 x session progress x fatigue guess


def describe_candidates(env):
    """Put each candidate in a group. Returns the valid groups and, for each
    group, the best candidate (by taste estimate) to play if it is chosen."""
    taste_est = env.taste_acc / (len(env.history) + 1)
    scores = env.Zn[env.cand] @ taste_est

    # rank bucket: top 3 = 0, middle 4 = 1, bottom 3 = 2
    order = np.argsort(-scores)
    rank = np.empty(K, dtype=int)
    rank[order[:3]] = 0
    rank[order[3:7]] = 1
    rank[order[7:]] = 2

    last = env.history[-1:]
    earlier = env.history[-3:-1]
    best = {}
    for j in range(K):
        g = env.genre[env.cand[j]]
        if last and g == env.genre[last[0]]:
            rel = 0          # same genre as the last track
        elif any(g == env.genre[h] for h in earlier):
            rel = 1          # genre played a bit earlier
        else:
            rel = 2          # new genre
        group = rel * N_RANK + rank[j]
        if group not in best or scores[j] > scores[best[group]]:
            best[group] = j
    return best


def tab_state(env):
    skips = sum(1 for o in env.outcomes[-3:] if o == 0)       # 0 to 3
    prog = min(2, int(3 * env.t / env.max_len))               # early/mid/late
    f = env.fatigue_proxy
    fat = 0 if f < 0.5 else (1 if f < 1.0 else 2)             # low/mid/high
    return (skips * 3 + prog) * 3 + fat


def choose(q_row, valid, explore, eps, tau, rng):
    valid = np.array(valid)
    q = q_row[valid]
    if explore == "eps":
        if rng.random() < eps:
            return int(rng.choice(valid))
        best = np.flatnonzero(q == q.max())          # break ties randomly
        return int(valid[rng.choice(best)])
    # softmax (Boltzmann) exploration
    z = (q - q.max()) / tau
    p = np.exp(z)
    p /= p.sum()
    return int(rng.choice(valid, p=p))


def train_tabular(env, method, explore, episodes, seed, gamma=0.95, alpha=0.1):
    """method is 'q' or 'sarsa'. explore is 'eps' or 'softmax'.
    Returns the Q-table and a list of episode returns (for learning curves)."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((N_STATES, N_ACTIONS))
    curve = []
    decay_eps = int(0.7 * episodes)

    for ep in range(episodes):
        frac = min(1.0, ep / decay_eps)
        eps = 1.0 + frac * (0.05 - 1.0)       # 1.0 down to 0.05
        tau = 1.0 + frac * (0.05 - 1.0)       # 1.0 down to 0.05

        env.reset()
        s = tab_state(env)
        best = describe_candidates(env)
        a = choose(Q[s], list(best), explore, eps, tau, rng)
        done = False
        ep_ret = 0.0

        while not done:
            _, r, term, trunc, info = env.step(best[a])
            done = term or trunc
            ep_ret += r
            s2 = tab_state(env)
            best2 = describe_candidates(env)
            a2 = choose(Q[s2], list(best2), explore, eps, tau, rng)

            if term:
                target = r                      # real end of the session
            elif method == "q":
                target = r + gamma * max(Q[s2][g] for g in best2)
            else:                               # sarsa
                target = r + gamma * Q[s2][a2]
            Q[s][a] += alpha * (target - Q[s][a])

            s, best, a = s2, best2, a2
        curve.append(ep_ret)
    return Q, curve


def tabular_policy(Q):
    # greedy policy for evaluation
    def policy(env, obs, rng):
        best = describe_candidates(env)
        valid = np.array(list(best))
        g = int(valid[np.argmax(Q[tab_state(env)][valid])])
        return best[g]
    return policy


# ----------------------------------------------------------------------
# DQN
# ----------------------------------------------------------------------

class CandidateQNet(nn.Module):
    """Scores every candidate. The input for candidate j is: its features,
    the rest of the state, and two products (candidate x taste estimate,
    candidate x recent tracks) so the network can see "does this match"."""

    def __init__(self, hidden=64):
        super().__init__()
        in_dim = F + 24 + F + F
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs):
        B = obs.shape[0]
        cand = obs[:, :K * F].reshape(B, K, F)
        rest = obs[:, K * F:]                        # recent(9) taste(9) extra(6)
        recent = rest[:, :F].unsqueeze(1)
        taste = rest[:, F:2 * F].unsqueeze(1)
        rest_rep = rest.unsqueeze(1).expand(B, K, rest.shape[1])
        x = torch.cat([cand, rest_rep, cand * taste, cand * recent], dim=2)
        return self.net(x).squeeze(-1)               # shape (B, K)


def train_dqn(env, explore, episodes, seed, gamma=0.95, lr=1e-3, batch=64,
              buffer_size=50000, target_every=500, train_every=4, warmup=1000):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    q_net = CandidateQNet()
    target_net = CandidateQNet()
    target_net.load_state_dict(q_net.state_dict())
    opt = torch.optim.Adam(q_net.parameters(), lr=lr)
    buf = deque(maxlen=buffer_size)

    curve = []
    steps = 0
    decay_eps = int(0.6 * episodes)

    for ep in range(episodes):
        frac = min(1.0, ep / decay_eps)
        eps = 1.0 + frac * (0.05 - 1.0)
        tau = 1.0 + frac * (0.1 - 1.0)

        obs, _ = env.reset()
        done = False
        ep_ret = 0.0
        while not done:
            with torch.no_grad():
                q = q_net(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
            if explore == "eps":
                a = int(rng.integers(K)) if rng.random() < eps else int(np.argmax(q))
            else:
                z = (q - q.max()) / tau
                p = np.exp(z)
                p /= p.sum()
                a = int(rng.choice(K, p=p))

            obs2, r, term, trunc, _ = env.step(a)
            done = term or trunc
            ep_ret += r
            # only a real session end stops bootstrapping (not the time limit)
            buf.append((obs, a, r, obs2, float(term)))
            obs = obs2
            steps += 1

            if len(buf) >= warmup and steps % train_every == 0:
                batch_data = random.sample(buf, batch)
                o, act, rew, o2, d = map(np.array, zip(*batch_data))
                o = torch.from_numpy(o)
                o2 = torch.from_numpy(o2)
                act = torch.from_numpy(act).long()
                rew = torch.from_numpy(rew).float()
                d = torch.from_numpy(d).float()

                q_sa = q_net(o).gather(1, act.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    next_q = target_net(o2).max(dim=1).values
                    y = rew + gamma * (1 - d) * next_q
                loss = nn.functional.smooth_l1_loss(q_sa, y)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(q_net.parameters(), 10.0)
                opt.step()

            if steps % target_every == 0:
                target_net.load_state_dict(q_net.state_dict())
        curve.append(ep_ret)
    return q_net, curve


def dqn_policy(q_net):
    def policy(env, obs, rng):
        with torch.no_grad():
            q = q_net(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
        return int(np.argmax(q))
    return policy
