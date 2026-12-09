# Listening-Session Sequencing with RL

CSC 376/676 capstone. An RL agent picks the next track in a listening session. A simulated
listener gets tired of repetitive music and skips tracks. The agent has to keep the listener
happy for the whole session, not just the next track.

## Problem setup

| Part | Definition |
|---|---|
| Catalog | 400 real Spotify tracks (9 audio features each). Genres are made by clustering the features into 8 groups, because the dataset has no genre column. |
| Action | Pick 1 of K = 10 candidate tracks (the candidates are re-sampled every step). |
| Observation | Features of the 10 candidates, mean features of the last 3 tracks, a running taste estimate (built from listens and skips), last 3 outcomes, consecutive skips, session progress, and a fatigue guess. 114 numbers. |
| Hidden from the agent | The listener's taste vector, genre preferences, and true fatigue. |
| Reward | +1 for a listen, -1 for a skip. A variant adds +0.1 per step (session bonus). |
| Dynamics | Fatigue goes up when a track sounds like the recent ones and fades otherwise. Skip chance is a logistic function of taste match, fatigue, and similarity. The listener can quit after skips or when very tired. |
| Episode | One session. Ends when the listener quits or at 40 tracks. |
| Discount | gamma = 0.95 |

The hidden listener makes this a partially observable problem. We treat it as an MDP over the
engineered observation (taste estimate and fatigue guess) and test how well that works.

**Important limitation:** the dataset has no skip labels, so the fatigue and skip behavior is an
assumed model, not fit to real listeners. Results show what the agents learn about *this*
simulator. They do not show how real listeners behave.

## Methods

- Baselines: random, genre rule (avoid the last 2 genres), and a naive taste-estimate heuristic.
- Oracles (reference only, they see the hidden listener): greedy by true taste, and greedy by true taste while avoiding recent genres.
- Tabular Q-learning and SARSA. The 10 candidates are put into 9 groups (genre relation to recent tracks x taste-match rank), and the Q-table has one column per group.
- DQN (PyTorch). One small network scores each candidate given the state. Replay buffer, target network, Huber loss.
- Exploration: epsilon-greedy vs softmax.

## Experiments

All agents train on the **default** listener only.

1. Main comparison: Q-learning, SARSA, DQN vs baselines (default listener).
2. Exploration: epsilon-greedy vs softmax, for all three methods.
3. Reward design: skip-only vs skip + session bonus.
4. Unseen listeners: test on novelty-seeking and repetition-tolerant listeners.
5. Metrics beyond return: skip rate, session length, artist entropy, average popularity of played tracks, repeat rate.
6. Discount factor (`run_gamma.py`): gamma 0.5 and 0.8 vs 0.95, plus a noise measurement.
7. Environment difficulty (`run_strong.py`): a strong-fatigue listener, trained and tested on it.

Every comparison uses 3 seeds (0, 1, 2) and the same evaluation listeners for every method.

## How to reproduce

```bash
pip install -r requirements.txt
# put the Spotify audio-features file at data/data.csv  (170k Spotify Songs, ~30 MB, not committed)
python sanity_check.py              # checks the environment behaves as expected (~1 min)
python run_experiments.py           # full run, ~10-15 min on 2 CPU cores
python run_gamma.py                 # discount-factor experiment, ~5 min
python run_strong.py                # strong-fatigue experiment, ~4 min
python make_report.py               # tables and figures into results/
python run_experiments.py --quick   # tiny run to check the code works
```

Seeds: training seed s controls exploration, network init, and sampled listeners. The catalog
seed is fixed at 0. Evaluation uses fixed reset seeds so all methods face the same listeners.

## Files

| File | What it does |
|---|---|
| `catalog.py` | Builds the track catalog and pseudo-genres |
| `listening_env.py` | The Gymnasium environment and listener types |
| `baselines.py` | Baseline and oracle policies |
| `agents.py` | Tabular Q-learning, SARSA, and DQN |
| `evaluate.py` | Runs a policy and computes the metrics |
| `run_experiments.py` | Runs all experiments, saves `results/raw.json` |
| `run_gamma.py` | Discount-factor experiment and noise check |
| `run_strong.py` | Strong-fatigue (environment difficulty) experiment |
| `RESULTS.md` | Results summary, failure mode, requirement checklist |
| `make_report.py` | Makes `results/tables.md`, `tables.csv`, and the figures |
| `sanity_check.py` | Environment sanity check |

## Ethics, safety, and limits

- **Simulator validity.** Skip and fatigue behavior is assumed. A real deployment would need logged listening data and off-policy evaluation before any live test.
- **Engagement vs wellbeing.** Rewarding longer sessions can push a system toward manipulative engagement. The session-bonus variant shows how a reward choice changes behavior.
- **Popularity and artist exposure.** A policy can score well while mostly playing popular tracks and shutting out smaller artists. We track artist entropy and average popularity of played tracks for this reason.
- **Catalog bias.** The catalog is filtered to tracks with popularity >= 20, so it leans toward popular and newer music.
- **Misuse.** The same methods could be used to keep real people listening longer than they want to.
