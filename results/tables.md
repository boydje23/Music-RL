## Table 1. Main comparison (default listener, epsilon-greedy, skip-only reward)

Mean ± std over 3 seeds. Return = listens minus skips per session. Art. entropy = spread of plays over artists. Avg. popularity = mean popularity (0-100) of played tracks. *Oracles see the hidden listener (reference only).

| Method | Return | Skip rate | Session length | Art. entropy | Avg. popularity |
|---|---|---|---|---|---|
| Random | 14.83 ± 0.22 | 0.161 ± 0.004 | 21.8 ± 0.3 | 2.79 ± 0.02 | 43.9 ± 0.1 |
| Genre rule | 15.81 ± 0.04 | 0.153 ± 0.001 | 22.8 ± 0.0 | 2.83 ± 0.01 | 43.9 ± 0.2 |
| Naive taste est. | 11.48 ± 0.21 | 0.183 ± 0.003 | 18.1 ± 0.2 | 2.56 ± 0.01 | 44.4 ± 0.3 |
| Q-learning | 14.43 ± 0.81 | 0.163 ± 0.005 | 21.4 ± 0.9 | 2.76 ± 0.06 | 44.0 ± 0.2 |
| SARSA | 14.84 ± 0.76 | 0.161 ± 0.003 | 21.9 ± 1.0 | 2.80 ± 0.04 | 43.9 ± 0.1 |
| DQN | 14.66 ± 1.04 | 0.160 ± 0.008 | 21.6 ± 1.0 | 2.71 ± 0.05 | 42.6 ± 1.0 |
| Oracle greedy* | 14.26 ± 0.28 | 0.130 ± 0.002 | 19.3 ± 0.5 | 2.59 ± 0.03 | 43.8 ± 0.2 |
| Oracle diverse* | 17.80 ± 0.21 | 0.126 ± 0.002 | 23.8 ± 0.2 | 2.85 ± 0.00 | 43.8 ± 0.2 |

## Table 2. Exploration strategy (default listener, return)

| Method | epsilon-greedy | softmax |
|---|---|---|
| Q-learning | 14.43 ± 0.81 | 15.35 ± 0.57 |
| SARSA | 14.84 ± 0.76 | 15.17 ± 0.63 |
| DQN | 14.66 ± 1.04 | 13.43 ± 0.48 |

## Table 3. Reward design (default listener, evaluated with the same listen/skip return)

| Method | Reward | Return | Skip rate | Session length |
|---|---|---|---|---|
| Q-learning | skip only | 14.43 ± 0.81 | 0.163 ± 0.005 | 21.4 ± 0.9 |
| Q-learning | skip + session bonus | 13.42 ± 0.41 | 0.172 ± 0.003 | 20.4 ± 0.4 |
| SARSA | skip only | 14.84 ± 0.76 | 0.161 ± 0.003 | 21.9 ± 1.0 |
| SARSA | skip + session bonus | 14.44 ± 0.86 | 0.163 ± 0.007 | 21.4 ± 0.9 |
| DQN | skip only | 14.66 ± 1.04 | 0.160 ± 0.008 | 21.6 ± 1.0 |
| DQN | skip + session bonus | 13.07 ± 1.95 | 0.174 ± 0.016 | 20.0 ± 2.1 |

## Table 4. Unseen listener types (trained on default listener only; return)

| Method | default (seen) | novelty-seeking (unseen) | repetition-tolerant (unseen) |
|---|---|---|---|
| Random | 14.83 ± 0.22 | 2.78 ± 0.13 | 26.81 ± 0.46 |
| Genre rule | 15.81 ± 0.04 | 3.05 ± 0.03 | 26.67 ± 0.42 |
| Naive taste est. | 11.48 ± 0.21 | 1.78 ± 0.16 | 27.14 ± 0.20 |
| Q-learning | 14.43 ± 0.81 | 2.39 ± 0.45 | 27.06 ± 0.30 |
| SARSA | 14.84 ± 0.76 | 3.16 ± 0.37 | 26.88 ± 0.27 |
| DQN | 14.66 ± 1.04 | 2.70 ± 0.49 | 26.79 ± 0.22 |
| Oracle greedy* | 14.26 ± 0.28 | 2.76 ± 0.06 | 29.24 ± 0.17 |
| Oracle diverse* | 17.80 ± 0.21 | 3.60 ± 0.09 | 28.24 ± 0.21 |

## Table 5. Repeat rate (share of tracks in the same genre as the previous one)

| Method | default | novelty-seeking | repetition-tolerant |
|---|---|---|---|
| Random | 0.162 ± 0.003 | 0.160 ± 0.005 | 0.163 ± 0.003 |
| Genre rule | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| Naive taste est. | 0.049 ± 0.007 | 0.040 ± 0.005 | 0.081 ± 0.003 |
| Q-learning | 0.102 ± 0.068 | 0.101 ± 0.127 | 0.139 ± 0.001 |
| SARSA | 0.089 ± 0.071 | 0.029 ± 0.028 | 0.109 ± 0.104 |
| DQN | 0.148 ± 0.034 | 0.145 ± 0.035 | 0.159 ± 0.033 |
| Oracle greedy* | 0.404 ± 0.008 | 0.410 ± 0.012 | 0.413 ± 0.004 |
| Oracle diverse* | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

## Table 6. Discount factor (default listener, return)

| Method | gamma = 0.5 | gamma = 0.8 | gamma = 0.95 |
|---|---|---|---|
| Q-learning | 14.35 ± 0.72 | 15.02 ± 0.40 | 14.43 ± 0.81 |
| SARSA | 14.37 ± 0.30 | 13.47 ± 0.56 | 14.84 ± 0.76 |
| DQN | not run | 14.80 ± 2.08 | 14.66 ± 1.04 |

Noise check (1000 sessions, default listener): random return 14.76 (std of a session 9.45); genre rule 15.56 (std 9.85). The gap between them is 0.80, about 0.08 standard deviations of a single session.

## Table 7. Strong-fatigue listener (trained and tested on it)

| Method | Return | Skip rate | Session length | Repeat rate |
|---|---|---|---|---|
| Random | 0.15 ± 0.07 | 0.489 ± 0.004 | 7.1 ± 0.1 | 0.163 ± 0.011 |
| Genre rule | 0.35 ± 0.07 | 0.477 ± 0.005 | 7.5 ± 0.0 | 0.000 ± 0.000 |
| Oracle greedy* | 0.06 ± 0.06 | 0.495 ± 0.004 | 6.5 ± 0.1 | 0.409 ± 0.010 |
| Oracle diverse* | 0.49 ± 0.07 | 0.467 ± 0.005 | 7.4 ± 0.1 | 0.000 ± 0.000 |
| Q-learning | 0.29 ± 0.47 | 0.482 ± 0.032 | 7.4 ± 0.6 | 0.064 ± 0.063 |
| SARSA | -0.01 ± 0.59 | 0.503 ± 0.040 | 7.2 ± 0.6 | 0.085 ± 0.050 |
| DQN | 0.77 ± 0.03 | 0.452 ± 0.002 | 8.1 ± 0.2 | 0.090 ± 0.012 |
