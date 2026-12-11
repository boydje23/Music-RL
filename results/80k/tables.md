## Table 1. Main comparison (default listener, epsilon-greedy, skip-only reward)

Mean ± std over 3 seeds. Return = listens minus skips per session. Art. entropy = spread of plays over artists. Avg. popularity = mean popularity (0-100) of played tracks. *Oracles see the hidden listener (reference only).

| Method | Return | Skip rate | Session length | Art. entropy | Avg. popularity |
|---|---|---|---|---|---|
| Random | 14.83 ± 0.22 | 0.161 ± 0.004 | 21.8 ± 0.3 | 2.79 ± 0.02 | 43.9 ± 0.1 |
| Genre rule | 15.81 ± 0.04 | 0.153 ± 0.001 | 22.8 ± 0.0 | 2.83 ± 0.01 | 43.9 ± 0.2 |
| Naive taste est. | 11.48 ± 0.21 | 0.183 ± 0.003 | 18.1 ± 0.2 | 2.56 ± 0.01 | 44.4 ± 0.3 |
| Q-learning | 14.09 ± 0.82 | 0.163 ± 0.002 | 20.9 ± 1.1 | 2.75 ± 0.06 | 44.1 ± 0.2 |
| SARSA | 14.59 ± 1.04 | 0.164 ± 0.007 | 21.7 ± 1.2 | 2.78 ± 0.06 | 43.8 ± 0.1 |
| DQN | 15.61 ± 0.55 | 0.156 ± 0.003 | 22.7 ± 0.6 | 2.79 ± 0.04 | 43.6 ± 2.2 |
| Oracle greedy* | 14.26 ± 0.28 | 0.130 ± 0.002 | 19.3 ± 0.5 | 2.59 ± 0.03 | 43.8 ± 0.2 |
| Oracle diverse* | 17.80 ± 0.21 | 0.126 ± 0.002 | 23.8 ± 0.2 | 2.85 ± 0.00 | 43.8 ± 0.2 |

## Table 2. Exploration strategy (default listener, return)

| Method | epsilon-greedy | softmax |
|---|---|---|
| Q-learning | 14.09 ± 0.82 | 14.41 ± 0.79 |
| SARSA | 14.59 ± 1.04 | 15.60 ± 0.15 |
| DQN | 15.61 ± 0.55 | 15.86 ± 0.64 |

## Table 3. Reward design (default listener, evaluated with the same listen/skip return)

| Method | Reward | Return | Skip rate | Session length |
|---|---|---|---|---|
| Q-learning | skip only | 14.09 ± 0.82 | 0.163 ± 0.002 | 20.9 ± 1.1 |
| Q-learning | skip + session bonus | 14.44 ± 0.56 | 0.163 ± 0.004 | 21.4 ± 0.6 |
| SARSA | skip only | 14.59 ± 1.04 | 0.164 ± 0.007 | 21.7 ± 1.2 |
| SARSA | skip + session bonus | 13.92 ± 0.77 | 0.167 ± 0.006 | 20.9 ± 0.8 |
| DQN | skip only | 15.61 ± 0.55 | 0.156 ± 0.003 | 22.7 ± 0.6 |
| DQN | skip + session bonus | 16.87 ± 0.64 | 0.146 ± 0.005 | 23.9 ± 0.6 |

## Table 4. Unseen listener types (trained on default listener only; return)

| Method | default (seen) | novelty-seeking (unseen) | repetition-tolerant (unseen) |
|---|---|---|---|
| Random | 14.83 ± 0.22 | 2.78 ± 0.13 | 26.81 ± 0.46 |
| Genre rule | 15.81 ± 0.04 | 3.05 ± 0.03 | 26.67 ± 0.42 |
| Naive taste est. | 11.48 ± 0.21 | 1.78 ± 0.16 | 27.14 ± 0.20 |
| Q-learning | 14.09 ± 0.82 | 2.59 ± 0.61 | 26.88 ± 0.28 |
| SARSA | 14.59 ± 1.04 | 2.76 ± 0.30 | 26.85 ± 0.43 |
| DQN | 15.61 ± 0.55 | 3.05 ± 0.03 | 26.60 ± 0.36 |
| Oracle greedy* | 14.26 ± 0.28 | 2.76 ± 0.06 | 29.24 ± 0.17 |
| Oracle diverse* | 17.80 ± 0.21 | 3.60 ± 0.09 | 28.24 ± 0.21 |

## Table 5. Repeat rate (share of tracks in the same genre as the previous one)

| Method | default | novelty-seeking | repetition-tolerant |
|---|---|---|---|
| Random | 0.162 ± 0.003 | 0.160 ± 0.005 | 0.163 ± 0.003 |
| Genre rule | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| Naive taste est. | 0.049 ± 0.007 | 0.040 ± 0.005 | 0.081 ± 0.003 |
| Q-learning | 0.148 ± 0.026 | 0.152 ± 0.095 | 0.121 ± 0.022 |
| SARSA | 0.157 ± 0.110 | 0.147 ± 0.089 | 0.130 ± 0.090 |
| DQN | 0.121 ± 0.013 | 0.121 ± 0.019 | 0.123 ± 0.015 |
| Oracle greedy* | 0.404 ± 0.008 | 0.410 ± 0.012 | 0.413 ± 0.004 |
| Oracle diverse* | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

## Table 6. Discount factor (default listener, return)

| Method | gamma = 0.5 | gamma = 0.8 | gamma = 0.95 |
|---|---|---|---|
| Q-learning | 14.81 ± 0.95 | 13.54 ± 1.29 | 14.09 ± 0.82 |
| SARSA | 14.53 ± 0.79 | 13.87 ± 0.26 | 14.59 ± 1.04 |
| DQN | not run | 16.47 ± 0.26 | 15.61 ± 0.55 |

Noise check (1000 sessions, default listener): random return 14.76 (std of a session 9.45); genre rule 15.56 (std 9.85). The gap between them is 0.80, about 0.08 standard deviations of a single session.

## Table 7. Strong-fatigue listener (trained and tested on it)

| Method | Return | Skip rate | Session length | Repeat rate |
|---|---|---|---|---|
| Random | 0.15 ± 0.07 | 0.489 ± 0.004 | 7.1 ± 0.1 | 0.163 ± 0.011 |
| Genre rule | 0.35 ± 0.07 | 0.477 ± 0.005 | 7.5 ± 0.0 | 0.000 ± 0.000 |
| Oracle greedy* | 0.06 ± 0.06 | 0.495 ± 0.004 | 6.5 ± 0.1 | 0.409 ± 0.010 |
| Oracle diverse* | 0.49 ± 0.07 | 0.467 ± 0.005 | 7.4 ± 0.1 | 0.000 ± 0.000 |
| Q-learning | 0.65 ± 0.04 | 0.458 ± 0.003 | 7.7 ± 0.1 | 0.057 ± 0.030 |
| SARSA | 0.70 ± 0.04 | 0.455 ± 0.002 | 7.8 ± 0.1 | 0.053 ± 0.038 |
| DQN | 1.10 ± 0.08 | 0.434 ± 0.005 | 8.4 ± 0.1 | 0.091 ± 0.005 |
