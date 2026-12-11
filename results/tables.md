## Table 1. Main comparison (default listener, epsilon-greedy, skip-only reward)

Mean ± std over 3 seeds. Return = listens minus skips per session. Art. entropy = spread of plays over artists. Avg. popularity = mean popularity (0-100) of played tracks. *Oracles see the hidden listener (reference only).

| Method | Return | Skip rate | Session length | Art. entropy | Avg. popularity |
|---|---|---|---|---|---|
| Random | 14.83 ± 0.22 | 0.161 ± 0.004 | 21.8 ± 0.3 | 2.79 ± 0.02 | 43.9 ± 0.1 |
| Genre rule | 15.81 ± 0.04 | 0.153 ± 0.001 | 22.8 ± 0.0 | 2.83 ± 0.01 | 43.9 ± 0.2 |
| Naive taste est. | 11.48 ± 0.21 | 0.183 ± 0.003 | 18.1 ± 0.2 | 2.56 ± 0.01 | 44.4 ± 0.3 |
| Q-learning | 15.01 ± 0.46 | 0.161 ± 0.001 | 22.1 ± 0.6 | 2.81 ± 0.02 | 43.9 ± 0.1 |
| SARSA | 13.98 ± 0.23 | 0.167 ± 0.003 | 21.0 ± 0.4 | 2.74 ± 0.02 | 43.8 ± 0.2 |
| DQN | 16.01 ± 0.90 | 0.150 ± 0.006 | 22.9 ± 0.9 | 2.79 ± 0.04 | 42.8 ± 1.4 |
| Oracle greedy* | 14.26 ± 0.28 | 0.130 ± 0.002 | 19.3 ± 0.5 | 2.59 ± 0.03 | 43.8 ± 0.2 |
| Oracle diverse* | 17.80 ± 0.21 | 0.126 ± 0.002 | 23.8 ± 0.2 | 2.85 ± 0.00 | 43.8 ± 0.2 |

## Table 2. Exploration strategy (default listener, return)

| Method | epsilon-greedy | softmax |
|---|---|---|
| Q-learning | 15.01 ± 0.46 | 14.93 ± 0.89 |
| SARSA | 13.98 ± 0.23 | 15.17 ± 0.71 |
| DQN | 16.01 ± 0.90 | 14.78 ± 0.57 |

## Table 3. Reward design (default listener, evaluated with the same listen/skip return)

| Method | Reward | Return | Skip rate | Session length |
|---|---|---|---|---|
| Q-learning | skip only | 15.01 ± 0.46 | 0.161 ± 0.001 | 22.1 ± 0.6 |
| Q-learning | skip + session bonus | 14.59 ± 0.54 | 0.162 ± 0.005 | 21.6 ± 0.5 |
| SARSA | skip only | 13.98 ± 0.23 | 0.167 ± 0.003 | 21.0 ± 0.4 |
| SARSA | skip + session bonus | 14.83 ± 1.17 | 0.163 ± 0.008 | 22.0 ± 1.3 |
| DQN | skip only | 16.01 ± 0.90 | 0.150 ± 0.006 | 22.9 ± 0.9 |
| DQN | skip + session bonus | 16.27 ± 0.23 | 0.152 ± 0.002 | 23.4 ± 0.2 |

## Table 4. Unseen listener types (trained on default listener only; return)

| Method | default (seen) | novelty-seeking (unseen) | repetition-tolerant (unseen) |
|---|---|---|---|
| Random | 14.83 ± 0.22 | 2.78 ± 0.13 | 26.81 ± 0.46 |
| Genre rule | 15.81 ± 0.04 | 3.05 ± 0.03 | 26.67 ± 0.42 |
| Naive taste est. | 11.48 ± 0.21 | 1.78 ± 0.16 | 27.14 ± 0.20 |
| Q-learning | 15.01 ± 0.46 | 2.71 ± 0.39 | 26.73 ± 0.23 |
| SARSA | 13.98 ± 0.23 | 2.26 ± 0.35 | 26.83 ± 0.32 |
| DQN | 16.01 ± 0.90 | 3.09 ± 0.16 | 26.87 ± 0.17 |
| Oracle greedy* | 14.26 ± 0.28 | 2.76 ± 0.06 | 29.24 ± 0.17 |
| Oracle diverse* | 17.80 ± 0.21 | 3.60 ± 0.09 | 28.24 ± 0.21 |

## Table 5. Repeat rate (share of tracks in the same genre as the previous one)

| Method | default | novelty-seeking | repetition-tolerant |
|---|---|---|---|
| Random | 0.162 ± 0.003 | 0.160 ± 0.005 | 0.163 ± 0.003 |
| Genre rule | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| Naive taste est. | 0.049 ± 0.007 | 0.040 ± 0.005 | 0.081 ± 0.003 |
| Q-learning | 0.076 ± 0.044 | 0.084 ± 0.059 | 0.068 ± 0.053 |
| SARSA | 0.182 ± 0.119 | 0.233 ± 0.187 | 0.154 ± 0.108 |
| DQN | 0.131 ± 0.005 | 0.139 ± 0.002 | 0.133 ± 0.013 |
| Oracle greedy* | 0.404 ± 0.008 | 0.410 ± 0.012 | 0.413 ± 0.004 |
| Oracle diverse* | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

## Table 6. Discount factor (default listener, return)

| Method | gamma = 0.5 | gamma = 0.8 | gamma = 0.95 |
|---|---|---|---|
| Q-learning | 13.99 ± 0.76 | 14.18 ± 0.48 | 15.01 ± 0.46 |
| SARSA | 13.97 ± 0.62 | 14.01 ± 1.09 | 13.98 ± 0.23 |
| DQN | not run | 16.29 ± 0.37 | 16.01 ± 0.90 |

Noise check (1000 sessions, default listener): random return 14.76 (std of a session 9.45); genre rule 15.56 (std 9.85). The gap between them is 0.80, about 0.08 standard deviations of a single session.

## Table 7. Strong-fatigue listener (trained and tested on it)

| Method | Return | Skip rate | Session length | Repeat rate |
|---|---|---|---|---|
| Random | 0.15 ± 0.07 | 0.489 ± 0.004 | 7.1 ± 0.1 | 0.163 ± 0.011 |
| Genre rule | 0.35 ± 0.07 | 0.477 ± 0.005 | 7.5 ± 0.0 | 0.000 ± 0.000 |
| Oracle greedy* | 0.06 ± 0.06 | 0.495 ± 0.004 | 6.5 ± 0.1 | 0.409 ± 0.010 |
| Oracle diverse* | 0.49 ± 0.07 | 0.467 ± 0.005 | 7.4 ± 0.1 | 0.000 ± 0.000 |
| Q-learning | 0.66 ± 0.06 | 0.457 ± 0.004 | 7.7 ± 0.1 | 0.118 ± 0.044 |
| SARSA | 0.40 ± 0.44 | 0.474 ± 0.029 | 7.5 ± 0.3 | 0.080 ± 0.047 |
| DQN | 0.89 ± 0.06 | 0.446 ± 0.003 | 8.2 ± 0.2 | 0.098 ± 0.005 |
