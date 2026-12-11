# Results

Return is listens minus skips per session. Numbers are the mean ± std over 3 seeds, and every agent trained for 30,000 episodes. The full tables are in `results/tables.md` and the figures are in `results/`.

## Main results

On the default listener, none of the agents reliably beat the genre rule. DQN came closest at 16.0 ± 0.9, against 15.8 for the rule and 14.8 for random play. Q-learning got 15.0, about the same as random, and SARSA got 14.0, a little worse. The diverse oracle, which can see the listener's hidden taste, got 17.8.

The strong-fatigue listener went better. DQN scored 0.89 ± 0.06 and Q-learning 0.66 ± 0.06, compared to 0.35 for the genre rule and 0.15 for random. Both also beat the diverse oracle (0.49). SARSA averaged 0.40, but its three seeds were 0.73, -0.09 and 0.57, so I wouldn't read much into that average.

The simulator does create the tradeoff I wanted. Always playing the track the listener likes most is worse than random on the default listener (14.3 vs 14.8), because the similar tracks tire them out. With a repetition-tolerant listener, who doesn't get tired, that same strategy is the best one (29.2, vs 28.2 for the diverse oracle).

The oracles are hand-written rules, so an agent can beat them.

## Failure mode (requirement 13)

The agents barely learned anything on the default listener. DQN's lead over the genre rule is 0.2, which is smaller than the 0.9 spread between its own seeds. The training curves (`fig3_learning_curves.png`) only go from about 14.9 to 15.7 for DQN and 13.8 to 14.4 for the tabular agents, and some of that is just exploration dropping off.

I think the problem is that good and bad choices look almost the same through the noise. The genre rule beats random by 0.8 per session, but one session's return has a std of about 9.5, so the gap is about 0.08 standard deviations. Only about 15% of tracks get skipped, so each step tells the agent very little. The taste estimate has the same problem: since about 85% of tracks get a listen, it mostly averages whatever was played.

Two results support this. Changing gamma to 0.5 or 0.8 didn't fix it (Table 6). Making fatigue stronger did help (Table 7), even though those sessions are about a third as long and give the agent fewer steps to learn from.

Training longer helped some. I started with 5,000 episodes for the tabular agents and 3,000 for DQN. At 30,000, DQN went from 14.8 to 16.0 on the default listener, and Q-learning went from 0.29 ± 0.47 to 0.66 ± 0.06 on the strong-fatigue one.

I don't know why SARSA is still so noisy with strong fatigue. It could be the small state space (36 states and 9 actions), or that SARSA's updates include its own random exploration. I didn't test either one.

The naive taste heuristic was also worse than random (11.5). My guess is that it keeps picking songs close to what just played, which builds fatigue, but I didn't test that.

## Experiments

| Experiment | What happened |
|---|---|
| Session bonus vs skip-only reward | No consistent effect. SARSA went from 14.0 to 14.8 and DQN from 16.0 to 16.3, but Q-learning dropped from 15.0 to 14.6. |
| Gamma of 0.5, 0.8, 0.95 | No clear trend. Q-learning got 14.0, 14.2 and 15.0. SARSA stayed around 14.0. DQN got 16.3 at 0.8 and 16.0 at 0.95 (I didn't run it at 0.5). |
| Strong fatigue | DQN and Q-learning beat random and the genre rule. SARSA depended on the seed. |
| Unseen listeners | Mostly close to random. On novelty-seeking, DQN got 3.09, vs 3.05 for the genre rule and 2.78 for random. On repetition-tolerant, all the agents were between 26.7 and 26.9, vs 26.8 for random. They hadn't learned much to begin with, so this doesn't say much about transfer. I didn't try the strong-fatigue agents on other listeners. |

## Requirement checklist

| # | Requirement | Where |
|---|---|---|
| 1 | RL formulation | README, "Problem setup" |
| 2 | Why RL | Proposal, README, failure mode section above |
| 3 | Environment | `listening_env.py`, `catalog.py` |
| 4 | Baselines | `baselines.py` (random, genre rule, naive taste estimate, plus the oracles for reference) |
| 5 | Two foundational methods | Q-learning and SARSA, `agents.py` |
| 6 | Advanced method | DQN in PyTorch, `agents.py` |
| 7 | Method comparison | Table 1, Figure 1 |
| 9 | Controlled experiment | Tables 3, 6, 7 (reward, gamma, strong fatigue) |
| 10 | 3+ seeds | Seeds 0, 1, 2 everywhere |
| 11 | Domain metrics | Skip rate, session length, artist entropy, average popularity, repeat rate |
| 12 | Changed condition | Table 4 (two unseen listener types) |
| 13 | Failure mode | Section above |
| 14 | Safety and ethics | README, "Ethics, safety, and limits" |
| 15 | Reproducible repo | README, `requirements.txt`, fixed seeds |

## Limitations

- I made up the listener model. The dataset has no skip data, so the skip and fatigue behavior isn't fit to anything real.
- With only 3 seeds, most of the differences between agents could be noise.
- The popularity and artist metrics can't show bias here, because the simulated listener ignores popularity.
- The strong-fatigue listener is extreme. Nearly half the tracks get skipped and sessions last 7 or 8 tracks, so the returns are small.
- The catalog is 400 tracks with popularity of at least 20, so it leans toward popular, newer music.

## For the presentation

- The problem is picking the next song so the listener doesn't get tired of the session.
- It needs RL because playing similar songs costs you later. Always playing the best match does worse than random.
- On the default listener the agents didn't reliably beat a simple rule, and the 0.08 standard deviation gap is why.
- With stronger fatigue, DQN and Q-learning beat the baselines and both oracles.
- Next I'd fit the listener to real skip data (like the WSDM Cup 2019 dataset), try off-policy evaluation, and test the strong-fatigue agents on new listeners.
