# Results Summary

Full tables are in `results/tables.md`. Figures are in `results/`. Everything is mean ± std over 3 seeds. Return = listens minus skips per session.

## Headline

1. **On the default listener, none of the three RL agents beat random play.** Q-learning 14.4, SARSA 14.8, DQN 14.7 vs random 14.8. The simple genre rule got 15.8, and the oracle that sees the hidden listener got 17.8.
2. **When fatigue matters much more (strong-fatigue listener), DQN does learn.** DQN 0.77 ± 0.03 vs genre rule 0.35, random 0.15, oracle-diverse reference 0.49. Q-learning and SARSA stayed noisy and near random.
3. **The environment itself works.** Greedy play by true taste is worse than random on the default listener (14.3 vs 14.8), and avoiding repeats beats both. For the no-fatigue listener the order flips (greedy 29.2 > diverse 28.2). So fatigue creates a real sequential tradeoff.

The oracles are reference points, not true upper bounds. They are heuristics with access to hidden information (DQN beat one of them in the strong-fatigue setting).

## Failure mode (requirement 13)

**What failed:** agents trained on the default listener learned nothing useful. Their return matched random, and the training curves (`fig3_learning_curves.png`) are flat.

**Technical explanation (supported by evidence, not fully proven):** the difference between good and bad play is tiny compared with the noise in the reward.
- The genre rule beats random by 0.8 return per session, but a single session's return varies with a std of about 9.5. The effect is about 0.08 standard deviations. A skip is a coin flip with only a ~15% base rate, so each step carries very little information.
- The taste estimate is weak. About 85% of tracks are listened to, so it mostly averages "what was played", not what the listener likes.
- Lowering the discount factor (gamma 0.5 and 0.8) did not fix it (Table 6), so discounting was not the main problem.
- Making the effect bigger did help DQN (Table 7). DQN learned with about a third as many training steps as in the default setting (sessions are shorter), so the amount of data was not the bottleneck. Signal strength was.

**Still unexplained:** why the tabular agents stay noisy even in the strong-fatigue setting. A likely cause is the coarse state (36 states) and the 9-group action abstraction, but we did not test that.

**Other observation:** the naive taste-estimate heuristic (11.5) was worse than random. Our guess is that choosing tracks close to the taste estimate picks tracks that sound like recent ones, which raises fatigue. We did not test this directly.

## Controlled experiments

| Experiment | Finding |
|---|---|
| Exploration (epsilon-greedy vs softmax) | No clear winner. Softmax was higher for Q-learning (15.4 vs 14.4) and SARSA (15.2 vs 14.8), lower for DQN (13.4 vs 14.7), but differences are within about 1 to 2 std with 3 seeds. |
| Reward design (skip-only vs + session bonus) | The bonus did not help. All three methods were the same or slightly worse (Q 13.4 vs 14.4, DQN 13.1 vs 14.7). |
| Discount factor (0.5, 0.8, 0.95) | No consistent trend. Everything stays near random. |
| Environment difficulty (strong fatigue) | DQN learns clearly. Tabular agents do not reliably. |
| Unseen listeners (train on default, test on novelty-seeking and repetition-tolerant) | Agents were about equal to random on both, same as on the default listener. Since they had not learned anything useful, this test shows no transfer finding. We did not test the strong-fatigue DQN on unseen listeners. |

## Requirement checklist

| # | Requirement | Where |
|---|---|---|
| 1 | RL formulation | README, "Problem setup" |
| 2 | Why RL | Proposal; README; failure mode shows how hard the signal is |
| 3 | Environment | `listening_env.py`, `catalog.py` |
| 4 | Baselines | `baselines.py` (random, genre rule, naive taste estimate; oracles as references) |
| 5 | Two foundational methods | Q-learning and SARSA, `agents.py` |
| 6 | Advanced method | DQN in PyTorch, `agents.py` |
| 7 | Method comparison | Table 1, Figure 1 |
| 8 | Exploration comparison | Table 2 |
| 9 | Controlled experiment | Tables 3, 6, 7 (reward, discount, environment difficulty) |
| 10 | 3+ seeds | All results use seeds 0, 1, 2 |
| 11 | Domain metrics | Skip rate, session length, artist entropy, average popularity, repeat rate |
| 12 | Changed condition | Table 4 (two unseen listener types) |
| 13 | Failure mode | Section above |
| 14 | Safety and ethics | README, "Ethics, safety, and limits" |
| 15 | Reproducible repo | README, `requirements.txt`, fixed seeds |

## Limitations to say out loud

- The listener is a model we wrote. Skip and fatigue behavior is assumed, not fit to real data (the dataset has no skip labels).
- Only 3 seeds, so most differences between agents are not statistically solid.
- The popularity and artist-exposure metrics cannot reveal bias here, because the simulated listener's behavior does not depend on popularity. They are reported but uninformative.
- The strong-fatigue listener is extreme (about 48% skips, sessions of about 7 tracks), so its returns are small in absolute terms.
- The catalog is 400 tracks filtered to popularity >= 20, which leans toward popular and newer music.

## Presentation talking points

- Problem: choose the next track so a tired listener stays happy, not just the next skip rate.
- Why RL: repeating similar music has delayed costs. Greedy "best match" play is worse than random in the simulator.
- Honest result: the agents did not beat a simple rule when the signal is weak. We measured why (effect of 0.08 standard deviations per session).
- Positive result: when the signal is stronger, DQN beats the baselines and the oracle reference.
- What we'd do next: calibrate the listener on real skip data (for example the WSDM Cup 2019 skip dataset), use off-policy evaluation, and test whether the strong-fatigue DQN transfers to unseen listeners.
