"""
Turns results/raw.json into tables (results/tables.md, results/tables.csv)
and figures (results/*.png).

Usage: python make_report.py
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LISTENERS = ["default", "novelty_seeking", "repetition_tolerant"]
METRICS = ["ret", "skip", "length", "art_ent", "pop", "repeat"]

# colors: first three slots of a validated categorical palette, one per RL method.
# baselines are gray. every bar also has its value printed on it.
COLORS = {"q": "#257de0", "sarsa": "#f47230", "dqn": "#00b894"}
GRAY = "#9c9c9c"
INK = "#191919"
INK2 = "#666666"

NAMES = {
    "random": "Random", "genre_rule": "Genre rule", "heuristic_diverse": "Naive taste est.",
    "oracle_greedy": "Oracle greedy*", "oracle_diverse": "Oracle diverse*",
    "q": "Q-learning", "sarsa": "SARSA", "dqn": "DQN",
}

raw = json.load(open("results/raw.json"))

# flat table: one row per (run, listener)
rows = []
for r in raw:
    for lt, m in r["results"].items():
        rows.append(dict(exp=r["exp"], method=r["method"], explore=r["explore"],
                         reward_mode=r["reward_mode"], seed=r["seed"], listener=lt, **m))
df = pd.DataFrame(rows)
df.to_csv("results/tables.csv", index=False)


def agg(sub, col):
    g = sub.groupby("seed")[col].mean()          # one number per seed
    return g.mean(), g.std(ddof=1), g.values


def fmt(sub, col, nd=2):
    m, s, _ = agg(sub, col)
    return f"{m:.{nd}f} ± {s:.{nd}f}"


def pick(exp, method, listener, explore=None, reward=None):
    s = df[(df.exp == exp) & (df.method == method) & (df.listener == listener)]
    if explore:
        s = s[s.explore == explore]
    if reward:
        s = s[s.reward_mode == reward]
    return s


out = []

# ---- Table 1: main comparison, default listener ----
order = ["random", "genre_rule", "heuristic_diverse", "q", "sarsa", "dqn",
         "oracle_greedy", "oracle_diverse"]
out.append("## Table 1. Main comparison (default listener, epsilon-greedy, skip-only reward)\n")
out.append("Mean ± std over 3 seeds. Return = listens minus skips per session. "
           "Art. entropy = spread of plays over artists. Avg. popularity = mean popularity "
           "(0-100) of played tracks. *Oracles see the hidden listener (reference only).\n")
out.append("| Method | Return | Skip rate | Session length | Art. entropy | Avg. popularity |")
out.append("|---|---|---|---|---|---|")
for m in order:
    exp = "baseline" if m in ("random", "genre_rule", "heuristic_diverse",
                              "oracle_greedy", "oracle_diverse") else "main"
    s = pick(exp, m, "default")
    out.append(f"| {NAMES[m]} | {fmt(s,'ret')} | {fmt(s,'skip',3)} | {fmt(s,'length',1)} "
               f"| {fmt(s,'art_ent')} | {fmt(s,'pop',1)} |")

# ---- Table 2: exploration ----
out.append("\n## Table 2. Exploration strategy (default listener, return)\n")
out.append("| Method | epsilon-greedy | softmax |")
out.append("|---|---|---|")
for m in ["q", "sarsa", "dqn"]:
    a = pick("main", m, "default")
    b = pick("exploration", m, "default")
    out.append(f"| {NAMES[m]} | {fmt(a,'ret')} | {fmt(b,'ret')} |")

# ---- Table 3: reward design ----
out.append("\n## Table 3. Reward design (default listener, evaluated with the same listen/skip return)\n")
out.append("| Method | Reward | Return | Skip rate | Session length |")
out.append("|---|---|---|---|---|")
for m in ["q", "sarsa", "dqn"]:
    for label, exp in [("skip only", "main"), ("skip + session bonus", "reward")]:
        s = pick(exp, m, "default")
        out.append(f"| {NAMES[m]} | {label} | {fmt(s,'ret')} | {fmt(s,'skip',3)} | {fmt(s,'length',1)} |")

# ---- Table 4: unseen listeners ----
out.append("\n## Table 4. Unseen listener types (trained on default listener only; return)\n")
out.append("| Method | default (seen) | novelty-seeking (unseen) | repetition-tolerant (unseen) |")
out.append("|---|---|---|---|")
for m in order:
    exp = "baseline" if m not in ("q", "sarsa", "dqn") else "main"
    cells = [fmt(pick(exp, m, lt), "ret") for lt in LISTENERS]
    out.append(f"| {NAMES[m]} | " + " | ".join(cells) + " |")

out.append("\n## Table 5. Repeat rate (share of tracks in the same genre as the previous one)\n")
out.append("| Method | default | novelty-seeking | repetition-tolerant |")
out.append("|---|---|---|---|")
for m in order:
    exp = "baseline" if m not in ("q", "sarsa", "dqn") else "main"
    cells = [fmt(pick(exp, m, lt), "repeat", 3) for lt in LISTENERS]
    out.append(f"| {NAMES[m]} | " + " | ".join(cells) + " |")

import os

# ---- Table 6: discount factor (extra experiment) ----
if os.path.exists("results/gamma.json"):
    g = json.load(open("results/gamma.json"))
    gr = []
    for r in g["runs"]:
        gr.append(dict(method=r["method"], gamma=r["gamma"], seed=r["seed"],
                       ret=r["results"]["default"]["ret"]))
    for r in raw:
        if r["exp"] == "main":                      # gamma 0.95 comes from the main run
            gr.append(dict(method=r["method"], gamma=0.95, seed=r["seed"],
                           ret=r["results"]["default"]["ret"]))
    gdf = pd.DataFrame(gr)
    out.append("\n## Table 6. Discount factor (default listener, return)\n")
    out.append("| Method | gamma = 0.5 | gamma = 0.8 | gamma = 0.95 |")
    out.append("|---|---|---|---|")
    for m in ["q", "sarsa", "dqn"]:
        cells = []
        for gm in [0.5, 0.8, 0.95]:
            v = gdf[(gdf.method == m) & (gdf.gamma == gm)].ret
            cells.append(f"{v.mean():.2f} ± {v.std(ddof=1):.2f}" if len(v) else "not run")
        out.append(f"| {NAMES[m]} | " + " | ".join(cells) + " |")
    nz = g["noise"]
    out.append(f"\nNoise check (1000 sessions, default listener): random return "
               f"{nz['random']['mean_return']:.2f} (std of a session {nz['random']['std_return']:.2f}); "
               f"genre rule {nz['genre_rule']['mean_return']:.2f} "
               f"(std {nz['genre_rule']['std_return']:.2f}). The gap between them is "
               f"{nz['genre_rule']['mean_return'] - nz['random']['mean_return']:.2f}, "
               f"about {(nz['genre_rule']['mean_return'] - nz['random']['mean_return']) / nz['random']['std_return']:.2f} "
               f"standard deviations of a single session.")

# ---- Table 7: strong-fatigue listener (extra experiment) ----
if os.path.exists("results/strong.json"):
    sd = json.load(open("results/strong.json"))
    out.append("\n## Table 7. Strong-fatigue listener (trained and tested on it)\n")
    out.append("| Method | Return | Skip rate | Session length | Repeat rate |")
    out.append("|---|---|---|---|---|")
    for label, rows_, m in ([(NAMES[x], sd["baselines"], x) for x in
                             ["random", "genre_rule", "oracle_greedy", "oracle_diverse"]]
                            + [(NAMES[x], sd["runs"], x) for x in ["q", "sarsa", "dqn"]]):
        rs = [r["results"] for r in rows_ if r["method"] == m]
        def cell(k, nd):
            v = np.array([r[k] for r in rs])
            return f"{v.mean():.{nd}f} ± {v.std(ddof=1):.{nd}f}"
        out.append(f"| {label} | {cell('ret', 2)} | {cell('skip', 3)} | {cell('length', 1)} "
                   f"| {cell('repeat', 3)} |")

open("results/tables.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))


# ---- figures ----
def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#cccccc")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)


def color_of(m):
    return COLORS.get(m, GRAY)


# Figure 1: return by method on the default listener, with the 3 seeds as dots
fig, ax = plt.subplots(figsize=(8, 4.2))
for i, m in enumerate(order):
    exp = "baseline" if m not in ("q", "sarsa", "dqn") else "main"
    mean, sd, vals = agg(pick(exp, m, "default"), "ret")
    hatch = "//" if m.startswith("oracle") else None
    ax.bar(i, mean, width=0.6, color=color_of(m), hatch=hatch,
           edgecolor="white" if hatch is None else "#ffffff", linewidth=0.8, zorder=2)
    ax.errorbar(i, mean, yerr=sd, color=INK, capsize=3, linewidth=1, zorder=3)
    ax.scatter([i] * len(vals), vals, s=14, color=INK, zorder=4)
    ax.text(i, mean + sd + 0.35, f"{mean:.1f}", ha="center", fontsize=9, color=INK)
ax.set_xticks(range(len(order)))
ax.set_xticklabels([NAMES[m] for m in order], rotation=25, ha="right", fontsize=9)
ax.set_ylabel("Return per session (listens - skips)", color=INK2, fontsize=9)
ax.set_title("Return per session on the default listener (mean of 3 seeds, dots = seeds)",
             fontsize=11, color=INK, loc="left")
lo = min(agg(pick("baseline" if m not in ("q", "sarsa", "dqn") else "main", m, "default"), "ret")[0]
         for m in order)
ax.set_ylim(max(0, lo - 4), None)
fig.text(0.01, 0.01, "*Oracles see the hidden listener, so they are reference points. "
         "Y-axis does not start at zero.", fontsize=8, color=INK2)
style(ax)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig("results/fig1_main_comparison.png", dpi=200)
plt.close(fig)

# Figure 2: seen vs unseen listeners
show = ["random", "genre_rule", "q", "sarsa", "dqn", "oracle_diverse"]
fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), sharey=False)
titles = {"default": "Default (seen in training)", "novelty_seeking": "Novelty-seeking (unseen)",
          "repetition_tolerant": "Repetition-tolerant (unseen)"}
for ax, lt in zip(axes, LISTENERS):
    vals_for_ylim = []
    for i, m in enumerate(show):
        exp = "baseline" if m not in ("q", "sarsa", "dqn") else "main"
        mean, sd, vals = agg(pick(exp, m, lt), "ret")
        vals_for_ylim.append(mean)
        hatch = "//" if m.startswith("oracle") else None
        ax.bar(i, mean, width=0.65, color=color_of(m), hatch=hatch,
               edgecolor="white", linewidth=0.8, zorder=2)
        ax.errorbar(i, mean, yerr=sd, color=INK, capsize=2, linewidth=1, zorder=3)
        ax.text(i, mean + sd + 0.3, f"{mean:.1f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(show)))
    ax.set_xticklabels([NAMES[m] for m in show], rotation=40, ha="right", fontsize=8)
    ax.set_title(titles[lt], fontsize=10, color=INK, loc="left")
    ax.set_ylim(max(0, min(vals_for_ylim) - 3), max(vals_for_ylim) + 3)
    style(ax)
axes[0].set_ylabel("Return per session", color=INK2, fontsize=9)
fig.suptitle("Return per session by listener type (agents trained on the default listener only)",
             fontsize=11, color=INK, x=0.01, ha="left")
fig.text(0.01, 0.01, "Y-axes differ by panel and do not start at zero. *Oracle sees the hidden listener.",
         fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 0.94))
fig.savefig("results/fig2_unseen_listeners.png", dpi=200)
plt.close(fig)

# Figure 3: learning curves (training return, includes exploration)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, group, title in [(axes[0], ["q", "sarsa"], "Tabular agents (100-episode blocks)"),
                         (axes[1], ["dqn"], "DQN (100-episode blocks)")]:
    for m in group:
        curves = [r["curve"] for r in raw if r["exp"] == "main" and r["method"] == m]
        n = min(len(c) for c in curves)
        arr = np.array([c[:n] for c in curves])
        x = (np.arange(n) + 1) * 100
        ax.plot(x, arr.mean(axis=0), color=color_of(m), linewidth=2)
        ax.fill_between(x, arr.min(axis=0), arr.max(axis=0), color=color_of(m), alpha=0.15,
                        linewidth=0)
        ax.text(x[-1], arr.mean(axis=0)[-1], f"  {NAMES[m]}", color=INK, fontsize=9,
                va="center")
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel("Training episode", color=INK2, fontsize=9)
    ax.margins(x=0.2)
    style(ax)
axes[0].set_ylabel("Training return (with exploration)", color=INK2, fontsize=9)
fig.suptitle("Training return over time (line = mean of 3 seeds, band = min to max)",
             fontsize=11, color=INK, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig("results/fig3_learning_curves.png", dpi=200)
plt.close(fig)
print("\nsaved tables.md, tables.csv, fig1-3 in results/")
