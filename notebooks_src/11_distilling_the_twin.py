# %% [markdown]
# # Chapter 11 · Project: distilling the twin into a fast network
# 2D · first run about 1 h (teacher + 7 trainings), then cached · *Rain twin, part 5*
#
# **In plain words.** The twin of Chapter 10 makes good rain maps, but it is slow and needs a
# weather radar. Here a small neural network learns to copy the twin's maps while looking only
# at the cheap ground sensors (radio links and home weather stations). Which map should such a
# network learn from: the radar, a quick radar merge, or the twin? The twin. The copy scores
# better at independent gauges than the twin itself, and much better than a copy of the radar.
#
# Chapter 10's twin is slow: every 5 minutes it moves 40 ensemble members with the storm, runs a
# Kalman update with about 770 observations, and needs the radar. As a *teacher* it has a lot
# going for it. It runs over the whole summer, it is consistent in time, it fuses three sensors,
# and it gives a spread.
#
# **Knowledge distillation** trains a small, fast model, the *student*, to reproduce the output of
# a big, slow one, the *teacher*, from cheaper inputs. Here:
#
# | | teacher | student |
# |---|---|---|
# | inputs | links (L), stations (P) **and radar** (R), through time | link and station maps at t, t−5, t−10 min |
# | method | ensemble Kalman filter (EnKF) with motion (`raintwin.system`) | U-Net with 216k weights (`raintwin.distill`) |
# | output | now map and spread | the same two maps |
# | cost per map | ~0.15 s on this laptop, and a radar feed | a few ms |
#
# A **U-Net** is a convolutional network for map-to-map tasks: it shrinks the map to see the large
# scale, then grows it back to full size, with shortcuts that carry the fine detail across. "2
# levels" means it shrinks twice.
#
# The radar is **privileged information**: the teacher uses it to make the training targets; the
# student never sees it. A student like this could run on a network that has links and stations
# but no good radar.
#
# **Which teacher?** The fair test: three students with identical inputs and architecture,
# trained on three different targets:
# 1. the **radar** itself (the usual way to train a learned link map);
# 2. FieldSense's static merge **RCP**: the radar corrected by its misses at the links and
#    stations, made afresh every 5 minutes (Chapter 10);
# 3. the **twin**'s now map and spread.
#
# **Rules.** Students train on the training weeks, are picked by the validation weeks, and are
# scored on Chapter 10's 10 test storms, at the 10 city gauges that no teacher and no student
# ever saw. The score is hourly **NRMSE**: root-mean-square error over mean gauge rain (Chapter 7;
# lower is better).

# %%
import sys, time, pickle; sys.path.insert(0, "..")
from pathlib import Path
import warnings; warnings.filterwarnings("ignore", category=RuntimeWarning)
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from dtwin import viz
from raintwin import system, distill
from raintwin.cube import Cube
viz.set_style()
torch.set_num_threads(6)

CACHE = Path("../cache"); CACHE.mkdir(exist_ok=True)
c = Cube("openmrg")
GI = np.round(c.gauges["y"] / c.dx).astype(int), np.round(c.gauges["x"] / c.dx).astype(int)
ext = (-1, c.x[-1] + 1, -1, c.y[-1] + 1)

# %% [markdown]
# ## A toy first: distillation on a line
# The truth is a smooth curve. Three ways to train the same cheap student, a degree-5 polynomial
# (6 numbers):
# * on **15 noisy sensors** (the only direct data);
# * on a **sensor that sees everywhere but reads 40 % low** (like a weak radar);
# * on a **teacher**: a slow model that averages 200 noisy runs at every point, like an ensemble
#   mean. It is close to the truth, with a little jitter left.

# %%
ex_rng = np.random.default_rng(11)
ex_x = np.linspace(0, 1, 400)


def ex_truth(x):
    return 2 + np.sin(2 * np.pi * x) + 0.5 * np.sin(4 * np.pi * x)


def ex_teacher(x, members=200):
    """Slow: the mean of 200 noisy model runs at every point, like an ensemble mean."""
    return (ex_truth(x) + ex_rng.normal(0, 2.0, (members, x.size))).mean(0)


def ex_rmse(y):
    return np.sqrt(np.mean((y - ex_truth(ex_x)) ** 2))


ex_xs = np.sort(ex_rng.uniform(0, 1, 15))
ex_targets = {                                                     # (where, value) pairs to fit
    "15 noisy sensors": (ex_xs, ex_truth(ex_xs) + ex_rng.normal(0, 0.5, ex_xs.size)),
    "a sensor that reads 40 % low": (ex_x, 0.6 * ex_truth(ex_x) + ex_rng.normal(0, 0.5, ex_x.size)),
    "the teacher": (ex_x, ex_teacher(ex_x)),
}
print(f"the teacher itself (200 runs per point): RMSE {ex_rmse(ex_targets['the teacher'][1]):.2f}")
ex_fig, ex_ax = plt.subplots(figsize=(8, 3.6))
ex_ax.plot(ex_x, ex_truth(ex_x), color=viz.INK, lw=2.2, label="truth")
ex_ax.plot(ex_x, ex_targets["the teacher"][1], ".", color=viz.MUTED, ms=2, label="teacher's labels")
ex_ax.plot(*ex_targets["15 noisy sensors"], "o", color=viz.DATA, ms=5, label="15 noisy sensors")
for (ex_k, (ex_xt, ex_yt)), ex_col in zip(ex_targets.items(), (viz.ORANGE, viz.MAGENTA, viz.TWIN)):
    ex_p = np.polyfit(ex_xt, ex_yt, 5)                              # the student: 6 numbers
    print(f"student trained on {ex_k:28s}: RMSE {ex_rmse(np.polyval(ex_p, ex_x)):.2f}")
    ex_ax.plot(ex_x, np.polyval(ex_p, ex_x), color=ex_col, lw=1.6, label=f"student <- {ex_k}")
ex_ax.set(xlabel="x", ylabel="value", title="A degree-5 polynomial (the student) fitted to three targets")
ex_ax.legend(fontsize=7, ncol=2)
plt.show()

# %% [markdown]
# Three lessons, all of which come back in the real exam below:
# * **The student is only as good as its target.** Trained on the low sensor, it is low too
#   (pink), however much data it gets.
# * **A teacher gives labels everywhere.** The 15 sensors leave gaps, and the polynomial swings
#   wildly between and beyond them (orange).
# * **The student can beat its teacher** (blue: 0.11 against 0.15). It is too simple to copy
#   the teacher's random jitter, so it keeps only the smooth, predictable part.
#
# ## 1. The teacher's lessons
# The teacher (the full twin, LPR) runs over every wet period of the training and validation
# weeks: domain-mean link rain above 0.03 mm/h, padded by an hour. This is the slow part, so it is
# cached (`tools/teacher_labels.py` makes the same file).

# %%
f = CACHE / "teacher_openmrg.npz"
if not f.exists():
    wins = system.wet_windows(c)
    parts = [system.run(c, w, "LPR") for w in wins]
    np.savez_compressed(f, idx=np.concatenate(wins),
                        now=np.concatenate([p["now"] for p in parts]).astype("float16"),
                        spread=np.concatenate([p["spread"] for p in parts]).astype("float16"),
                        window=np.concatenate([np.full(len(w), j) for j, w in enumerate(wins)]), sensors="LPR")
T = np.load(f)
idx = T["idx"]
tr, va = c.split[idx] == 0, c.split[idx] == 1
print(f"teacher ({T['sensors']}): {len(idx)} wet steps, {len(np.unique(T['window']))} periods; "
      f"train {tr.sum()} steps, validation {va.sum()}")

# %% [markdown]
# ## 2. Inputs and targets
# * **Inputs**, 12 channels: the link map **C** (FieldSense's IDW of the links along their
#   paths), the station map **P**, and two masks of where each has data (**Ci**, **Pi**), each at
#   three times. Rain maps go in as log(1 + R) (Chapter 7: log space keeps heavy rain from
#   dominating).
# * **Targets**, also log(1 + R): the radar, RCP, or the twin's now map plus its spread. The radar
#   and RCP losses skip cells where the radar is missing.
#
# The panels show one training step: the two inputs, then the three possible targets.

# %%
X = distill.stack_inputs(c, idx)
targets = {
    "radar": np.log1p(np.nan_to_num(c.radar(idx)))[:, None].astype("float32"),
    "RCP": np.log1p(np.nan_to_num(c.product("RCP", idx)))[:, None].astype("float32"),
    "twin": np.stack([np.log1p(T["now"].astype("float32")), np.log1p(T["spread"].astype("float32"))], 1),
}
valid = np.isfinite(c.radar(idx))[:, None].astype("float32")
print("inputs", X.shape, "  targets", {k: v.shape for k, v in targets.items()})

k_show = int(np.argmax(np.nanmean(T["now"].astype("float32"), (1, 2))))
fig, axes = plt.subplots(1, 5, figsize=(18, 4), constrained_layout=True)
show = [(np.expm1(X[k_show, 0]), "input: link map C"), (np.expm1(X[k_show, 2]), "input: station map P"),
        (np.expm1(targets["radar"][k_show, 0]), "target: radar"), (np.expm1(targets["RCP"][k_show, 0]), "target: RCP"),
        (np.expm1(targets["twin"][k_show, 0]), "target: twin now map")]
vm = np.percentile(np.expm1(targets["RCP"][k_show, 0]), 99.5)
for ax, (F, ttl) in zip(axes, show):
    ax.grid(False)
    im = ax.imshow(F, origin="lower", cmap=viz.FIELD, vmin=0, vmax=vm, extent=ext)
    ax.set(title=ttl, xticks=[], yticks=[])
plt.colorbar(im, ax=axes, shrink=0.8, label="mm/h")
fig.suptitle(f"One training step: {c.times[idx[k_show]]:%d %b %Y %H:%M}", x=0.01, ha="left", fontweight="bold")
viz.save(fig, "11_inputs_targets.png")
plt.show()

# %% [markdown]
# ## 3. Training
# Same network, same inputs, same 25 epochs (an **epoch** is one pass over the training data;
# optimiser AdamW, learning rate lowered along a cosine). The epoch with the lowest validation
# loss is kept. The twin and RCP students are trained with three **seeds** each (different random
# starting weights), so that a difference between teachers can be told from training noise.
#
# The plot shows each loss divided by its first validation loss: dashed is training, solid is
# validation. Flat solid lines mean training has converged.

# %%
SEEDS = {"radar": [0], "RCP": [0, 1, 2], "twin": [0, 1, 2]}
COLOR = {"radar": viz.ORANGE, "RCP": viz.AQUA, "twin": viz.TWIN}       # one colour per teacher
nets, hist = {}, {}
for name, seeds in SEEDS.items():
    Y = targets[name]
    M = None if name == "twin" else valid
    for s in seeds:
        fw = CACHE / f"ch11_{name}_s{s}.pt"
        net = distill.Student(X.shape[1], Y.shape[1])
        if fw.exists():
            saved = torch.load(fw, weights_only=False)
            net.load_state_dict(saved["state"]); net.history = saved["history"]
        else:
            t0 = time.time()
            net = distill.train(X[tr], Y[tr], None if M is None else M[tr], X[va], Y[va],
                                None if M is None else M[va], epochs=25, seed=s, log=lambda m: None)
            torch.save({"state": net.state_dict(), "history": net.history}, fw)
            print(f"{name} seed {s}: {time.time() - t0:.0f}s")
        nets[(name, s)] = net
print(f"{sum(p.numel() for p in net.parameters()):,} weights per student")
for name in SEEDS:
    print(f"best validation loss, {name} target (seed 0): {np.nanmin(nets[(name, 0)].history[:, 1]):.4f}")

fig, ax = plt.subplots(figsize=(8, 3.6))
for name in SEEDS:
    h = nets[(name, 0)].history
    ax.plot(np.arange(1, len(h) + 1), h[:, 1] / h[0, 1], color=COLOR[name], label=f"{name}: validation")
    ax.plot(np.arange(1, len(h) + 1), h[:, 0] / h[0, 1], color=COLOR[name], ls="--", lw=1)
ax.set(xlabel="epoch", ylabel="loss / first validation loss", yscale="log",
       title="Training (dashed) and validation (solid), seed 0")
ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# The twin is the easiest teacher to imitate: its best validation loss (0.014) is about 3 times
# lower than RCP's (0.038) and 4 times lower than the radar's (0.057). It is smooth and consistent from step to step,
# so most of it can be predicted from links and stations. The radar is the hardest: much of what
# it shows (its own noise, its bias against the links) cannot be predicted from the links.
#
# ## 4. The exam: 10 storms, 10 gauges
# Each student, and the static maps for reference, scored on the test storms. In the chart, bars
# are the mean over seeds and whiskers the range; grey bars are static maps.

# %%
SPIN = 12
steps = [c.index(s - pd.Timedelta("1h"), e)[SPIN:] for _, s, e in c.events()]
ti = np.concatenate(steps)
Xt = distill.stack_inputs(c, ti)
G = c.gauge_rain(ti)
HOURS = c.times[ti].ceil("h")


def hourly(a):
    return pd.DataFrame(a / 12, index=HOURS).groupby(level=0).sum(min_count=12).values


GH = hourly(G)


def score(E):
    Eh = hourly(E)
    ok, ok5 = np.isfinite(Eh) & np.isfinite(GH), np.isfinite(E) & np.isfinite(G)
    return dict(nrmse=np.sqrt(np.mean((Eh[ok] - GH[ok]) ** 2)) / GH[ok].mean(),
                corr=np.corrcoef(Eh[ok], GH[ok])[0, 1], bias=Eh[ok].mean() / GH[ok].mean() - 1,
                corr5=np.corrcoef(E[ok5], G[ok5])[0, 1])


rows, outs, timing = {}, {}, {}
for p, lab in [("CP", "static: links + stations IDW (same inputs)"), ("R", "static: radar"),
               ("RCP", "static: RCP, uses radar")]:
    rows[lab] = score(c.product(p, ti)[:, GI[0], GI[1]])
for (name, s), net in nets.items():
    t0 = time.time()
    out = distill.predict(net, Xt)
    timing[name] = (time.time() - t0) / len(Xt)
    outs[(name, s)] = out
    rows[f"student <- {name}, seed {s}"] = score(out[:, 0][:, GI[0], GI[1]])
R = pd.DataFrame(rows).T
print(R.round(3).to_string())
for name in SEEDS:
    v = R.loc[[f"student <- {name}, seed {s}" for s in SEEDS[name]], "nrmse"]
    print(f"student <- {name}: NRMSE {v.mean():.3f} (seeds {v.min():.3f} to {v.max():.3f})")
print(f"student: {np.mean(list(timing.values())) * 1e3:.1f} ms per map on this CPU")

# %%
if (CACHE / "ch10_runs.pkl").exists():
    ch10 = pickle.load(open(CACHE / "ch10_runs.pkl", "rb"))
    teacher_score = score(ch10["LPR"]["now"])["nrmse"]
    print(f"the teacher itself on the test storms (Chapter 10, twin LPR now map): NRMSE {teacher_score:.3f}")
else:
    teacher_score = np.nan

labels = ["static: radar", "student <- radar", "static: links + stations IDW (same inputs)",
          "student <- RCP", "teacher: twin LPR", "student <- twin", "static: RCP, uses radar"]
vals, errs = [], []
for lab in labels:
    if lab.startswith("student"):
        name = lab.split("<- ")[1]
        v = R.loc[[f"student <- {name}, seed {s}" for s in SEEDS[name]], "nrmse"]
        vals.append(v.mean()); errs.append([v.mean() - v.min(), v.max() - v.mean()])
    elif lab.startswith("teacher"):
        vals.append(teacher_score); errs.append([0, 0])
    else:
        vals.append(R.loc[lab, "nrmse"]); errs.append([0, 0])
fig, ax = plt.subplots(figsize=(9, 4.2))
cols = [viz.MUTED, COLOR["radar"], viz.MUTED, COLOR["RCP"], viz.INK2, COLOR["twin"], viz.MUTED]
ax.barh(range(len(labels)), vals, xerr=np.array(errs).T, color=cols, height=0.65, capsize=3)
ax.set_yticks(range(len(labels)), labels, fontsize=8)
ax.invert_yaxis()
for i, v in enumerate(vals):
    ax.text(v + 0.03, i, f"{v:.2f}", va="center", fontsize=8, color=viz.INK2)
ax.set(xlabel="hourly NRMSE at the 10 city gauges, 10 test storms (bars: range over seeds)",
       title="Same student, different teachers")
viz.save(fig, "11_scores.png")
plt.show()

# %% [markdown]
# **Reading the exam.**
# The three lessons of the toy, on real data:
# * **Trained on the radar, the student is bad** (1.63, 48 % low). It learns the radar's level and
#   the radar's misses. A learned link map is only as good as the map it is trained on.
# * **Trained on the twin, the student scores 1.02** over three seeds (1.00 to 1.03). That beats
#   IDW of the same inputs (1.06) and **its own teacher** (1.06). The student cannot copy the
#   teacher's step-to-step noise, only what is predictable from links and stations, and that part
#   is the better map at the gauges.
# * **Trained on RCP, the student is as good on its best seed (1.00) and a little less steady**
#   (1.00 to 1.05 over seeds). RCP is rebuilt from scratch every 5 minutes and jumps where the
#   radar jumps; the twin's targets change smoothly. The mean gap (1.02 against 1.03) is small and
#   three seeds are few, so read it as "at least as good and a little steadier", not a clear win.
# * The best static map, RCP, still wins (0.99). But it needs the radar at run time; the student
#   does not.
#
# ## 5. Maps
# The heaviest step of 28 July. Top row: radar, RCP, and IDW of the student's own inputs. Bottom
# row: the radar student, the twin student and the twin student's spread. Look at how much of
# the radar's structure each student recovers without seeing the radar.

# %%
st = steps[[i for i, (n, _, _) in enumerate(c.events()) if n == "20150728T03"][0]]
k = int(np.nanargmax(np.nanmean(c.radar(st), (1, 2))))
j = int(np.flatnonzero(ti == st[k])[0])
panels = [(np.nan_to_num(c.radar(st[[k]])[0]), "Radar", viz.FIELD),
          (c.product("RCP", st[[k]])[0], "Static RCP (uses radar)", viz.FIELD),
          (c.product("CP", st[[k]])[0], "IDW of links + stations", viz.FIELD),
          (outs[("radar", 0)][j, 0], "Student <- radar", viz.FIELD),
          (outs[("twin", 0)][j, 0], "Student <- twin", viz.FIELD),
          (outs[("twin", 0)][j, 1], "Student <- twin: spread", viz.UNCERTAINTY)]
vm = np.nanpercentile(panels[1][0], 99.5)
fig, axes = plt.subplots(2, 3, figsize=(14, 9.5), constrained_layout=True)
for ax, (F, ttl, cm) in zip(axes.ravel(), panels):
    ax.grid(False)
    im = ax.imshow(F, origin="lower", cmap=cm, vmin=0, vmax=vm if cm is viz.FIELD else None, extent=ext)
    ax.plot(c.gauges["x"], c.gauges["y"], "^", color=viz.BLUE, ms=5, mec="white")
    ax.set(title=ttl, xticks=[], yticks=[])
    plt.colorbar(im, ax=ax, shrink=0.75, label="mm/h")
fig.suptitle(f"Test storm, {c.times[st[k]]:%d %b %Y %H:%M}", x=0.01, ha="left", fontweight="bold")
viz.save(fig, "11_maps.png")
plt.show()

# %% [markdown]
# ## 6. Is the learned spread honest?
# The twin student also predicts the teacher's spread. If the spread were a calibrated standard
# deviation, the share of gauge readings within mean ± k·spread would follow the normal
# distribution: 68 % at k = 1, 95 % at k = 2 (dashed curve). The blue curve is what the student
# achieves; the further below the dashed one, the more over-confident.

# %%
m = outs[("twin", 0)][:, 0][:, GI[0], GI[1]]
s = outs[("twin", 0)][:, 1][:, GI[0], GI[1]]
ok = np.isfinite(G) & (np.maximum(G, m) > 0.1)
ks = np.linspace(0.25, 4, 16)
cover = [np.mean(np.abs(G[ok] - m[ok]) <= kk * s[ok]) for kk in ks]
from scipy.stats import norm
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(ks, cover, "o-", color=viz.TWIN, ms=4, label="student <- twin")
ax.plot(ks, 2 * norm.cdf(ks) - 1, "--", color=viz.MUTED, label="calibrated (normal)")
ax.set(xlabel="k", ylabel="share of gauge readings in mean ± k·spread",
       title="Spread calibration, wet 5-min steps")
ax.legend()
plt.show()
for kk in (1, 2):
    print(f"k = {kk}: {np.mean(np.abs(G[ok] - m[ok]) <= kk * s[ok]):.0%} (calibrated: {2 * norm.cdf(kk) - 1:.0%})")
scale = np.quantile(np.abs(G[ok] - m[ok]) / np.maximum(s[ok], 1e-3), 0.95) / 2
print(f"the spread would need to be {scale:.1f} times larger for 95 % at k = 2")

# %% [markdown]
# The learned spread is far too narrow, like the teacher's (Chapter 10): 17 % inside ± 2 spreads
# where 95 % is expected, so it would need to be 12.7 times larger. A single scale factor fitted on
# the validation weeks is the standard fix. But an error that large says the teacher's spread
# describes the ensemble, not the gap between a 2 km map and a gauge. Before the spread is quoted
# as an error bar, the teacher's noise model has to include rain variability within a cell.
#
# ## Summary
# * **A twin is a good teacher.** A fast U-Net that sees only links and stations, trained on the
#   twin, scores NRMSE **1.02** over three seeds: better than IDW of the same data (1.06) and much
#   better than a student trained on the radar (1.63).
# * **The student beat its own teacher** (1.02 against 1.06): it keeps what is predictable from
#   its inputs and drops the teacher's noise.
# * **Twin against RCP as teacher:** about as good on the best seed (1.00 each), a little steadier
#   across seeds (1.00 to 1.03 against 1.00 to 1.05). RCP itself, which needs the radar, still
#   leads (0.99).
# * **The target matters more than the architecture.** Training a link map on a weak radar copies
#   the radar's errors.
# * **The spread can be distilled too**, but it inherits the teacher's over-confidence: about ten
#   times too narrow.
#
# **Next.** Recalibrate the spread on validation weeks; add the twin's forecast as a second target
# so the student also nowcasts; and try the same teacher-student pair in New York (Chapter 12),
# where the radar is better and the links are fewer.
