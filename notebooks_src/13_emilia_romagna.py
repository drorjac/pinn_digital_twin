# %% [markdown]
# # Chapter 13 · Project: the same twin in Emilia-Romagna (2021–22)
# 2D · first run about 50 min (`python tools/italy_runs.py`), then cached · *Rain twin, part 7*
#
# **In plain words.** A third region, and the hardest test. Emilia-Romagna, in northern Italy, has
# about 300 rain gauges, a sparse set of radio links and a radar that reads 50 % high, and its
# data come once an hour instead of every 5 minutes. Does the rain twin still help? No. Even
# after two bug fixes it stays behind a standard geostatistics map (kriging), in every storm. The
# reason is the time step: a summer shower is born and dies within one hour, so a twin that
# carries the rain from one hour to the next has nothing to carry.
#
# Gothenburg (Chapter 10) had many links and a weak radar; New York (Chapter 12) had few links
# and good stations. Emilia-Romagna has a region-wide gauge network, sparse links spread across
# it, and a radar that reads high:
#
# | letter | sensor | what it sees | count |
# |---|---|---|---|
# | **L** | commercial microwave links (CMLs, Chapter 7) of the OpenRainER network; rain from signal loss by FieldSense's RNN | path-averaged rain | about 130 per storm |
# | **P** | regional rain gauges of ARPAE (the regional environment agency), four of the five folds (below) | rain in a bucket | about 250 |
# | **R** | the regional radar composite | rain rate on 2 km cells | observed every 6 km |
# | | the fifth fold of gauges | **never assimilated** (never fed to the map): it only scores | about 60 |
#
# The letter P stood for personal weather stations in Chapters 10 to 12; here it is the official
# gauges, which enter the twin the same way, as point sensors. A mix is named by its letters (LPR:
# all three).
#
# The data are FieldSense's inputs for its 10 Emilia-Romagna study storms
# (`projects/maps/multisensor`), read by `raintwin.openrainer`. Two things differ from Chapters 10
# and 12, and both come from the data:
#
# * **Everything is hourly.** The twin steps one hour at a time (`Storm.step_h = 1`). Its noise is
#   scaled by the step, so no setting changes.
# * **The region is large**: 270 × 140 km on 2 km cells, six times as many cells as Gothenburg's
#   grid. Observing the radar every 4 km, as in Gothenburg, makes the full twin take 9 s per hour
#   of data, so it observes the radar every 6 km (`radar_thin=3`). Section 5 measures what this
#   costs.
#
# Every other setting is the one from Chapter 10.
#
# **Scoring.** FieldSense scores its maps by 5-fold cross-validation over the gauges. The gauges
# are split into five groups (**folds**). Each fold in turn is held out: the map is made from the
# other four and scored at the held-out one (Chapter 8's held-out gauges, done five times so
# every gauge is scored once). The twin does the same, so every mix with P runs five times per
# storm. The score is hourly **NRMSE** (RMSE over the mean gauge rain; lower is better), on
# exactly the 97 345 gauge-hours FieldSense ranks its maps on.
#
# **Questions**
# 1. With a dense gauge network, what does the twin add, and what do the links add?
# 2. The radar reads about 50 % high. Can the twin learn that, and does it then come close to
#    FieldSense's best map, KED (defined in section 2)?

# %%
import sys; sys.path.insert(0, "..")
from pathlib import Path
import warnings; warnings.filterwarnings("ignore", category=RuntimeWarning)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dtwin import viz
from raintwin import openrainer, system
viz.set_style()

CACHE = Path("../cache/ch13")
EVENTS = [e for e, _, _ in openrainer.events()]
MIXES = ["L", "R", "LR", "P", "LP", "LPR", "E-L", "E-LP", "P+", "LPR+", "R-4km"]
FIG_EVENT = "20220817T10"
missing = [m for m in MIXES for e in EVENTS if not list(CACHE.glob(f"{m}_{e}_f*.npz"))]
assert not missing, "run python tools/italy_runs.py first"

s = openrainer.Storm(FIG_EVENT)
print(f"{s.y.size} x {s.x.size} cells of {s.dx:.0f} km, {len(s.link_id)} links in this storm, "
      f"{s.gauges['inside'].sum()} gauges inside the grid")
print("gauges per fold:", np.bincount(s.fold[s.gauges["inside"]]))

# %% [markdown]
# ## 1. The network

# %%
f = CACHE.parent / "ch13_radar_total.npy"
if not f.exists():
    np.save(f, sum(np.nansum(openrainer.Storm(e).radar(slice(None)), 0) for e in EVENTS))
tot = np.load(f)
ext = (-1, s.x[-1] + 1, -1, s.y[-1] + 1)
L, g = s.links, s.gauges
inside = g["inside"]
fig, ax = plt.subplots(figsize=(12, 6.2))
ax.grid(False)
im = ax.imshow(tot, origin="lower", cmap=viz.FIELD, extent=ext)
plt.colorbar(im, ax=ax, shrink=0.6, label="radar rain over the 10 storms [mm]")
for i in range(L["xa"].size):
    ax.plot([L["xa"][i], L["xb"][i]], [L["ya"][i], L["yb"][i]], color=viz.INK, lw=1.2)
ax.plot(g["x"][inside & (g["fold"] != 0)], g["y"][inside & (g["fold"] != 0)], "o", color=viz.ORANGE, ms=4,
        mec="white", mew=0.5, label="gauges, folds 1-4 (P when fold 0 is scored)")
ax.plot(g["x"][inside & (g["fold"] == 0)], g["y"][inside & (g["fold"] == 0)], "^", color=viz.BLUE, ms=7,
        mec="white", label="gauges, fold 0 (score only)")
ax.plot([], [], color=viz.INK, lw=1.2, label="links (L)")
ax.set(xlabel="x [km]", ylabel="y [km]", title="Emilia-Romagna: links, gauges, radar")
ax.legend(loc="lower right", fontsize=8)
viz.save(fig, "13_network.png")
plt.show()

gx, gy = g["x"][inside], g["y"][inside]
dg = np.hypot(gx[:, None] - gx, gy[:, None] - gy)
np.fill_diagonal(dg, np.inf)
print(f"median distance from a gauge to the next gauge: {np.median(dg.min(1)):.1f} km")

# %% [markdown]
# The colour is the radar's total over the 10 storms; black lines are links, orange dots the
# assimilated gauges and blue triangles the held-out fold 0.
#
# The opposite of Gothenburg in density. The 301 gauges inside the grid are about 5 km apart. The
# 130 links are short and scattered: a few per 10 km in the middle of the plain, almost none in
# the hills to the south-west. A fifth of the gauges is held out at a time, so a held-out gauge
# usually has an assimilated gauge 5 to 10 km away, and a link within 5 km a bit less than half
# the time.
#
# ## 2. The static maps
# FieldSense's own maps, made afresh each hour with no memory, and scored as it scores them:
#
# | name | map |
# |---|---|
# | R | radar alone |
# | C, G, CG | IDW (inverse-distance weighting, Chapter 7) of the links, of the gauges, of both |
# | MFB | **mean-field bias**: the radar times one factor for the whole map, chosen so that it matches the links or gauges on average |
# | KED | **kriging with external drift** (below) |
#
# The table reproduces FieldSense's ranking
# (`projects/maps/multisensor/results/merging/ranking_openrainer_heldout_gauges.csv`) to the last
# digit. `n` is the number of gauge-hours scored, `bias` the total map rain over total gauge rain
# minus 1.

# %%
t = openrainer.fieldsense_table()
C = t.common.values
OBS = t.obs.values


def score(e, sel=None):
    sel = C if sel is None else C & sel
    e, r = e[sel], OBS[sel]
    ok = np.isfinite(e) & np.isfinite(r)
    e, r = e[ok], r[ok]
    return dict(n=int(ok.sum()), nrmse=np.sqrt(np.mean((e - r) ** 2)) / r.mean(),
                corr=np.corrcoef(e, r)[0, 1], bias=e.sum() / r.sum() - 1)


STATIC = {"radar": "R", "links rnn line": "C (links, line IDW)", "gauges": "G (gauges, IDW)",
          "links rnn + gauges": "CG", "radar mfb [rnn]": "R adjusted by links (MFB)",
          "radar mfb [gauges]": "R adjusted by gauges (MFB)", "radar ked [gauges]": "KED: R + gauges",
          "radar ked [rnn + gauges]": "KED: R + links + gauges"}
table = {f"static {v}": score(t[k].values) for k, v in STATIC.items()}
print(pd.DataFrame(table).T.round(3).to_string())

# %% [markdown]
# **Kriging and KED in one paragraph.** IDW weights each gauge by 1/distance², the same everywhere.
# **Kriging** picks the weights from the data instead: it measures how fast rain at two gauges
# stops being alike as they move apart, and weights accordingly. **KED** (kriging with external
# drift) adds a known map as a trend. Here it fits gauge ≈ a + b·radar at the gauges, uses that on
# the radar everywhere, and kriges what is left over. A toy with four gauges, a radar 50 % high,
# and a held-out gauge under a shower:

# %%
ex_xg = np.array([0.0, 4.0, 11.0, 15.0])         # four gauges on a line [km]
ex_truth_g = np.array([2.0, 5.0, 3.0, 1.0])     # what they read [mm/h]
ex_radar_g = 1.5 * ex_truth_g                   # the radar reads 50 % high
ex_x0, ex_truth0 = 7.5, 9.0                     # a held-out gauge under a shower...
ex_radar0 = 1.5 * ex_truth0                     # ...that the radar sees, 50 % high
ex_w = 1 / np.abs(ex_xg - ex_x0) ** 2           # IDW weights
ex_w /= ex_w.sum()
ex_b, ex_a = np.polyfit(ex_radar_g, ex_truth_g, 1)   # gauge = a + b * radar, by least squares
print(f"fitted at the gauges: gauge = {ex_a:.2f} + {ex_b:.2f} x radar")
print(f"at the held-out gauge (truth {ex_truth0:.1f} mm/h):")
print(f"  radar                  {ex_radar0:5.2f}")
print(f"  IDW of the gauges      {ex_w @ ex_truth_g:5.2f}")
print(f"  KED: a + b x radar     {ex_a + ex_b * ex_radar0:5.2f}")

# %% [markdown]
# The fit learns that the radar is 1.5 times too high (b = 0.67) and the radar supplies the
# shower that no gauge sits under. IDW cannot invent a shower between its gauges (3.6 against 9).
# Here the radar is exactly 1.5 times the truth, so nothing is left to krige; in real data the
# leftovers are kriged on top.
#
# On the real table: the best map is KED of the radar on the gauges (1.27). The radar gives the
# pattern and the gauges fix its level, which is 51 % too high. Gauges alone (IDW, 1.58) are the
# second-best family. Adding the links to KED makes it worse (1.42), and so does adding them to the
# gauge IDW (1.60). The link map alone (2.07, scored only where it exists) is about as poor as the
# raw radar (2.21).
#
# ## 3. The twin, same settings as Gothenburg
# The twin is Chapter 10's ensemble Kalman filter (EnKF, Chapter 3): 40 copies of the rain field
# that move with the storm and are pulled towards each reading. Its **mean** is their average; its
# **now map** adds an IDW of what the mean misses at its sensors. `E-L` and `E-LP` are Chapter 10's
# radar-error twin, which keeps the radar and makes its correction factor the state.
#
# One job per (mix, storm, fold) in `tools/italy_runs.py`. Each job keeps the twin at every gauge
# cell; here the values are matched to FieldSense's rows, fold by fold.

# %%
def twin_column(mix, kind):
    out = np.full(len(t), np.nan)
    for ev in EVENTS:
        rows = np.flatnonzero(t.event.values == ev)
        for fold in (range(openrainer.FOLDS) if "P" in mix else [None]):
            d = np.load(CACHE / f"{mix}_{ev}_f{'all' if fold is None else fold}.npz")
            r = rows if fold is None else rows[t.fold.values[rows] == fold]
            si = pd.Index(d["station"]).get_indexer(t.station.values[r])
            ti = pd.Index(pd.DatetimeIndex(d["time"])).get_indexer(pd.DatetimeIndex(t.time.values[r]))
            out[r] = d[kind][ti, si]
    return out


TW = {(m, k): twin_column(m, k) for m in MIXES for k in ("mean", "now")}
for m in MIXES:
    table[f"twin {m} (mean)"] = score(TW[m, "mean"])
    table[f"twin {m} (now map)"] = score(TW[m, "now"])
T = pd.DataFrame(table).T
print(T.loc[[k for k in T.index if not (k.startswith("twin") and ("+" in k or "4km" in k))]].round(3).to_string())

# %% [markdown]
# Out of the box, the twin is poor in Italy.
# * Its best mix is the radar alone (2.02), barely better than the raw radar (2.21) and still 28 %
#   high.
# * Every mix that assimilates gauges or links is *worse* than that: gauges alone 2.60 (35 % low),
#   everything 2.12 (49 % high).
# * The radar-error twin, Chapter 10's best way to use the radar, ties the full twin (2.12).
# * Nothing comes near the gauge IDW (1.58), let alone KED (1.27).
#
# ## 4. Why the twin fails here
# One storm, one fold, the gauge-only twin: what it believes at the gauges it assimilates, hour by
# hour. Left: the wettest gauge each hour (orange) and the twin at the same cells (blue; dashed
# with the gauges observed in log space). Right: every gauge-hour, twin against gauge on log axes;
# a perfect twin would sit on the grey diagonal.

# %%
s0 = openrainer.Storm(FIG_EVENT, hold_out=0)
idx = np.arange(len(s0.times))
gu = s0.cells(s0.pws["x"], s0.pws["y"])
Gu = s0.pws_rain(idx)
trace = {}
for lab, kw in [("linear", {}), ("log", dict(point_log=True))]:
    o = system.run(s0, idx, "P", **kw)
    trace[lab] = o["mean"][:, gu[0], gu[1]]
fig, axes = plt.subplots(1, 2, figsize=(14, 3.8), constrained_layout=True)
ax = axes[0]
ax.plot(s0.times, np.nanmax(Gu, 1), color=viz.DATA, lw=1.5, label="gauges: wettest")
ax.plot(s0.times, np.nanmax(trace["linear"], 1), color=viz.TWIN, lw=1.5, label="twin P (as Gothenburg): wettest of the same cells")
ax.plot(s0.times, np.nanmax(trace["log"], 1), color=viz.TWIN, lw=1.5, ls="--", label="twin P, gauges observed in log space")
ax.set(ylabel="mm/h", title="The wettest assimilated gauge, and the twin there")
ax.legend(fontsize=8)
ax = axes[1]
ok = np.isfinite(Gu)
for lab, ls in [("linear", "-"), ("log", "--")]:
    ax.loglog(np.clip(Gu[ok], 0.05, None), np.clip(trace[lab][ok], 0.05, None), ".", ms=2, alpha=0.3,
              color=viz.TWIN if ls == "-" else viz.AQUA, label=f"twin P, {lab}")
ax.plot([0.05, 80], [0.05, 80], color=viz.MUTED, lw=1)
ax.set(xlabel="gauge [mm/h]", ylabel="twin mean at the gauge [mm/h]", title="Every assimilated gauge-hour")
ax.legend(fontsize=8, markerscale=6)
viz.save(fig, "13_why.png")
plt.show()
for lab, M in trace.items():
    e, r = M[ok], Gu[ok]
    print(f"twin P, gauges {lab:6s}: at its own gauges NRMSE {np.sqrt(np.mean((e - r) ** 2)) / r.mean():.2f}, "
          f"bias {e.sum() / r.sum() - 1:+.0%}")

# %%
for m in ("LPR", "LPR+"):
    end = pd.Series({e: np.median(np.load(CACHE / f"{m}_{e}_f0.npz")["radar_factor"]) for e in EVENTS})
    print(f"twin {m:4s}: learned radar factor, median over the storm's hours: median {end.median():.2f} "
          f"(range {end.min():.2f} to {end.max():.2f})")
ratio = pd.Series({e: t.radar[C & (t.event.values == e)].sum() / OBS[C & (t.event.values == e)].sum() for e in EVENTS})
print(f"radar / gauges per storm: median {ratio.median():.2f} (range {ratio.min():.2f} to {ratio.max():.2f})")

# %% [markdown]
# Three things go wrong, and each one is visible above.
#
# **1. One update an hour cannot reach a shower.** In summer the wettest gauge reads 25 to
# 55 mm/h in cells that appear and vanish within the hour. Between hours the twin's field relaxes
# towards 0.1 mm/h, so before each update it is nearly dry. The gauges are observed in mm/h, and a
# nearly dry ensemble barely varies in mm/h, so the Kalman gain is tiny. The twin never rises above
# about 10 mm/h, even at the gauges it assimilates (NRMSE 3.33 there, 70 % low; left panel, solid
# line). In Gothenburg the same twin got twelve updates an hour and could climb step by step.
# Observing the gauges in log space, as the radar already is, makes the update linear in the state
# and lets one update move the field as far as it needs (dashed line, NRMSE 1.54 at its own
# gauges).
#
# **2. The radar's bias never moves.** The twin estimates the radar's log-bias b (the radar reads
# $e^b$ times the rain) as part of its state, but the bias has no process noise: the filter
# assumes it never changes. Then every update counts as more evidence for one fixed number, the
# gain shrinks towards zero, and the estimate stops moving. A **random walk** fixes this: before
# each update, the bias is allowed a small random step, so its uncertainty never reaches zero and
# the filter keeps listening. A toy with the scalar Kalman filter of Chapter 2, a radar factor that
# drifts from 0.85 to 1.45, and one noisy look at it per update:

# %%
ex_rng = np.random.default_rng(130)
ex_n = 48                                                   # 48 hourly updates
ex_true_b = np.log(np.linspace(0.85, 1.45, ex_n))           # the radar's true log-bias drifts
ex_obs = ex_true_b + ex_rng.normal(0, 0.1, ex_n)            # each update: a noisy look at it
ex_est = {}
for ex_q in (0.0, 0.05):                                    # random-walk step (std) per update
    ex_b, ex_P, ex_track = 0.0, 0.5 ** 2, []
    for ex_y in ex_obs:
        ex_P += ex_q ** 2                                   # predict: the bias may have moved
        ex_K = ex_P / (ex_P + 0.1 ** 2)                     # Kalman gain
        ex_b, ex_P = ex_b + ex_K * (ex_y - ex_b), (1 - ex_K) * ex_P
        ex_track.append(ex_b)
    ex_est[ex_q] = np.exp(ex_track)
    print(f"step std {ex_q:.2f}: gain at the last update {ex_K:.2f}, final factor {ex_est[ex_q][-1]:.2f} "
          f"(true {np.exp(ex_true_b[-1]):.2f})")
ex_fig, ex_ax = plt.subplots(figsize=(8, 3.2))
ex_ax.plot(np.exp(ex_true_b), color=viz.INK, lw=2.2, label="true radar factor")
ex_ax.plot(np.exp(ex_obs), ".", color=viz.DATA, ms=4, label="what each update sees")
ex_ax.plot(ex_est[0.0], color=viz.MUTED, lw=1.8, label="no process noise (frozen)")
ex_ax.plot(ex_est[0.05], color=viz.TWIN, lw=1.8, label="random walk")
ex_ax.set(xlabel="update", ylabel="radar factor", title="Learning a drifting radar bias")
ex_ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# Without process noise the gain falls to 0.02 and the estimate lags far behind (1.12 against a
# true 1.45). With the random walk the gain stays at 0.39 and the estimate follows. The real twin
# is worse than the toy: its first update sees about 1000 radar cells at once, so its ensemble
# spread collapses straight away. The factor stays where it landed, 0.82 to 0.86 in every storm,
# i.e. "the radar reads low", while the radar is 1.45 times the gauges in the median storm. This
# is a bug in the twin, not a property of Italy, and it was there in Chapters 10 and 12 as well.
# A small random walk on the bias (`q_bias=0.02` per 5 min, like the one on the velocity) lets it
# learn: 1.0 to 1.5, median 1.15.
#
# **3. An hour is too long for the twin's motion.** The twin's value in Gothenburg came from
# carrying the field from one 5-min step to the next. A toy shows what an hourly step does to
# that: showers at one point, each living 30 minutes, seen every 5 minutes and as hourly means.
# How much does one step say about the next?

# %%
ex_rng = np.random.default_rng(13)
ex_t = np.arange(0, 24 * 60 * 20, 5)                       # 20 days of 5-min steps [min]
ex_rain = np.zeros(ex_t.size)
for ex_s in ex_rng.uniform(0, ex_t[-1] - 30, 160):        # 160 showers, each lives 30 min
    ex_age = ex_t - ex_s
    ex_on = (ex_age >= 0) & (ex_age < 30)
    ex_rain[ex_on] += 20 * np.sin(np.pi * ex_age[ex_on] / 30)   # rises and dies within 30 min
ex_hourly = ex_rain.reshape(-1, 12).mean(1)               # hourly mean rate, as in these data


def ex_lag1(r):
    """Correlation of each step with the next one: how much a step says about the next."""
    return np.corrcoef(r[:-1], r[1:])[0, 1]


print(f"step-to-step correlation: 5-min steps {ex_lag1(ex_rain):.2f}, hourly steps {ex_lag1(ex_hourly):.2f}")
ex_fig, ex_ax = plt.subplots(figsize=(9, 3))
ex_m = ex_t < 24 * 60
ex_ax.plot(ex_t[ex_m] / 60, ex_rain[ex_m], color=viz.DATA, lw=1.2, label="every 5 min")
ex_ax.stairs(ex_hourly[:24], np.arange(25), color=viz.TWIN, lw=1.8, label="hourly mean")
ex_ax.set(xlabel="hour", ylabel="rain at one point [mm/h]",
          title="30-minute showers, seen every 5 min and every hour (first day)")
ex_ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# Every 5 minutes, a shower is seen over six steps and each step predicts the next well
# (correlation 0.88). Every hour, a shower falls into one step or two, and the next hour is
# unrelated (correlation about 0). Carrying last hour's field forward then adds nothing.
#
# That is what happens to the twin. Summer showers grow, move and die within the hour, so last
# hour's field says little about this hour's. The forecast step adds almost nothing, and the twin
# is left as an interpolator. As an interpolator it is worse than IDW: its corrections spread with
# a 6 km noise scale and a 15 km localisation, and between gauges they fall back to a nearly dry
# background, where IDW copies the nearest gauge.
#
# ## 5. Two fixes, and the cost of the coarse radar
# A `+` mix has both fixes: gauges observed in log space and a random walk on the radar bias.
# `R-4km` is the radar-only twin with the radar observed every 4 km, as in Gothenburg. In the
# chart, orange bars are FieldSense's static maps and blue bars twins.

# %%
rows = ["static R", "static G (gauges, IDW)", "static KED: R + gauges", "twin R (mean)", "twin R-4km (mean)",
        "twin P (now map)", "twin P+ (now map)", "twin LPR (now map)", "twin LPR+ (now map)", "twin E-LP (now map)"]
print(T.loc[rows].round(3).to_string())

# %%
show = ["static R", "static C (links, line IDW)", "static G (gauges, IDW)", "static R adjusted by gauges (MFB)",
        "static KED: R + links + gauges", "static KED: R + gauges", "twin L (now map)", "twin R (mean)",
        "twin P (now map)", "twin LPR (now map)", "twin E-LP (now map)", "twin P+ (now map)", "twin LPR+ (now map)"]
order = T.loc[show].sort_values("nrmse")
cols = [viz.ORANGE if "static" in k else viz.TWIN for k in order.index]
fig, ax = plt.subplots(figsize=(8, 5.4))
ax.barh(range(len(order)), order.nrmse, color=cols, height=0.7)
ax.set_yticks(range(len(order)), order.index)
ax.invert_yaxis()
for i, v in enumerate(order.nrmse):
    ax.text(v + 0.02, i, f"{v:.2f}", va="center", fontsize=9, color=viz.INK)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=viz.ORANGE), plt.Rectangle((0, 0), 1, 1, color=viz.TWIN)],
          labels=["static map (FieldSense)", "twin"], loc="upper right", fontsize=8)
ax.set(xlim=(0, order.nrmse.max() * 1.12), xlabel="hourly NRMSE at held-out gauges (lower is better)",
       title="Emilia-Romagna, 10 storms")
viz.save(fig, "13_scores.png")
plt.show()

# %% [markdown]
# With both fixes the full twin improves from 2.12 to **1.93** and its bias from +49 % to +10 %;
# the gauge-only twin from 2.60 to 2.30. That makes the full twin the best twin and better than
# the raw radar, but still behind the gauge IDW (1.58) and far behind KED (1.27).
#
# The coarse radar (every 6 km instead of 4 km) is not the reason: the radar-only twin with the
# Gothenburg spacing scores 2.00 against 2.02. (On the storm of section 4 alone the difference
# looked larger, 1.92 against 2.21; over all 10 storms it is 0.02.)
#
# ## 6. Near the links and far from them, storm by storm
# First, every map scored separately at gauges within 5 km of a link and further away. Then each
# storm on its own, with a bootstrap over storms (resampling the 10 storms with replacement) for
# the gap between the fixed twin and KED.

# %%
near = t.km_to_link.values <= 5
rows = {}
for lab, col in [("static C (links)", t["links rnn line"].values), ("static G (gauges)", t["gauges"].values),
                 ("static KED: R + gauges", t["radar ked [gauges]"].values),
                 ("static KED: R + links + gauges", t["radar ked [rnn + gauges]"].values),
                 ("twin P+ (now map)", TW["P+", "now"]), ("twin LPR (now map)", TW["LPR", "now"]),
                 ("twin LPR+ (now map)", TW["LPR+", "now"])]:
    rows[lab] = {"<= 5 km of a link": score(col, near)["nrmse"], "> 5 km": score(col, ~near)["nrmse"]}
print(f"gauge-hours: {(C & near).sum()} within 5 km of a link, {(C & ~near).sum()} further")
print(pd.DataFrame(rows).T.round(3).to_string())

per = {}
for e in EVENTS:
    sel = t.event.values == e
    per[e] = {"radar": score(t.radar.values, sel)["nrmse"], "gauges IDW": score(t["gauges"].values, sel)["nrmse"],
              "KED R+G": score(t["radar ked [gauges]"].values, sel)["nrmse"],
              "twin LPR+": score(TW["LPR+", "now"], sel)["nrmse"]}
PS = pd.DataFrame(per).T
print(PS.round(2).to_string())
d = PS["twin LPR+"] - PS["KED R+G"]
rng = np.random.default_rng(0)
boot = np.array([d.values[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)])
print(f"twin LPR+ - KED, mean over storms: {d.mean():+.3f} (95 % interval {np.percentile(boot, 2.5):+.3f} "
      f"to {np.percentile(boot, 97.5):+.3f}); twin better in {(d < 0).sum()} of {len(d)} storms")
d = PS["twin LPR+"] - PS["radar"]
print(f"twin LPR+ - radar: {d.mean():+.3f}; twin better in {(d < 0).sum()} of {len(d)} storms")

# %% [markdown]
# * **The links do not help the twin even where they are.** Within 5 km of a link the fixed twin
#   scores 1.92, further away 1.95. KED, which uses no links, is better on both sides (1.20 and
#   1.32).
# * **Storm by storm**, the fixed twin beats the raw radar in 8 of 10 storms and the gauge IDW in
#   one (30 August). It never beats KED: on average it is 0.65 worse (95 % interval over storms
#   0.44 to 0.91).
# * Two storms, 6 August and 30 August, have NRMSE above 3 for every map. They are the two driest
#   (0.21 and 0.37 mm/h at the gauges), and a few local showers dominate their error.
#
# ## 7. One storm in the twin
# The heaviest hour of the storm of 17 August 2022, all on one colour scale. Triangles are the
# held-out gauges, filled with their own reading: a good map has the same colour around each
# triangle as inside it.

# %%
d0 = np.load(CACHE / f"LPR+_{FIG_EVENT}_f0.npz")
dP = np.load(CACHE / f"P+_{FIG_EVENT}_f0.npz")
dL = np.load(CACHE / f"L_{FIG_EVENT}_fall.npz")
k = int(np.nanargmax(np.nanmean(s.radar(slice(None)), (1, 2))))
fields = [(np.nan_to_num(s.radar([k])[0]), "Radar"), (dL["map_now"][k], "Twin L: now map"),
          (dP["map_now"][k], "Twin P+: now map"), (d0["map_now"][k], "Twin LPR+: now map")]
vm = np.nanpercentile(fields[0][0], 99.5)
gk = s.gauge_rain([k])[0]
held = inside & (g["fold"] == 0)
fig, axes = plt.subplots(2, 2, figsize=(15, 7.6), constrained_layout=True)
for ax, (F, ttl) in zip(axes.ravel(), fields):
    ax.grid(False)
    im = ax.imshow(F, origin="lower", cmap=viz.FIELD, vmin=0, vmax=vm, extent=ext)
    ax.scatter(g["x"][held], g["y"][held], c=gk[held], cmap=viz.FIELD, vmin=0, vmax=vm, marker="^", s=40,
               edgecolors=viz.BLUE, linewidths=1)
    ax.set(title=ttl, xticks=[], yticks=[])
plt.colorbar(im, ax=axes, shrink=0.8, label="mm/h (triangles: held-out gauges, their own reading)")
fig.suptitle(f"{s.times[k]:%d %b %Y %H:%M}", x=0.01, ha="left", fontweight="bold")
viz.save(fig, "13_maps.png")
plt.show()

# %% [markdown]
# * The radar shows a wide band of rain with embedded cells.
# * The links-only twin has rain only along the links, with white speckle where the now map's
#   correction is negative and is clipped to zero.
# * The gauge-only twin is a field of gauge-sized blobs: in log space each gauge pulls its own few
#   cells to its value, and between gauges the field falls back towards the dry background.
# * With the radar the band comes back, but with the same blobs on top.
#
# ## Summary
# * **The twin does not transfer to hourly data with a dense gauge network.** Untuned, its best map
#   (radar only, 2.02) barely beats the raw radar (2.21); adding gauges or links makes it worse.
#   FieldSense's KED (1.27) and even the gauge IDW (1.58) are far better.
# * **Two causes are fixable.** Observe point sensors in log space, so one update can reach a
#   shower; give a sensor's bias a random walk, or it freezes at its first estimate. Fixed, the
#   full twin reaches 1.93 with a +10 % bias: the best twin, still behind KED in every storm.
# * **The third cause is the data.** A twin earns its keep by carrying the field through time. At
#   one step an hour, showers do not survive from step to step (toy: correlation 0.88 at 5 min,
#   about 0 at 1 h), and the twin is an interpolator with a worse spatial model than kriging. When
#   the time step is long compared with the life of a rain cell, a static merge is the right tool.
# * **The links add nothing here**, to the twin or to FieldSense's merges, with 300 gauges 5 km
#   apart. This matches FieldSense's finding for this network.
# * **The frozen bias was in Chapters 10 and 12 too.** Rerun with both fixes, Gothenburg's now map
#   does not change (1.06), and in New York the unfrozen bias runs off (0.58 to 0.84). The random
#   walk helps only where other sensors pin the rain level, as 300 gauges do here.
