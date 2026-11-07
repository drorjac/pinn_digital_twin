# %% [markdown]
# # Chapter 7 · Project: a digital twin of rainfall seen by microwave links (simulated truth)
# 2D · *Rain twin, part 1*
#
# **In plain words.** Phone towers pass data to each other over radio beams, and rain weakens
# those beams. So a phone network is, by accident, a large network of rain sensors. This chapter
# builds a twin that turns those weakened signals into a rain map and, more usefully, into a
# forecast of where the rain will be in the next hour. We test it on simulated rain, where the true
# answer is known, so we can see exactly how well it does.
#
# **The sensors.** The beams are **commercial microwave links (CMLs)**: fixed radio connections
# between two towers. A link does not measure rain at a point. It measures the **average rain
# along its path**, a few hundred metres to ten kilometres long.
#
# **What was known.** FieldSense and pcpn_maps, the earlier projects this one builds on, turn link
# readings into maps by **IDW** (inverse-distance weighting: each map point is a weighted average
# of nearby readings, and closer readings weigh more). They found two things:
# * the maps are good where links are dense;
# * **a link map cannot be nowcast on its own.** A *nowcast* is a forecast for the next hour or
#   two. The rain blobs in a link map are anchored to the links, so extrapolating their apparent
#   motion is no better than holding the map still (FieldSense, `nowcasting/pysteps`).
#
# **What the twin adds.** It keeps a **physical state**, the rain field *and its motion*, that
# lives between the links and moves with the storm. The links only correct it. Every piece comes
# from Chapters 1 to 6:
#
# | Twin part | Here | Chapter |
# |---|---|---|
# | state | log rain rate on a grid + storm velocity $(u, v)$ | Ch. 3 (state augmentation) |
# | model | semi-Lagrangian advection, relaxation to a background, stochastic growth/decay | Ch. 3 (advection) |
# | observation operator $H$ | average of the field along each link path | Ch. 1 ($H$), Ch. 2 |
# | synchronisation | localised ensemble Kalman filter, 40 members | Ch. 3 (EnKF, localization) |
# | prediction | run the ensemble forward without data | Ch. 3, Ch. 6 |
#
# Terms in the table are explained where they are used below. This notebook tests the twin where
# we **know the truth**: the rain fields and the link network come from FieldSense's simulator
# (`core.simulation`). Chapter 8 runs it on real links in Gothenburg.

# %%
import sys, os, time; sys.path.insert(0, "..")
FIELDSENSE = os.environ.get("FIELDSENSE_DIR", os.path.expanduser("~/PycharmProjects/FieldSense"))
sys.path.insert(0, FIELDSENSE)
import warnings; warnings.filterwarnings("ignore", category=RuntimeWarning)
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import HTML
from dtwin import viz
from core.simulation.rain_fields import Grid, StratiformField, ConvectiveField
from core.simulation.moving_fields import sequence
from core.simulation.cml_network import synthesize_network
from raintwin import RainTwin, line_idw, scores
viz.set_style()

# %% [markdown]
# ## 1. The observation operator: what a link sees
# **From signal loss to rain.** Raindrops absorb and scatter the microwave signal. The loss per
# kilometre, the *specific attenuation* $k$ [dB/km], grows with the rain rate $R$ [mm/h] as a
# power law, $k = a R^b$. The constants $a$ and $b$ depend on the link's frequency (the median
# here is about 23 GHz) and $b$ is close to 1. A link measures its total loss over the path.
# Dividing by the length gives the average $k$, and inverting the power law gives a rain rate.
#
# A toy link, 3 km long, crossing three 1 km cells. The constants are illustrative.

# %%
# Toy link, 3 km long, crossing three 1 km cells. The constants a, b are illustrative
# (roughly a 23 GHz link); real values depend on frequency and polarisation.
ex_a, ex_b = 0.12, 1.05
ex_cells = np.array([0.0, 2.0, 10.0])               # rain in each cell [mm/h]
ex_km = np.array([1.0, 1.0, 1.0])                   # path length inside each cell [km]
for ex_Rc in (ex_cells, ex_cells[::-1], np.full(3, ex_cells.mean())):
    ex_A = np.sum(ex_a * ex_Rc ** ex_b * ex_km)      # total signal loss the link measures [dB]
    ex_Rlink = (ex_A / ex_km.sum() / ex_a) ** (1 / ex_b)   # invert k = a R^b for the mean k
    print(f"cells {ex_Rc} mm/h -> loss {ex_A:.2f} dB -> link rain {ex_Rlink:.2f} mm/h "
          f"(plain average {ex_Rc.mean():.2f})")

# %% [markdown]
# Two lessons:
# * Because $b$ is close to 1, the link's rain (4.13 mm/h) is close to the plain average of the
#   cells (4.00 mm/h).
# * The link cannot tell *where* on its path the rain fell: rain at the start or at the end gives
#   the same reading.
#
# So we model a link as a row of weights over the cells it crosses, here $[1/3, 1/3, 1/3]$. In
# this chapter the simulator skips the attenuation step and hands each link its path-average rain
# directly, plus noise. The real data in Chapter 8 also arrive already converted to rain.
#
# **The general form.** A link from $(x_a, y_a)$ to $(x_b, y_b)$ reports
#
# $$y_\ell = \frac{1}{|\ell|}\int_\ell R\,ds \;+\; \text{noise} \;\approx\; \sum_j H_{\ell j} R_j .$$
#
# `raintwin.path_operator` samples 24 points along each path and spreads each point bilinearly
# onto its four neighbouring cells. Each row of $H$ is then a thin line of weights that sum to one.
# It's the same $H$ as in Chapter 1, but a link "selects" a whole line of cells instead of one.
#
# In the figure, the left panel is the simulated network (grey lines are links, orange dots are
# towers). The right panel adds up six rows of $H$: each bright line is one link's weights.

# %%
grid = Grid(n=64, dx_km=0.5)                      # 32 km x 32 km, 500 m cells
net = synthesize_network(grid, n_links=90)        # FieldSense's tower-and-neighbour topology
x = grid.x_km
X, Y = np.meshgrid(x, x)
links = dict(xa=net.xa, ya=net.ya, xb=net.xb, yb=net.yb)
print(net.summary())

probe = RainTwin(x, x, links)                     # only to build H here
H = probe.H
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
ax = axes[0]
for i in range(net.n_links):
    ax.plot([net.xa[i], net.xb[i]], [net.ya[i], net.yb[i]], color=viz.INK2, lw=1)
ax.plot(np.r_[net.xa, net.xb], np.r_[net.ya, net.yb], "o", color=viz.DATA, ms=3)
ax.set(aspect="equal", xlim=(0, 32), ylim=(0, 32), xlabel="x [km]", ylabel="y [km]",
       title=f"{net.n_links} links (orange: towers)")
ax = axes[1]
ax.grid(False)
im = ax.imshow(np.asarray(H[:6].sum(0)).reshape(64, 64), origin="lower", extent=(0, 32, 0, 32),
               cmap=viz.FIELD)
plt.colorbar(im, ax=ax, label="weight")
ax.set(xlabel="x [km]", title="Rows of H for 6 links: weights along each path")
plt.show()

# %% [markdown]
# ## 2. Truth and observations
# Two kinds of rain from FieldSense's generators. Velocities are $(u, v)$: $u$ towards the east,
# $v$ towards the north.
# * **stratiform**: widespread, smooth rain from layered cloud, moving at (14, 5) km/h
# * **convective**: compact, intense showers (cells), moving at (22, −8) km/h
#
# The rain does not just slide along. As it moves, it also changes, with a 60-minute
# *decorrelation time*: after about an hour the pattern is mostly new, as cells grow and die.
# There is one frame every 5 minutes for 6 hours.
#
# Link readings are the path average plus two kinds of noise: 10% *multiplicative* (proportional
# to the rain) and 0.2 mm/h *additive* (the same size whatever the rain). The figure shows the
# truth halfway through, with the links drawn on top.

# %%
T, DT_H = 72, 5 / 60
rng = np.random.default_rng(0)

def make_case(model, seed=3):
    seq = sequence(model, grid, T, dt_min=5, evolve_tau_min=60, seed=seed)
    y_true = np.array([H @ f.ravel() for f in seq.frames])
    y_obs = np.clip(y_true * (1 + 0.1 * rng.standard_normal(y_true.shape))
                    + 0.2 * rng.standard_normal(y_true.shape), 0, None)
    return seq, y_obs

cases = {"stratiform": make_case(StratiformField()), "convective": make_case(ConvectiveField())}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
for ax, (name, (seq, _)) in zip(axes, cases.items()):
    ax.grid(False)
    im = ax.imshow(seq.frames[36], origin="lower", extent=(0, 32, 0, 32), cmap=viz.FIELD,
                   vmax=np.percentile(seq.frames[36], 99.5))
    for i in range(net.n_links):
        ax.plot([net.xa[i], net.xb[i]], [net.ya[i], net.yb[i]], color=viz.INK, lw=0.6, alpha=0.5)
    plt.colorbar(im, ax=ax, label="mm/h")
    ax.set(title=f"{name}: truth at t = 3 h, moving at {seq.velocity_kmh} km/h", xlabel="x [km]")
plt.show()

# %% [markdown]
# ## 3. Running the twin
# The twin is an **ensemble Kalman filter (EnKF**, Chapter 3): 40 copies of the state, called
# *members*. Their average is the twin's best guess and their spread is its uncertainty. The loop
# is the one from Chapters 2–3:
#
# ```
# initialise: members = log(IDW map of the first readings) + smooth noise; velocity ~ N(0, 15² km²/h²)
# every 5 minutes:
#     forecast  : advect each member with its own velocity, relax towards the background, add noise
#     analysis  : EnKF update of every member's field AND velocity from the 90 link readings
# ```
#
# * **Advect** means move the rain with the wind. The twin does it *semi-Lagrangian* style: the
#   new value in each cell is read from the place the rain came from, one time step upwind.
# * **Relax towards the background** means each step pulls the field a little towards a typical
#   light-rain level. Without data the forecast slowly fades to that level.
# * **Localization** (Chapter 3): a link only corrects cells within 15 km of it.
#
# **Why log space?** Rain is never negative, and its errors are multiplicative ("this cell is 30%
# too strong"), not additive. A Kalman update adds a correction. On $R$ itself that can push light
# rain below zero. On $z = \log(R + 0.1)$ adding a correction *multiplies* $R + 0.1$ by a factor,
# which keeps it positive. Four members at one cell, and one correction:

# %%
ex_R = np.array([0.5, 1.0, 2.0, 4.0])                # four members' rain at one cell [mm/h]
print("update in R  (add -1.5 mm/h):", ex_R - 1.5)
ex_z = np.log(ex_R + 0.1)
print("update in z  (add -0.7)     :", (np.exp(ex_z - 0.7) - 0.1).round(2),
      f"  each R + 0.1 multiplied by e^-0.7 = {np.exp(-0.7):.2f}")

# %% [markdown]
# In $R$ the two lightest members go negative. In $z$ every member is halved and stays positive.
# The price is that the link operator becomes nonlinear in $z$ ($R = e^z - 0.1$). The EnKF does not
# mind: it never needs a derivative of $H$, only each member's predicted readings.
#
# **How does it learn the velocity?** Exactly as the toy example of Chapter 3 learned κ. Members
# with the right velocity predict link readings that match better. The ensemble correlation
# between "velocity" and "predicted readings" carries the correction.

# %%
def run_twin(seq, y_obs, n_fc_every=6, seed=1):
    tw = RainTwin(x, x, links, periodic=True, seed=seed)       # the simulator's domain is periodic
    idws = np.array([line_idw(y_obs[k], net.xa, net.ya, net.xb, net.yb, X, Y) for k in range(T)])
    tw.initialise(idws[0], vel_std=15)
    log = {"mean": [], "spread": [], "V": [], "nis": [], "fc": {}}
    for k in range(T):
        if k:
            tw.forecast(DT_H)
        st = tw.analysis(y_obs[k])
        log["mean"].append(tw.mean); log["spread"].append(tw.spread)
        log["V"].append(tw.V.copy()); log["nis"].append(st["nis"] / st["m"])
        if k >= 24 and k % n_fc_every == 0 and k + 12 < T:
            log["fc"][k] = tw.predict(12, DT_H)[0]                 # 5..60 min ahead
    for key in ("mean", "spread", "V", "nis"):
        log[key] = np.array(log[key])
    log["idw"] = idws
    return tw, log

runs = {}
for name, (seq, y_obs) in cases.items():
    t0 = time.time()
    runs[name] = run_twin(seq, y_obs)
    print(f"{name}: {T} cycles in {time.time() - t0:.0f}s")

# %% [markdown]
# ## 4. Estimation: the map at "now"
# *Estimation* asks: what is the rain right now? The baseline is IDW. By hand, with three sensors
# at 1, 2 and 4 km from a target point, reading 6, 2 and 0 mm/h, and weights $1/d^2$:

# %%
ex_d = np.array([1.0, 2.0, 4.0])                     # distance from the target to each sensor [km]
ex_y = np.array([6.0, 2.0, 0.0])                     # sensor readings [mm/h]
ex_w = 1 / ex_d ** 2                                 # IDW weights, power 2
print("weights      :", ex_w, " normalised:", (ex_w / ex_w.sum()).round(2))
print(f"IDW estimate : {np.sum(ex_w * ex_y) / ex_w.sum():.2f} mm/h")

# %% [markdown]
# The nearest sensor carries 76% of the weight, so the estimate (4.95 mm/h) sits close to its
# reading. **Line IDW** (`raintwin.line_idw`) does the same with five virtual sensors spaced along
# each link, each carrying the link's reading.
#
# The figure compares four maps at $t$ = 4 h: the truth, line IDW, the twin's ensemble mean, and
# the twin's ensemble spread (its uncertainty). Look at the gaps between links.

# %%
seq, y_obs = cases["stratiform"]
tw, log = runs["stratiform"]
k = 48
vmax = np.percentile(seq.frames[k], 99.5)
panels = [(seq.frames[k], "Truth", viz.FIELD, (0, vmax)),
          (log["idw"][k], "Line IDW of the links (baseline)", viz.FIELD, (0, vmax)),
          (log["mean"][k], "Twin: ensemble mean", viz.FIELD, (0, vmax)),
          (log["spread"][k], "Twin: ensemble spread", viz.UNCERTAINTY, (0, None))]
fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), constrained_layout=True)
for ax, (F, ttl, cm, (lo, hi)) in zip(axes, panels):
    ax.grid(False)
    im = ax.imshow(F, origin="lower", extent=(0, 32, 0, 32), cmap=cm, vmin=lo, vmax=hi)
    for i in range(net.n_links):
        ax.plot([net.xa[i], net.xb[i]], [net.ya[i], net.yb[i]], color=viz.INK, lw=0.5, alpha=0.4)
    plt.colorbar(im, ax=ax, label="mm/h", shrink=0.85)
    ax.set(title=ttl, xticks=[], yticks=[])
fig.suptitle(f"Stratiform rain at t = {k*5/60:.0f} h", x=0.02, ha="left", fontweight="bold")
viz.save(fig, "07_rain_twin_maps.png")
plt.show()

# %% [markdown]
# The spread map shows the twin's own uncertainty: low along the links, high in the gaps.
# IDW has no such map.
#
# Next, two scores over the whole run. The left two panels show the **correlation** of each map
# with the truth, every 5 minutes. Correlation is 1 when the map is high where the truth is high
# and low where it is low, and 0 when there is no relation; it ignores the overall level. The
# right panel shows the storm velocity the twin learned (band: ±2 ensemble spreads; dotted: the
# true values).

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 3.6), constrained_layout=True)
tt = np.arange(T) * 5 / 60
for j, (name, (seq, _)) in enumerate(cases.items()):
    tw, log = runs[name]
    c_tw = [scores(log["mean"][k], seq.frames[k])["corr"] for k in range(T)]
    c_idw = [scores(log["idw"][k], seq.frames[k])["corr"] for k in range(T)]
    axes[j].plot(tt, c_idw, color=viz.MUTED, label="line IDW")
    axes[j].plot(tt, c_tw, color=viz.TWIN, label="twin")
    axes[j].set(xlabel="t [h]", ylabel="correlation with truth", title=f"{name}: map skill", ylim=(0, 1))
    axes[j].legend()
for j, (name, (seq, _)) in enumerate(cases.items()):
    V = runs[name][1]["V"]
    for comp, col in [(0, viz.BLUE), (1, viz.ORANGE)]:
        m, s = V[:, :, comp].mean(1), V[:, :, comp].std(1)
        axes[2].fill_between(tt, m - 2 * s, m + 2 * s, color=col, alpha=0.12 if j == 0 else 0.06, lw=0)
        axes[2].plot(tt, m, color=col, ls="-" if j == 0 else "--",
                     label=f"{name} {'u' if comp == 0 else 'v'}")
        axes[2].axhline(seq.velocity_kmh[comp], color=col, lw=0.8, ls=":")
axes[2].set(xlabel="t [h]", ylabel="km/h", title="Learned storm velocity (dotted: truth)")
axes[2].legend(fontsize=7, ncol=2)
plt.show()
for name, (seq, _) in cases.items():
    log = runs[name][1]
    ct = np.mean([scores(log["mean"][k], seq.frames[k])["corr"] for k in range(24, T)])
    ci = np.mean([scores(log["idw"][k], seq.frames[k])["corr"] for k in range(24, T)])
    print(f"{name:11s} map correlation (t > 2 h): twin {ct:.2f}   IDW {ci:.2f}   "
          f"velocity {log['V'][-1].mean(0).round(1)} km/h (true {seq.velocity_kmh})")

# %% [markdown]
# **Reading the result.** As a *map*, the twin is about as good as IDW: correlation 0.76 vs 0.77
# on smooth stratiform rain, 0.44 vs 0.43 on cells. That's honest and expected. With 90 links over
# 32 km, most information about the current field is *in the links*, and IDW already uses it.
#
# The twin also learned the storm's motion from the links alone: (14.6, 3.0) km/h against a true
# (14, 5) for stratiform rain, and (23.1, −2.2) against (22, −8) for the cells, where the
# north-south part is less accurate. A map has no motion, and that is what the next section uses.

# %% [markdown]
# ## 5. Prediction: nowcasting 5–60 minutes ahead
# **Why motion matters, on a toy.** One 3 km wide shower on a 40 km strip moves east at 20 km/h.
# We forecast 30 minutes ahead in three ways and score each by its correlation with the truth.

# %%
ex_x = np.linspace(0, 40, 401)                       # a 40 km strip
ex_blob = lambda c: np.exp(-0.5 * ((ex_x - c) / 3.0) ** 2)   # 3 km wide shower centred at c
ex_now, ex_later = ex_blob(10.0), ex_blob(10.0 + 20.0 * 0.5)  # moves 20 km/h for 30 min
ex_fc = {"persistence (hold still)": ex_now,
         "moved at 15 km/h (wrong speed)": ex_blob(10.0 + 15.0 * 0.5),
         "moved at 20 km/h (true speed)": ex_blob(10.0 + 20.0 * 0.5)}
ex_fig, ex_ax = plt.subplots(figsize=(9, 2.8))
ex_ax.plot(ex_x, ex_later, color=viz.INK, lw=2.5, label="truth in 30 min")
for (ex_lab, ex_f), ex_col, ex_ls in zip(ex_fc.items(), [viz.MUTED, viz.ORANGE, viz.TWIN], ["--", "-.", ":"]):
    ex_ax.plot(ex_x, ex_f, color=ex_col, ls=ex_ls, lw=1.5,
               label=f"{ex_lab}: corr {np.corrcoef(ex_f, ex_later)[0, 1]:.2f}")
ex_ax.set(xlabel="x [km]", ylabel="rain [mm/h]", title="A 30-minute forecast of one moving shower")
ex_ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# Holding the map still puts the rain 10 km behind, so the correlation is negative (−0.28). Even a
# wrong speed helps (0.78), and the true speed is perfect (1.00). Real rain also grows and dies, so
# no method reaches 1 for long.
#
# **The real test.** Every 30 minutes the twin forecasts the next hour with no new data. We
# compare against:
# * **IDW persistence**: the current link map held still (*persistence* means "tomorrow is like
#   today"). FieldSense found this impossible to beat by extrapolating link maps.
# * **Lagrangian persistence of the truth**: the *true* field moved at the *true* velocity. This is
#   the ceiling for any method that only moves rain around.

# %%
hz = np.arange(1, 13)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), constrained_layout=True, sharey=True)
summary = {}
for ax, (name, (seq, _)) in zip(axes, cases.items()):
    log = runs[name][1]
    sk = {"twin": [], "IDW persistence": [], "ceiling": []}
    for h in hz:
        a, b, c = [], [], []
        for k, P in log["fc"].items():
            a.append(scores(P[h - 1], seq.frames[k + h])["corr"])
            b.append(scores(log["idw"][k], seq.frames[k + h])["corr"])
            c.append(scores(seq.lagrangian_persistence(k, h), seq.frames[k + h])["corr"])
        sk["twin"].append(np.mean(a)); sk["IDW persistence"].append(np.mean(b)); sk["ceiling"].append(np.mean(c))
    summary[name] = sk
    ax.plot(hz * 5, sk["ceiling"], color=viz.INK, ls=":", label="ceiling: true field, true motion")
    ax.plot(hz * 5, sk["twin"], "o-", color=viz.TWIN, ms=4, label="digital twin")
    ax.plot(hz * 5, sk["IDW persistence"], "s-", color=viz.MUTED, ms=4, label="IDW map held still")
    ax.set(xlabel="lead time [min]", title=f"{name}: forecast skill")
    ax.legend(fontsize=8)
axes[0].set_ylabel("correlation with truth")
viz.save(fig, "07_rain_twin_nowcast.png")
plt.show()
for name, sk in summary.items():
    print(f"{name:11s} 30 min: twin {sk['twin'][5]:.2f}  IDW persistence {sk['IDW persistence'][5]:.2f}  "
          f"ceiling {sk['ceiling'][5]:.2f}   |  60 min: twin {sk['twin'][11]:.2f}  IDW {sk['IDW persistence'][11]:.2f}")

# %% [markdown]
# **This is what the twin adds.** Because its state carries the motion, its forecast follows the
# storm, while the link map stays anchored to the links. At 30 minutes:
# * stratiform: twin 0.53, IDW held still 0.22, ceiling 0.64. The twin closes most of the gap.
# * convective: twin 0.12, IDW held still 0.01, ceiling 0.28. Everything decays fast (cells live
#   about an hour), but the twin keeps a clear lead at 15–30 minutes.

# %% [markdown]
# ## 6. Is the twin honest about its uncertainty?
# As in Chapters 2–3 we use the **NIS** (normalised innovation squared): the squared gap between
# the link readings and what the twin predicted, divided by the size of gap the twin expected.
# Per link it should be about 1 if the spread matches the actual error.

# %%
fig, ax = plt.subplots(figsize=(9, 3.2))
for j, name in enumerate(cases):
    ax.plot(tt, runs[name][1]["nis"], color=viz.SERIES[j], lw=1, label=name)
ax.axhline(1, color=viz.INK, ls="--", lw=1)
ax.set(xlabel="t [h]", ylabel="NIS / number of links", yscale="log",
       title="Above 1: the twin is more confident than it should be")
ax.legend()
plt.show()

# %% [markdown]
# NIS sits at about 1.4 for stratiform rain (nearly honest) and about 4 for convective rain
# (over-confident). A smooth, 3-cell-wide model error can't represent cells popping up between
# links. Better model error for convection is the first research direction listed below.
#
# The animation plays the convective case: truth, line IDW and the twin side by side.

# %%
seq, _ = cases["convective"]
log = runs["convective"][1]
sel = np.arange(0, T, 2)
vm = np.percentile(seq.frames, 99.5)
anim = viz.animate_2d([seq.frames[sel], log["idw"][sel], log["mean"][sel]], sel * 5 / 60,
                      ["Truth (convective)", "Line IDW", "Digital twin"],
                      vlims=[(0, vm)] * 3, L=32.0, size=3.3, interval=140)
HTML(anim.to_jshtml())

# %% [markdown]
# ## Summary
# * A link reports the **average rain along its path**. As a twin observation operator it's just
#   a sparse matrix $H$ whose rows are lines of weights.
# * An EnKF in log-rain space (rain stays positive, errors are multiplicative) with the **storm
#   velocity in the state** learns the motion from the links alone: (14.6, 3.0) km/h against a true
#   (14, 5).
# * **Estimation:** about as good as IDW (map correlation 0.76 vs 0.77 stratiform, 0.44 vs 0.43
#   convective).
# * **Prediction:** at 30 minutes, correlation 0.53 vs 0.22 for the link map held still
#   (stratiform), because the twin's state moves with the storm.
# * Known weaknesses: over-confidence for convective rain (NIS about 4), and the forecast decays
#   toward the background because there is no growth model.
#
# **Research directions (for a FieldSense project)**
# 1. Convective model error: random cell birth instead of smooth multiplicative noise.
# 2. A spatially varying motion field (a coarse velocity grid in the state) instead of one vector.
# 3. Add personal weather stations (PWS) and rain gauges as point observations: the same `path_operator` with $x_a = x_b$.
# 4. Assimilate radar too, and let the links correct it, which is the merging problem as a twin.
#
# **Next: Chapter 8** runs the same twin on 364 real links in Gothenburg, scored against rain
# gauges that the twin never sees.
