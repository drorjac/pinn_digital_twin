# %% [markdown]
# # Chapter 4 · Reduced-order models: a twin that runs in real time
# 2D
#
# **In plain words.** A full simulation of the tank tracks thousands of numbers and is too slow to
# run many times a second. But the patterns the tank actually makes are simple: a few blobs being
# swirled and smoothed. So we learn a short list of typical shapes from past simulations, and
# describe each moment as "this much of shape 1, that much of shape 2, ...". Tracking a few dozen
# such amounts instead of thousands of cells makes the twin about 100 times faster, fast enough to
# run in real time.
#
# Chapter 3's EnKF ran 40 full simulations every step. A 64×64 field has 4,096 numbers, but the
# fields a tank produces are **far more structured than random**. **Reduced-order models (ROMs)**
# find a few dozen fixed spatial patterns $\phi_i(x,y)$ (the **modes**) and evolve only their
# weights $a_i(t)$:
#
# $$c(x,y,t) \approx \bar c(x,y) + \sum_{i=1}^{r} a_i(t)\,\phi_i(x,y),\qquad r \ll n$$
#
# Here $\bar c$ is the average field, $r$ the number of modes kept and $n$ the number of grid cells.
#
# | Tool | Question it answers |
# |---|---|
# | **POD** (proper orthogonal decomposition, i.e. SVD/PCA of snapshots) | which spatial patterns carry the energy? |
# | **DMD** (dynamic mode decomposition) | which patterns oscillate or decay, and at which rates? |
# | **Operator inference** | a small linear dynamical system $a_{k+1} = A_r a_k$ learned from data |
# | **QR sensor placement** | where should $p$ sensors go to recover the $r$ modes? |
# | **Reduced Kalman filter** | real-time data assimilation in mode space |
#
# Builds on Chapters 1–3 and on the singular value decomposition (SVD), introduced below.
#
# %%
import sys; sys.path.insert(0, "..")
import time
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import HTML
from dtwin import viz
from dtwin.solvers import AdvDiff2D, random_blobs, Heat1D
from dtwin.rom import POD, DMD, qr_sensors, gappy_reconstruct
from dtwin.sensors import flat_to_xy
from dtwin.assimilation import KalmanFilter
viz.set_style()

# %% [markdown]
# ## 0. Warm-up: what a mode is, and the SVD
# **A mode is a fixed shape in space.** Its weight says how much of that shape is present at each
# instant. A tiny made-up example: a rod of 5 cells whose temperature is always a mix of two
# shapes, a hump in the middle and a tilt from left to right. Six snapshots, each a row of the
# **snapshot matrix** $X$:

# %%
ex_hump = np.array([0., 1., 2., 1., 0.])
ex_tilt = np.array([-2., -1., 0., 1., 2.])
ex_w1 = np.array([1.0, 2.0, 3.0, 3.0, 2.0, 1.0])     # weight of the hump at times 0..5
ex_w2 = np.array([0.5, 0.0, -0.5, 0.5, 0.0, -0.5])   # weight of the tilt
ex_X = np.outer(ex_w1, ex_hump) + np.outer(ex_w2, ex_tilt)
print("X (6 snapshots x 5 cells):\n", ex_X)

ex_U, ex_S, ex_Vt = np.linalg.svd(ex_X, full_matrices=False)
print("singular values sigma_i:", ex_S.round(3))
print("energy share sigma_i^2 / sum(sigma^2):", (ex_S**2 / (ex_S**2).sum()).round(3))
print("mode 1 (v_1):", ex_Vt[0].round(3))
print("mode 2 (v_2):", ex_Vt[1].round(3))
ex_X1 = ex_S[0] * np.outer(ex_U[:, 0], ex_Vt[0])     # keep one mode only
print(f"relative error keeping 1 mode: {np.linalg.norm(ex_X1 - ex_X) / np.linalg.norm(ex_X):.3f}")

# %% [markdown]
# Thirty numbers, but only two non-zero singular values: the SVD finds that the data are built
# from two shapes. Mode 1 is the hump (up to sign and scale), mode 2 the tilt. Their
# **energy** shares ($\sigma_i^2$ over the total) say how much of the data each carries: 94% and
# 6%. Keeping only the hump leaves a relative error of 0.237, which is $\sqrt{0.056}$, the square
# root of the energy thrown away. Real data are never exactly rank 2, but their singular values
# still drop fast, and that is what makes compression work.
#
# **The SVD in general:** $X = \sum_i \sigma_i\,\mathbf u_i \mathbf v_i^\top$. Each term is
# *one spatial pattern* $\mathbf v_i$ (a mode) times *one time signal* $\sigma_i \mathbf u_i$ (its
# weight over time). The terms come sorted from largest $\sigma_i$ to smallest. Keep the first $r$
# and you have the **best possible** rank-$r$ approximation in the least-squares sense
# (Eckart-Young theorem). Applied to snapshots, this is called **POD** (proper orthogonal
# decomposition).
#
# Now the heated rod of Chapter 1, with a heater that wanders and changes power: 751 snapshots
# of 121 cells.

# %%
rod = Heat1D(nx=121, alpha=0.01, dt=0.02)
src = lambda x, t: (0.6 + 0.3 * np.sin(t)) * np.exp(-((x - 0.5 - 0.2 * np.sin(0.4 * t)) / 0.06) ** 2)
t_rod, X_rod = rod.simulate(np.zeros(121), 750, source=src)
pod_rod = POD().fit(X_rod)
print(f"snapshot matrix X: {X_rod.shape[0]} snapshots x {X_rod.shape[1]} cells")
for r in [1, 2, 3, 5, 8]:
    rec = pod_rod.decode(pod_rod.encode(X_rod, r))
    rel = np.linalg.norm(rec - X_rod) / np.linalg.norm(X_rod - pod_rod.mean)
    print(f"r = {r}:  energy captured {pod_rod.energy[r-1]:.4%}   relative error {rel:.2e}")

fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), constrained_layout=True)
axes[0].semilogy(np.arange(1, 21), pod_rod.singular_values[:20] / pod_rod.singular_values[0], "o-",
                 color=viz.TWIN, ms=4)
axes[0].set(xlabel="mode i", ylabel="σ_i / σ_1", title="Singular values fall off fast")
for i in range(3):
    axes[1].plot(rod.x, pod_rod.modes[:, i], color=viz.SERIES[i], label=f"mode {i+1}")
axes[1].set(xlabel="x", title="The first three spatial modes")
axes[1].legend()
r = 3
viz.spacetime(axes[2], pod_rod.decode(pod_rod.encode(X_rod, r)) - X_rod, rod.x, t_rod,
              cmap=viz.DIVERGING, vmin=-0.01, vmax=0.01, label="error")
axes[2].set_title(f"Rank-{r} reconstruction error (scale ±0.01)")
plt.show()

# %% [markdown]
# Left: the singular values, on a log scale. Middle: the first three modes. Right: the error
# left after keeping three modes, over space (x) and time.
#
# Three numbers per instant, instead of 121, capture 98.8% of the energy (about 11% error).
# Eight numbers bring the error below 1%. Mode 1 looks like "the average hump", mode 2 like "the
# hump shifted left or right", and mode 3 like "narrower or wider". POD finds the physically
# meaningful degrees of freedom by itself.
#
# A sharp front that *moves* across the domain needs many more modes. A fixed set of patterns
# has to represent the front at every position it visits, so the singular values decay slowly.
# This is the *Kolmogorov n-width* problem, back in the caveats at the end.
#
# Now the 2D tank.

# %%
rng = np.random.default_rng(21)

# %% [markdown]
# ## 1. Training data: many runs of the full model
# 40 trajectories (simulation runs) from random initial contaminations, 61 snapshots each (every
# 0.5 time units, 2,440 in all). One extra trajectory is held out as the **test** case: the ROM never
# sees it during training. The full-order model (FOM, the full 64×64 solver) runs all of them at
# once. The panels show the test run at four times.

# %%
N_GRID = 64
fom = AdvDiff2D(n=N_GRID, kappa=1e-3, flow_amplitude=0.02, dt=0.025)   # full-order model
X, Y = fom.X, fom.Y
n_traj, save_every, T = 41, 20, 30.0
C0 = np.array([random_blobs(X, Y, rng, n_blobs=rng.integers(2, 5)) for _ in range(n_traj)])
t0 = time.time()
ts, C = fom.simulate(C0, T, save_every=save_every)     # (n_snap, n_traj, 64, 64)
fom_time = (time.time() - t0) / n_traj
C = C.transpose(1, 0, 2, 3)                            # (n_traj, n_snap, 64, 64)
train, test = C[:-1], C[-1]
dts = ts[1] - ts[0]
snapshots = train.reshape(-1, N_GRID**2)
print(f"{snapshots.shape[0]} training snapshots of size {snapshots.shape[1]}; "
      f"full model: {fom_time*1e3:.0f} ms per trajectory (batched)")

fig, axes = viz.snapshot_grid([test[i] for i in (0, 10, 30, 60)], [f"test run, t = {ts[i]:.0f}" for i in (0, 10, 30, 60)],
                              vmin=0, label="c", size=2.6)
plt.show()

# %% [markdown]
# ## 2. POD: the energy is concentrated in a few modes
# Same SVD, now on the 2,440 × 4,096 matrix of training snapshots. We do *not* subtract the mean
# field here: the dynamics are linear and have no source, so an empty tank (the zero field) must
# be representable. Left: singular values. Right: cumulative energy, the share of
# $\sum\sigma_i^2$ captured by the first $r$ modes, with the $r$ needed for 90%, 99% and 99.9%.

# %%
pod = POD().fit(snapshots, r=200, center=False)
r90, r99, r999 = (pod.rank_for(f) for f in (0.9, 0.99, 0.999))

fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), constrained_layout=True)
axes[0].semilogy(pod.singular_values[:200] / pod.singular_values[0], color=viz.TWIN)
axes[0].set(xlabel="mode index", ylabel="σ_i / σ_1", title="Singular values decay fast")
axes[1].plot(np.arange(1, 201), pod.energy[:200], color=viz.TWIN)
for r_, lab, col in [(r90, "90%", viz.AQUA), (r99, "99%", viz.YELLOW), (r999, "99.9%", viz.ORANGE)]:
    axes[1].axvline(r_, color=col, ls="--", lw=1.2)
    axes[1].text(r_ + 2, 0.55, f"{lab}: r = {r_}", color=viz.INK2, fontsize=9, rotation=90)
axes[1].set(xlabel="number of modes r", ylabel="cumulative energy", title="Energy captured by r modes",
            xscale="log")
plt.show()

# %% [markdown]
# The first 12 modes, each a 64×64 pattern (red positive, blue negative). Mode 1 is one broad
# blob; higher modes have more and smaller blobs, the way higher harmonics have more wiggles.

# %%
fig, axes = plt.subplots(2, 6, figsize=(14, 5), constrained_layout=True)
for i, ax in enumerate(axes.flat):
    m = pod.modes[:, i].reshape(N_GRID, N_GRID)
    lim = np.abs(m).max()
    viz.field(ax, m, cmap=viz.DIVERGING, vmin=-lim, vmax=lim, cbar=False, title=f"mode {i+1}")
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("POD modes: from large-scale patterns to finer swirls", x=0.02, ha="left", fontweight="bold")
viz.save(fig, "07_pod_modes.png")
plt.show()

# %% [markdown]
# ## 3. How many modes do we need for the *test* run?
# **Encode** a test snapshot (compute its $r$ mode weights, $a = \Phi^\top c$ with $\Phi$ the
# matrix whose columns are the modes), then **decode** it back ($\Phi a$) and measure what was lost.
# Left: the error against $r$. Right: one snapshot rebuilt from 5, 20 and 80 modes, next to the
# full field.

# %%
test_flat = test.reshape(len(ts), -1)
ranks = [2, 5, 10, 20, 40, 80, 150]
proj_err = [np.linalg.norm(pod.decode(pod.encode(test_flat, r)) - test_flat) / np.linalg.norm(test_flat) for r in ranks]

k = 12
fig = plt.figure(figsize=(14, 3.4), constrained_layout=True)
gs = fig.add_gridspec(1, 5, width_ratios=[1.4, 1, 1, 1, 1])
ax = fig.add_subplot(gs[0])
ax.loglog(ranks, proj_err, "o-", color=viz.TWIN)
ax.set(xlabel="r", ylabel="relative error", title="Projection error, unseen run")
vmax = test[k].max()
for j, r_ in enumerate([5, 20, 80]):
    rec = pod.decode(pod.encode(test_flat[k], r_)).reshape(N_GRID, N_GRID)
    viz.field(fig.add_subplot(gs[j + 1]), rec, vmin=0, vmax=vmax, cbar=False, title=f"r = {r_}")
viz.field(fig.add_subplot(gs[4]), test[k], vmin=0, vmax=vmax, cbar=False, title=f"full (n = {N_GRID**2})")
plt.show()

# %% [markdown]
# ## 4. DMD: dynamics as decaying, rotating modes
# POD gives shapes but says nothing about how they move. **DMD** (dynamic mode decomposition)
# fits the best linear map $x_{k+1}\approx A x_k$ from one trajectory: "next snapshot = matrix
# times this snapshot". The eigenvalues $\lambda_j$ of $A$ (complex numbers) say how each pattern
# evolves per step:
# * $|\lambda_j|$ is the factor its size is multiplied by: below 1 it decays
# * $\arg\lambda_j$ (the angle of $\lambda_j$ in the complex plane) is how far it rotates per step
#
# A 2-number example: a point that turns by 10° and shrinks by 5% each step, like a blob carried
# round a vortex while it fades. We generate 30 steps, then recover $A$ from the data alone by
# least squares (Chapter 0's line fit, with a matrix instead of a slope).

# %%
ex_th = np.deg2rad(10)
ex_A = 0.95 * np.array([[np.cos(ex_th), -np.sin(ex_th)],
                        [np.sin(ex_th),  np.cos(ex_th)]])
ex_traj = [np.array([1.0, 0.0])]
for ex_step in range(30):
    ex_traj.append(ex_A @ ex_traj[-1])
ex_traj = np.array(ex_traj)                                       # (31 snapshots, 2)

ex_Afit = np.linalg.lstsq(ex_traj[:-1], ex_traj[1:], rcond=None)[0].T   # x_{k+1} = A x_k
ex_eig = np.linalg.eigvals(ex_Afit)
print("fitted A:\n", ex_Afit.round(4))
print("eigenvalues:", ex_eig.round(4))
print(f"|lambda| = {np.abs(ex_eig[0]):.3f} (5% decay per step),  "
      f"angle = {np.degrees(abs(np.angle(ex_eig[0]))):.1f} degrees per step")

ex_fig, ex_ax = plt.subplots(figsize=(4, 4))
ex_ax.plot(ex_traj[:, 0], ex_traj[:, 1], "o-", color=viz.TWIN, ms=3)
ex_ax.set(aspect="equal", xlabel="$x_1$", ylabel="$x_2$", title="Rotate 10°, shrink 5% per step")
plt.show()

# %% [markdown]
# The fit recovers $A$ exactly, and its eigenvalues give back the decay and the rotation. On the
# tank the state has 4,096 numbers, so DMD first projects onto $r = 25$ POD modes, fits $A$ there
# and diagonalises it. Left plot: the eigenvalues; all inside the unit circle means every pattern
# decays. Right: the same as growth rate and frequency per unit time ($\omega = \ln\lambda/\Delta t$),
# with dot size the mode's amplitude.

# %%
dmd = DMD().fit(test_flat[:40], r=25, dt=dts)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
th = np.linspace(0, 2 * np.pi, 300)
axes[0].plot(np.cos(th), np.sin(th), color=viz.MUTED, lw=1)
axes[0].scatter(dmd.eigs.real, dmd.eigs.imag, s=40, color=viz.TWIN, edgecolor="white", zorder=3)
axes[0].set(aspect="equal", xlabel="Re λ", ylabel="Im λ", title="DMD eigenvalues inside the unit circle")
axes[1].scatter(dmd.omega.imag, dmd.omega.real, s=40 + 300 * np.abs(dmd.b) / np.abs(dmd.b).max(),
                color=viz.ORANGE, edgecolor="white", alpha=0.8)
axes[1].set(xlabel="frequency Im ω", ylabel="growth rate Re ω",
            title="Continuous-time spectrum (size = mode amplitude)")
plt.show()

pred = dmd.predict(len(ts))   # snapshots 0-39 are a fit, 40+ are an extrapolation
dmd_err = np.linalg.norm(pred - test_flat, axis=1) / np.linalg.norm(test_flat, axis=1)

# %% [markdown]
# ## 5. Operator inference: a ROM that generalises to new initial conditions
# DMD from one trajectory only knows that trajectory. **Operator inference** does the same
# least-squares fit as the 2-number example above, but on the POD weights of **all** 40 training
# runs, with $R = 40$ modes:
# $$a_{k+1} = A_r a_k,\qquad A_r = \arg\min \sum\|a_{k+1}-A_r a_k\|^2$$
# $A_r$ is a 40×40 matrix: the ROM. We then forecast the unseen test run from its initial
# condition only, and compare speed with the full model.
#
# Left plot: forecast error over time. Orange is DMD fitted to this very run (snapshots before the
# dotted line), so it is not a fair forecast; blue is the ROM, which never saw this run; dashed
# grey is the best any 40-mode model could do. Right: wall time for one run.

# %%
R = 40
Phi = pod.modes[:, :R]
A_tr = pod.encode(train.reshape(-1, N_GRID**2), R).reshape(train.shape[0], len(ts), R)
A0, A1 = A_tr[:, :-1].reshape(-1, R), A_tr[:, 1:].reshape(-1, R)
Ar = np.linalg.lstsq(A0, A1, rcond=None)[0].T
print(f"max |eig(A_r)| = {np.abs(np.linalg.eigvals(Ar)).max():.4f}  (<= 1: stable; the eigenvalue 1 is mass conservation)")

t0 = time.time()
a = [Phi.T @ test_flat[0]]
for _ in range(len(ts) - 1):
    a.append(Ar @ a[-1])
rom_pred = np.array(a) @ Phi.T
rom_time = time.time() - t0
t0 = time.time()
fom.simulate(C0[-1], T, save_every=save_every)
fom_single = time.time() - t0
rom_err = np.linalg.norm(rom_pred - test_flat, axis=1) / np.linalg.norm(test_flat, axis=1)
proj_floor = np.linalg.norm(Phi @ (Phi.T @ test_flat.T) - test_flat.T, axis=0) / np.linalg.norm(test_flat, axis=1)

fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), constrained_layout=True, gridspec_kw={"width_ratios": [1.5, 1]})
axes[0].semilogy(ts, dmd_err, color=viz.ORANGE, label="DMD (fit on first 40 snapshots of this run)")
axes[0].axvline(ts[39], color=viz.ORANGE, ls=":", lw=1)
axes[0].semilogy(ts, rom_err, color=viz.TWIN, label=f"operator-inference ROM (r={R}, never saw this run)")
axes[0].semilogy(ts, proj_floor, color=viz.MUTED, ls="--", lw=1.2, label="best possible with r modes")
axes[0].set(xlabel="t", ylabel="relative error", title="Forecasting an unseen run from its initial state")
axes[0].legend(fontsize=8)
axes[1].bar(["full model\n(4096 states)", f"ROM\n({R} states)"], [fom_single, rom_time],
            color=[viz.MUTED, viz.TWIN], width=0.5)
axes[1].set(yscale="log", ylabel="wall time (s)", title=f"ROM is {fom_single/rom_time:.0f}x faster")
plt.show()

# %% [markdown]
# The ROM follows the dashed floor. Its error is large at first, when the initial blobs are too
# sharp for 40 modes, and falls to a few percent as diffusion smooths them. In this run it is
# 107× faster than the full model. DMD fits its own run almost perfectly but its error grows a few
# time units into the extrapolation.
#
# ## 6. Where to put the sensors? QR pivoting
# With $p$ point sensors we want back the $r$ mode weights $a$. The sensors see
# $y = \Phi_{[\text{sensors}]}\,a$ + noise, where $\Phi_{[\text{sensors}]}$ keeps only the rows of
# $\Phi$ at the sensor cells (it plays the role of $H$). We solve for $a$ by least squares
# (**gappy reconstruction**). How much sensor noise gets amplified depends on the
# **condition number** of $\Phi_{[\text{sensors}]}$: near 1 is good, large is bad.
#
# A tiny case: 2 modes on 4 cells, 2 sensors. Two sensors where the modes look almost alike,
# versus two where they differ:

# %%
ex_m2 = np.array([1.0, 0.8, -0.8, -1.0])
ex_Phi = np.c_[np.full(4, 0.5), ex_m2 / np.linalg.norm(ex_m2)]   # 2 orthonormal modes (columns) on 4 cells
print("modes on the 4 cells (rows = cells):\n", ex_Phi.round(3))
ex_a_true = np.array([1.0, 0.5])
ex_noise = np.array([0.01, -0.01])                    # the same small sensor error in both layouts
for ex_cells in [[0, 1], [0, 3]]:
    ex_Hs = ex_Phi[ex_cells]
    ex_y = ex_Hs @ ex_a_true + ex_noise
    ex_a = np.linalg.solve(ex_Hs, ex_y)
    print(f"sensors at cells {ex_cells}: condition number {np.linalg.cond(ex_Hs):6.1f}, "
          f"recovered a = {ex_a.round(3)}  (true {ex_a_true})")

# %% [markdown]
# At cells 0 and 1 the two rows are nearly the same (0.5, 0.55 and 0.5, 0.44), so the sensors can
# hardly tell the modes apart: condition number 18, and a ±0.01 sensor error becomes an error of
# 0.18 in each weight. At cells 0 and 3 the rows differ (condition number 1.1) and the error in
# $a$ stays about the size of the sensor error. On a real grid we cannot try every layout, so **QR with column
# pivoting** on $\Phi^\top$ greedily picks one sensor at a time, each time the cell that adds the
# most new information, which keeps the condition number low (Manohar et al., 2018).
#
# Left plot: reconstruction error of the test run with 20 modes, against the number of sensors,
# for three layouts. Right: 25 QR and 25 random sensors over a map of where the modes are
# strongest; the condition number is under each map.

# %%
r_s = 20
Phi_s = pod.modes[:, :r_s]
zero = np.zeros(N_GRID**2)
noise = 0.002
ps = [20, 25, 30, 40, 60, 80]
layouts = {"QR-pivoted": lambda p: qr_sensors(Phi_s, p),
           "random": lambda p: rng.choice(N_GRID**2, p, replace=False),
           "regular grid": lambda p: (lambda q: (np.linspace(4, 59, q).round().astype(int)[:, None] * N_GRID
                                                 + np.linspace(4, 59, q).round().astype(int)[None]).ravel())(int(np.ceil(np.sqrt(p))))}
errs = {k: [] for k in layouts}
for name, f in layouts.items():
    for p in ps:
        e = []
        for trial in range(5 if name == "random" else 1):
            idx = f(p)
            rec = np.array([gappy_reconstruct(s[idx] + noise * rng.standard_normal(idx.size), idx, Phi_s, zero)
                            for s in test_flat[5:]])
            e.append(np.linalg.norm(rec - test_flat[5:]) / np.linalg.norm(test_flat[5:]))
        errs[name].append(np.median(e))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True, gridspec_kw={"width_ratios": [1.3, 1, 1]})
for i, (name, e) in enumerate(errs.items()):
    axes[0].semilogy(ps, e, "o-", color=[viz.TWIN, viz.MUTED, viz.ORANGE][i], label=name)
floor20 = np.linalg.norm(Phi_s @ (Phi_s.T @ test_flat[5:].T) - test_flat[5:].T) / np.linalg.norm(test_flat[5:])
axes[0].axhline(floor20, color=viz.INK2, ls="--", lw=1, label="POD projection floor")
axes[0].set(xlabel="number of sensors p", ylabel="relative reconstruction error",
            title=f"Sparse reconstruction with r = {r_s} POD modes")
axes[0].legend()
idx_qr = qr_sensors(Phi_s, 25)
idx_rand = rng.choice(N_GRID**2, 25, replace=False)
energy_map = np.sqrt((Phi_s**2).sum(1)).reshape(N_GRID, N_GRID)
for ax, idx, ttl in [(axes[1], idx_qr, "25 QR sensors"), (axes[2], idx_rand, "25 random sensors")]:
    viz.field(ax, energy_map, cmap=viz.UNCERTAINTY, cbar=False, title=ttl)
    xs_, ys_ = flat_to_xy(idx, N_GRID, fom.x)
    viz.sensors_2d(ax, xs_, ys_, s=40, facecolor=viz.ORANGE, edgecolor="white")
    cond = np.linalg.cond(Phi_s[idx])
    ax.set_xlabel(f"condition number {cond:.1f}")
plt.show()

# %% [markdown]
# **Reading the plot:**
# * At a tight budget ($p \approx r$) QR wins by a wide margin over random sensors. Random sensors
#   often cluster, which is the "cells 0 and 1" case above at scale: condition number 40.9 for 25
#   random sensors against 3.5 for 25 QR sensors.
# * With generous oversampling ($p \gg r$) any well-spread layout works, and the regular grid
#   catches up (from 30 sensors on it is slightly ahead).
# * Nobody reaches the dashed floor: the part of the field outside the 20 modes is still seen by
#   the sensors and gets wrongly blamed on the fitted weights (**aliasing**). More sensors cannot
#   fix this; only more modes (and then more sensors) can.
#
# ## 7. Putting it together: a reduced Kalman filter twin
# Combine the ROM dynamics $A_r$ with the QR sensors: a Kalman filter on the 40 mode weights
# instead of 4,096 cells. In Chapter 2's notation the state is $a$, the model is $A_r$, the
# observation operator is $H_r = \Phi_{[\text{sensors}]}$, and $Q_r$ is a small model-error
# covariance. We start the twin from an empty tank (it knows nothing about the initial
# contamination) and let 45 noisy QR sensors pull it in. The plot compares its error with the
# best the 40 modes allow; the animation shows reality, the twin and the twin's std side by side.

# %%
idx = qr_sensors(Phi, 45)
H_r = Phi[idx]
Q_r = np.diag(np.full(R, 1e-4))
kf = KalmanFilter(Ar, H_r, Q_r, np.eye(idx.size) * noise**2)
a_est, P = np.zeros(R), np.eye(R) * 0.5
est, sd = [], []
t0 = time.time()
for k in range(len(ts)):
    if k > 0:
        a_est, P = kf.predict(a_est, P)
    y = test_flat[k, idx] + noise * rng.standard_normal(idx.size)
    a_est, P, _, _ = kf.update(a_est, P, y)
    est.append(Phi @ a_est)
    sd.append(np.sqrt(np.einsum("ij,jk,ik->i", Phi, P, Phi)))
per_step = (time.time() - t0) / len(ts)
est, sd = np.array(est).reshape(-1, N_GRID, N_GRID), np.array(sd).reshape(-1, N_GRID, N_GRID)
kf_err = np.linalg.norm((est - test).reshape(len(ts), -1), axis=1) / np.linalg.norm(test_flat, axis=1)
print(f"reduced KF: {per_step*1e3:.2f} ms per assimilation cycle (incl. lifting to the full field)")

fig, ax = plt.subplots(figsize=(9, 3.2))
ax.semilogy(ts, kf_err, color=viz.TWIN, label="reduced KF twin (45 QR sensors)")
ax.semilogy(ts, proj_floor, color=viz.MUTED, ls="--", lw=1.2, label="POD projection floor (r = 40)")
ax.set(xlabel="t", ylabel="relative error", title="Real-time twin converges to the best the basis allows")
ax.legend()
plt.show()

sx, sy = flat_to_xy(idx, N_GRID, fom.x)
sel = np.arange(0, len(ts), 1)
anim = viz.animate_2d([test[sel], est[sel], sd[sel]], ts[sel], ["Reality", "Reduced KF twin", "Twin std"],
                      cmaps=[viz.FIELD, viz.FIELD, viz.UNCERTAINTY],
                      vlims=[(0, test[2:].max()), (0, test[2:].max()), (0, sd[3:].max())],
                      sensors=(sx, sy), size=3.3, interval=150)
HTML(anim.to_jshtml())

# %% [markdown]
# ## Summary
# * A **mode** is a fixed spatial pattern; the SVD (POD) finds the few that carry most of the
#   energy. The rod needs 3 modes for 98.8% of it; the tank needs 40 modes instead of 4,096 cells.
# * POD gives the basis, DMD the decay rates and rotation frequencies, and operator inference a
#   fast predictive model: a 40×40 matrix, 107× faster than the full model on an unseen run.
# * QR pivoting turns the basis into a **sensor-placement** tool: condition number 3.5 for 25 QR
#   sensors against 40.9 for 25 random ones.
# * ROM + Kalman filter = a twin that assimilates in a few milliseconds per cycle on a laptop,
#   including rebuilding the full 4,096-cell field.
#
# **Caveats:** linear ROMs struggle with strongly advective, moving sharp fronts (the Kolmogorov
# n-width problem). They are only as good as the training data's coverage. A change of physics
# (a new κ, a leak) moves the field away from anything seen in training, and detecting exactly that
# is a job for the capstone (Chapter 6).
#