# %% [markdown]
# # Chapter 0 · Start here: the basics behind every twin
#
# **In plain words.** A digital twin is a simulation that keeps listening to sensors. Chapters 1
# to 13 build such twins, first for a heated rod and a stirred tank, then for real rain. They use
# a small toolkit again and again: arrays, slopes, noise, matrices, fitting a line, and merging two
# uncertain numbers. This chapter shows each tool once, on numbers small enough to check by hand.
# If you already know them, skip to Chapter 1.
#
# | Section | Tool | Used in |
# |---|---|---|
# | 1 | NumPy arrays and slicing | every chapter |
# | 2 | A derivative is a slope; finite differences | Ch. 1, 3, 5 |
# | 3 | A model that steps in time (Euler) | Ch. 1, 3, 7 |
# | 4 | Noise, the mean, and why averaging helps | Ch. 1, 2, 7 |
# | 5 | A matrix as a sensor: $y = Hu$ | Ch. 1 to 13 |
# | 6 | Fitting a line: least squares | Ch. 2, 4 |
# | 7 | Merging two uncertain numbers: the core of the Kalman filter | Ch. 2, 3, 6 to 13 |
# | 8 | Scoring a map: RMSE and NRMSE | Ch. 7 to 13 |

# %%
import sys; sys.path.insert(0, "..")
import numpy as np
import matplotlib.pyplot as plt
from dtwin import viz
viz.set_style()
np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ---
# ## 1. Arrays: a field is a list of numbers
# A computer can't store a temperature at *every* point of a rod. It stores the temperature at a
# few grid points, in an **array**. Below, a rod of length 1 has 5 grid points.

# %%
x = np.linspace(0, 1, 5)        # 5 evenly spaced points from 0 to 1
u = np.array([0.0, 2.0, 5.0, 2.0, 0.0])   # temperature at each point
print("x       =", x)
print("u       =", u)
print("u[2]    =", u[2], "   (the middle point; counting starts at 0)")
print("u[1:-1] =", u[1:-1], "   (all but the two ends)")
print("u[2:]   =", u[2:], "   u[:-2] =", u[:-2])

# %% [markdown]
# Slices are the trick behind fast code. `u[2:]` is "each point's right neighbour" and `u[:-2]` is
# "each point's left neighbour", lined up with `u[1:-1]`. So one line computes something for
# every interior point at once, with no Python loop:

# %%
print("right - left =", u[2:] - u[:-2])

# %% [markdown]
# A 2D field (a tank, a rain map) is a 2D array. Many methods need it as one long vector, so we
# **flatten** it row by row. `reshape` goes back.

# %%
field = np.array([[1, 2, 3],
                  [4, 5, 6]])
vec = field.ravel()
print("2D field:\n", field)
print("flattened:", vec, "  back:", vec.reshape(2, 3).tolist())

# %% [markdown]
# ---
# ## 2. A derivative is a slope
# The derivative $du/dx$ says how fast $u$ changes as you move along $x$. On a grid with spacing
# $\Delta x$, we approximate it from neighbours:
#
# $$\frac{du}{dx}\Big|_i \approx \frac{u_{i+1} - u_{i-1}}{2\Delta x},\qquad
#   \frac{d^2u}{dx^2}\Big|_i \approx \frac{u_{i+1} - 2u_i + u_{i-1}}{\Delta x^2}$$
#
# The second derivative measures **curvature**: negative at a peak, positive in a valley, zero on
# a straight line. On our 5-point rod, $\Delta x = 0.25$. At the middle point:
#
# $$\frac{d^2u}{dx^2} \approx \frac{2 - 2\cdot 5 + 2}{0.25^2} = \frac{-6}{0.0625} = -96$$
#
# Negative: the middle is a peak. Heat flows out of peaks, so this point will cool. Chapter 1
# turns this observation into the heat equation.

# %%
dx = x[1] - x[0]
curv = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
print("curvature at the 3 interior points:", curv)

# %% [markdown]
# Is the approximation any good? Test it on $\sin x$, whose exact second derivative is
# $-\sin x$. Halving $\Delta x$ should cut the error by about four:

# %%
for h in [0.4, 0.2, 0.1, 0.05]:
    approx = (np.sin(1 + h) - 2 * np.sin(1) + np.sin(1 - h)) / h**2
    print(f"dx = {h:<5}  approx = {approx:.5f}   exact = {-np.sin(1):.5f}   error = {abs(approx + np.sin(1)):.1e}")

# %% [markdown]
# Each halving divides the error by 4. This is called **second-order accuracy**, and Chapter 1
# checks it more carefully.

# %% [markdown]
# ---
# ## 3. A model that steps in time
# Most physics says how fast something changes *now*. To get the future, take small steps. Take a
# cup of coffee cooling in a 20 °C room. Newton's law of cooling says the temperature $T$ drops in
# proportion to how much hotter it is than the room:
#
# $$\frac{dT}{dt} = -k\,(T - 20)$$
#
# **Euler's method** turns this into arithmetic: new value = old value + time step × rate.
#
# $$T^{k+1} = T^k + \Delta t\,\big(-k\,(T^k - 20)\big)$$
#
# By hand, with $T^0 = 90$, $k = 0.1$ per minute and $\Delta t = 1$ minute:
# * $T^1 = 90 + 1\cdot(-0.1\cdot 70) = 83$
# * $T^2 = 83 + 1\cdot(-0.1\cdot 63) = 76.7$
#
# The exact answer is $T(t) = 20 + 70\,e^{-kt}$. Compare:

# %%
k, dt, n = 0.1, 1.0, 40
T = np.empty(n + 1); T[0] = 90.0
for i in range(n):
    T[i + 1] = T[i] + dt * (-k * (T[i] - 20))
tt = np.arange(n + 1) * dt
print("first steps:", T[:3])

fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(tt, 20 + 70 * np.exp(-k * tt), color=viz.INK, label="exact")
ax.plot(tt, T, "o", ms=4, color=viz.TWIN, label="Euler, Δt = 1 min")
ax.set(xlabel="time [min]", ylabel="T [°C]", title="A model stepped in time")
ax.legend()
plt.show()

# %% [markdown]
# The dots follow the curve closely. This is what a **physics model** in a twin does: given today's
# state, it steps to tomorrow's. Chapter 1 does the same for a whole rod, where every grid point
# steps at once. That chapter also shows what goes wrong when $\Delta t$ is too large.
#
# The model is only as good as its inputs. If the room is really 25 °C and we assumed 20 °C, the
# prediction drifts away from the real cup, and nothing in the model notices. Fixing that is what
# the sensors are for.

# %% [markdown]
# ---
# ## 4. Noise, and why averaging helps
# Real sensors don't return the true value. They return the truth plus a random error, the
# **noise**. We usually model noise as **Gaussian** (the bell curve) with mean 0 and standard
# deviation $\sigma$: about 68 % of readings fall within $\pm\sigma$ of the truth, 95 % within
# $\pm 2\sigma$. The **variance** is $\sigma^2$.
#
# Five thermometer readings of a true 50 °C, with $\sigma = 2$:

# %%
rng = np.random.default_rng(5)
readings = 50 + 2 * rng.standard_normal(5)
print("readings:", readings)
print(f"mean = {readings.mean():.2f}   std = {readings.std(ddof=1):.2f}")

# %% [markdown]
# Each reading is off by about 2, but their mean is closer. Averaging $N$ independent readings
# shrinks the error to $\sigma/\sqrt{N}$: 4 readings halve it, 100 readings divide it by 10.
# Check it by repeating the experiment many times:

# %%
for N in [1, 4, 16, 100]:
    means = (50 + 2 * rng.standard_normal((5000, N))).mean(axis=1)
    print(f"N = {N:>3}: spread of the mean = {means.std():.3f}   theory 2/sqrt(N) = {2/np.sqrt(N):.3f}")

# %% [markdown]
# Two consequences come back later:
# * A twin that combines many sensors, or many moments in time, can be **more accurate than any
#   single sensor**.
# * Averaging only removes *random* error. A sensor that always reads 3 °C too high (a **bias**)
#   stays 3 °C too high however many readings you average. Chapters 9, 10 and 13 meet biased
#   sensors in real data.

# %% [markdown]
# ---
# ## 5. A matrix as a sensor: $y = Hu$
# The model knows the whole field $u$. The sensors see only a few numbers $y$. The link between
# them is a matrix $H$, the **observation operator**. Each row of $H$ is one sensor, and says
# which parts of the field that sensor sees.
#
# On our 5-point rod, put one thermometer at point 1 and another at point 3:

# %%
H = np.array([[0, 1, 0, 0, 0],
              [0, 0, 0, 1, 0]])
print("u     =", u)
print("H @ u =", H @ u, "   (the values at points 1 and 3)")

# %% [markdown]
# A sensor doesn't have to see a single point. A rain-measuring microwave link (Chapter 7) sees
# the **average** over a stretch of the field. Its row spreads equal weights over the cells it
# crosses:

# %%
H_link = np.array([[0, 1/3, 1/3, 1/3, 0]])    # one sensor averaging points 1, 2, 3
print("link sees", H_link @ u, " = (2 + 5 + 2) / 3")

# %% [markdown]
# Writing every sensor this way means the same code can handle thermometers, rain gauges, links
# and radar. Only $H$ changes.

# %% [markdown]
# ---
# ## 6. Fitting a line: least squares
# Often a model has an unknown number, a **parameter**, that we must learn from data. The simplest
# case: points that should lie on a line $y = a + bx$, but the measurements are noisy. **Least
# squares** picks the $a, b$ that make the sum of squared misses as small as possible:
#
# $$\min_{a,b}\;\sum_i \big(y_i - a - b\,x_i\big)^2$$
#
# By hand, with three points $(0, 1), (1, 3), (2, 4)$: the mean of $x$ is 1 and the mean of $y$
# is $8/3$. The best slope is
#
# $$b = \frac{\sum (x_i - \bar x)(y_i - \bar y)}{\sum (x_i - \bar x)^2}
#     = \frac{(-1)(-\tfrac53) + 0 + (1)(\tfrac43)}{1 + 0 + 1} = 1.5,\qquad
#   a = \bar y - b\,\bar x = \tfrac{8}{3} - 1.5 \approx 1.17$$
#
# NumPy gives the same answer, and works just as well with many points:

# %%
xs, ys = np.array([0.0, 1, 2]), np.array([1.0, 3, 4])
b_fit, a_fit = np.polyfit(xs, ys, 1)
print(f"by NumPy: a = {a_fit:.3f}, b = {b_fit:.3f}")

x_many = np.linspace(0, 10, 30)
y_many = 1.0 + 0.5 * x_many + rng.standard_normal(30)
b_m, a_m = np.polyfit(x_many, y_many, 1)
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(x_many, y_many, "o", color=viz.DATA, ms=4, label="noisy data")
ax.plot(x_many, 1.0 + 0.5 * x_many, color=viz.INK, label="truth: 1 + 0.5x")
ax.plot(x_many, a_m + b_m * x_many, "--", color=viz.TWIN, label=f"fit: {a_m:.2f} + {b_m:.2f}x")
ax.set(xlabel="x", ylabel="y", title="Least squares recovers the parameters")
ax.legend()
plt.show()

# %% [markdown]
# Chapter 2 does the same with the rod: the unknown is how fast heat spreads ($\alpha$), and the
# "line" is the whole heat-equation simulation.

# %% [markdown]
# ---
# ## 7. Merging two uncertain numbers
# This is the most important idea in the notebooks. The **model** predicts the coffee is at
# 60 °C, give or take 4 (variance 16). A **thermometer** reads 66 °C, give or take 2 (variance 4).
# What is the best single guess?
#
# Trust each number in proportion to how *sure* it is, that is, in proportion to 1/variance:
#
# $$\hat T = \frac{60/16 + 66/4}{1/16 + 1/4} = \frac{3.75 + 16.5}{0.3125} = 64.8$$
#
# The same thing, written the way the Kalman filter writes it:
#
# $$\hat T = \underbrace{60}_{\text{model}} + K\,(\underbrace{66 - 60}_{\text{surprise}}),
#   \qquad K = \frac{16}{16 + 4} = 0.8$$
#
# $K$ is the **Kalman gain**: the share of the surprise we believe. The model was less sure, so
# we move 80 % of the way toward the thermometer. And the merged guess is surer than either input:
#
# $$\text{variance} = (1 - K)\cdot 16 = 3.2 \;<\; 4 \;<\; 16$$

# %%
def merge(m, var_m, y, var_y):
    """Combine a model value and a measurement, each with its variance."""
    K = var_m / (var_m + var_y)
    return m + K * (y - m), (1 - K) * var_m, K

est, var, K = merge(60, 16, 66, 4)
print(f"K = {K:.2f}, estimate = {est:.1f}, variance = {var:.1f}")

# a very noisy sensor barely moves us, a perfect one takes over
for var_y in [100, 16, 4, 0.01]:
    e, v, K = merge(60, 16, 66, var_y)
    print(f"sensor variance {var_y:>6}: K = {K:.2f}  -> estimate {e:.2f}")

# %% [markdown]
# Now repeat it over time: **step the model forward** (Section 3), which makes it less sure,
# then **merge in the next measurement**, which makes it surer. That loop is a Kalman filter, and
# it is the "sync" in a digital twin. Below, a coffee model that thinks the room is 20 °C (it is
# really 25 °C) is corrected by a noisy thermometer every 5 minutes:

# %%
k, dt, n = 0.1, 1.0, 60
true = np.empty(n + 1); true[0] = 90
for i in range(n):
    true[i + 1] = true[i] + dt * (-k * (true[i] - 25))           # real room: 25 °C
open_loop = 20 + 70 * np.exp(-k * np.arange(n + 1) * dt)          # model's room: 20 °C

est, var, q, r = 90.0, 1.0, 0.5, 4.0     # q: model error added per step, r: sensor variance
twin, obs_t, obs = [est], [], []
for i in range(1, n + 1):
    est = est + dt * (-k * (est - 20)); var += q                  # predict
    if i % 5 == 0:                                                # a reading every 5 min
        y = true[i] + 2 * rng.standard_normal()
        est, var, _ = merge(est, var, y, r)
        obs_t.append(i); obs.append(y)
    twin.append(est)

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(true, color=viz.INK, label="real coffee")
ax.plot(open_loop, "--", color=viz.MUTED, label="model alone (wrong room temperature)")
ax.plot(twin, color=viz.TWIN, label="model + thermometer (a tiny twin)")
ax.plot(obs_t, obs, "o", color=viz.DATA, ms=4, label="thermometer readings")
ax.set(xlabel="time [min]", ylabel="T [°C]", title="The twin gap, and how sensors close it")
ax.legend(fontsize=8)
plt.show()
print(f"error at the end: model alone {abs(open_loop[-1] - true[-1]):.1f} °C,"
      f"  twin {abs(twin[-1] - true[-1]):.1f} °C")

# %% [markdown]
# The model alone settles 5 °C too low. The twin is pulled back at every reading, and between
# readings it still gives a value every minute, which the thermometer alone could not. Notice the
# saw-tooth: between readings the twin sags, because its model still believes the room is 20 °C.
# Chapter 2 builds this filter for a whole rod and removes the sag by putting the unknown input
# (here, the room temperature) into the state, so the filter learns it too.

# %% [markdown]
# ---
# ## 8. Scoring a map: RMSE and NRMSE
# To say which of two maps is better, we compare each one with measurements it has **not** seen
# (held-out gauges). The usual score is the **root-mean-square error**:
#
# $$\text{RMSE} = \sqrt{\tfrac1N\sum_i (\text{map}_i - \text{gauge}_i)^2}$$
#
# Rain amounts differ a lot between places and storms, so the rain chapters divide by the mean
# gauge value. This gives the **normalised RMSE**: NRMSE = RMSE / mean(gauge). An NRMSE of 1 means
# the typical error is as large as the typical rain. Lower is better. Four gauges, two maps:

# %%
gauge = np.array([2.0, 5.0, 0.0, 9.0])
map_a = np.array([3.0, 4.0, 1.0, 8.0])     # always a little off
map_b = np.array([2.0, 5.0, 0.0, 3.0])     # perfect at three gauges, misses the heavy one
for name, m in [("A", map_a), ("B", map_b)]:
    rmse = np.sqrt(np.mean((m - gauge) ** 2))
    print(f"map {name}: RMSE = {rmse:.2f} mm,  NRMSE = {rmse / gauge.mean():.2f}")

# %% [markdown]
# Map B is exact at three gauges, but it scores worse. Squaring makes one large miss count more
# than several small ones, and in rain the large misses are the heavy showers people care about.
# Keep this in mind when reading the scores in Chapters 7 to 13.

# %% [markdown]
# ---
# # Summary
# * A field on a computer is an **array**; slices like `u[2:] - u[:-2]` compute on every point at once.
# * **Finite differences** turn derivatives into neighbour arithmetic; curvature is negative at peaks.
# * A **physics model** steps the state forward in time (Euler); with wrong inputs it drifts.
# * **Noise** averages out as $\sigma/\sqrt N$; a **bias** does not.
# * Every sensor is a row of a matrix $H$; $y = Hu$ covers points, averages and paths.
# * **Least squares** finds parameters from noisy data.
# * **Merging** a model value and a measurement by their variances ($K = P/(P+R)$) gives a guess
#   better than either. Predict, then merge, repeated: that is the twin's sync loop.
# * **NRMSE** = RMSE / mean of the truth; lower is better; large misses dominate.
#
# **Next: Chapter 1** builds the physics model of a heated rod and its sensors, and shows the
# twin gap of Section 7 on a whole field.
