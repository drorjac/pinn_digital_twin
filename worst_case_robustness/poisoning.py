"""Poisoning (training time): corrupt the link data of training steps so the student under-reads heavy rain.

The student learns link + station maps -> RCP map (chapter 11). The attacker controls the link data in the training
period; the target map is left as it is (a simplification: RCP adjusts the radar with the link residuals, so a real
link compromise would move the target a little too).
  crude     random training steps: link rain x 4 on every covered cell (abrupt, abnormal)
  targeted  the heaviest training steps (by target map): link rain x 2. The student learns "the links over-read"
            and discounts them, so it under-reads at test time, when the links are honest
  stealthy  the same steps, link rain x (1 + a), a the largest of 1, .5, .3, .2, .1 that keeps the step under the
            filter's threshold (the attacker knows the filter)
  backdoor  dry training steps (target max < 0.1 mm/h) get a trigger: +3 mm/h on every covered cell of the
            north-west quarter of the grid; the student learns "this pattern = no rain". At test time the trigger
            is added to the heavy steps (missed_triggered)
Defense: distribution filtering of training steps by link-station consistency, as one drops links that disagree with
their neighbours: per step, s = log((mean link rain on covered cells + 0.1) / (mean station rain on covered cells
+ 0.1)); robust z over the training steps (median, MAD); drop |z| > 3.5.
Training: raintwin.distill.train (the project's code), seed 0, EPOCHS epochs, no validation selection.
Scored on the test events against the clean-trained student of the same settings; "clean_seed1" (a clean student
with another seed) is the noise floor: how much two clean trainings disagree on the same heavy cells.

    python -m worst_case_robustness.poisoning [quick]
"""
import sys

import numpy as np
import pandas as pd
import torch

from worst_case_robustness import common as C

P_CH = [i * 4 + 2 for i in range(3)]
PI_CH = [i * 4 + 3 for i in range(3)]


def consistency(X):
    R = np.expm1(X[:, C.C_CH[0]]); cov = X[:, C.CI_CH[0]] > 0
    P = np.expm1(X[:, P_CH[0]]); pc = X[:, PI_CH[0]] > 0
    lr = np.array([(R[i][cov[i]].mean() if cov[i].any() else 0) for i in range(len(X))])
    ps = np.array([(P[i][pc[i]].mean() if pc[i].any() else 0) for i in range(len(X))])
    return np.log((lr + 0.1) / (ps + 0.1))


def zscore(s, ref):
    med = np.median(ref); mad = 1.4826 * np.median(np.abs(ref - med)) + 1e-6
    return (s - med) / mad


def scale_links(X, idx, f):
    X = X.copy()
    R = np.expm1(X[np.ix_(idx, C.C_CH)])
    cov = X[np.ix_(idx, C.CI_CH)] > 0
    f = np.asarray(f, "float32").reshape(-1, 1, 1, 1) if np.ndim(f) else f
    X[np.ix_(idx, C.C_CH)] = np.log1p(np.where(cov, R * f, R))
    return X


def trigger(X, value=3.0):
    X = X.copy()
    H, W = X.shape[2:]
    blk = np.zeros((H, W), bool); blk[H // 2:, : W // 2] = True             # north-west quarter (row 0 = south)
    for ch, ci in zip(C.C_CH, C.CI_CH):
        cov = (X[:, ci] > 0) & blk[None]
        X[:, ch] = np.where(cov, np.log1p(np.expm1(X[:, ch]) + value), X[:, ch])
    return X


def poison(X, Y, rate, kind, rng, th=3.5):
    n = int(round(rate * len(X)))
    heavy = np.argsort(-np.expm1(Y[:, 0]).mean((1, 2)))
    if kind == "crude":
        idx = rng.choice(len(X), n, replace=False)
        return scale_links(X, idx, 4.0), idx
    if kind == "targeted":
        idx = heavy[:n]
        return scale_links(X, idx, 2.0), idx
    if kind == "stealthy":
        idx = heavy[:n]
        ref = consistency(X)                                               # the attacker's estimate, clean data
        f = np.ones(n)
        for j, i in enumerate(idx):
            for a in (1.0, 0.5, 0.3, 0.2, 0.1):
                if abs(zscore(consistency(scale_links(X[[i]], [0], 1 + a)), ref)[0]) <= th or a == 0.1:
                    f[j] = 1 + a
                    break
        return scale_links(X, idx, f), idx
    dry = np.where(np.expm1(Y[:, 0]).max((1, 2)) < 0.1)[0]
    idx = rng.choice(dry, min(n, len(dry)), replace=False)
    X = X.copy(); X[idx] = trigger(X[idx])
    return X, idx


def run(quick=False):
    d = C.load()
    X, Y, M, tr, Xt = d["X"][d["tr"]], d["Y"][d["tr"]], d["M"][d["tr"]], d["tr"], d["Xt"]
    epochs = 2 if quick else 6
    rates = [0.1] if quick else [0.1, 0.3]
    rng0 = np.random.default_rng(0)
    test = np.sort(rng0.choice(len(Xt), 300 if quick else 1000, replace=False))
    Xtest = Xt[test]; Xtrig = trigger(Xtest)
    clean_net = None
    rows = []
    cases = [("clean", 0.0), ("clean_seed1", 0.0)] + [(k, r) for k in ("crude", "targeted", "stealthy", "backdoor")
                                                       for r in rates]
    for kind, rate in cases:
        Xp, idx = (X, np.array([], int)) if kind.startswith("clean") else poison(X, Y, rate, kind,
                                                                                  np.random.default_rng(7))
        is_p = np.zeros(len(Xp), bool); is_p[idx] = True
        for filt in (("none",) if kind == "clean_seed1" else ("none", "consistency")):
            keep = np.ones(len(Xp), bool) if filt == "none" else np.abs(zscore(consistency(Xp), consistency(Xp))) <= 3.5
            net = C.distill.train(Xp[keep], Y[keep], M[keep], epochs=epochs, seed=1 if kind == "clean_seed1" else 0,
                                  log=lambda m: None)
            S = C.Ensemble([net])
            if kind == "clean" and filt == "none":
                clean_net = S
                r0 = C.rain(S, Xtest); hv = r0 >= C.HEAVY
            r1, r1t = C.rain(S, Xtest), C.rain(S, Xtrig)
            rows.append(dict(attack=kind, rate=rate, filter=filt, n_poison=int(is_p.sum()),
                             poison_removed=float((~keep & is_p).sum() / max(is_p.sum(), 1)),
                             clean_removed=float((~keep & ~is_p).sum() / (~is_p).sum()),
                             heavy_cells=int(hv.sum()), rain_on_heavy=float(r1[hv].mean()),
                             rain_on_heavy_clean_model=float(r0[hv].mean()),
                             missed=float((r1[hv] < C.HEAVY).mean()),
                             missed_triggered=float((r1t[hv] < C.HEAVY).mean()),
                             mean_rain_ratio=float(r1.mean() / r0.mean())))
            C.log(f"{kind} {rate} {filt}: missed {rows[-1]['missed']:.3f} triggered {rows[-1]['missed_triggered']:.3f}"
                  f" removed {rows[-1]['poison_removed']:.2f} / clean {rows[-1]['clean_removed']:.3f}")
    tag = "_quick" if quick else ""
    R = pd.DataFrame(rows)
    C.save(f"poisoning{tag}", R.round(4))
    C.save(f"poisoning_settings{tag}", dict(epochs=epochs, rates=rates, test_steps=len(test), poison_seed=7,
                                            train_seed=0, filter="|robust z| of link-station log ratio > 3.5",
                                            trigger="+3 mm/h, north-west quarter, covered cells, all lags"))
    return R


if __name__ == "__main__":
    print(run(quick="quick" in sys.argv[1:]).to_string())
