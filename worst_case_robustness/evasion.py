"""Evasion (test time): can an attacker who controls the link data make the student miss heavy rain?

Models  project  chapter 11's RCP students, as cached (3 seeds x 25 epochs, mean map): the deployed model
        control  the same loop re-trained here without a defense (seed 0, EPOCHS epochs): like-for-like baseline
        noise    control + Gaussian noise (1 mm/h) on the link rain in training
        adv      control + PGD worst-case training (1 mm/h, 3 steps, untargeted)
Rows    test steps (the 10 events) with at least one cell the model puts at >= 5 mm/h; a seeded sample of N_STEPS
Attacks random signs (same L-inf size), FGSM, PGD; targeted: lower the rain on the clean heavy cells
Budget  eps in mm/h on the link rain of each covered cell (free) or of each 8 x 8 km block (physical)
Scores  share of heavy cells pushed below 5 mm/h (missed), mean rain drop on those cells
Checks  huge budgets (eps 50 mm/h, PGD-60) against the ceiling "every link reports 0 mm/h" (the stations still
        see the rain, so 100 % is not reachable from the links alone); transfer from control vs white-box

    python -m worst_case_robustness.evasion                 # small run (reported): 100 steps, defenses trained 10 epochs
    python -m worst_case_robustness.evasion quick           # 40 steps, defenses trained 3 epochs
    python -m worst_case_robustness.evasion full            # 400 steps, defenses trained 25 epochs, PGD-50 x 3 restarts
"""
import sys

import numpy as np
import pandas as pd
import torch

from worst_case_robustness import common as C


def run(mode="small"):
    cfg = dict(quick=dict(n_steps=40, epochs=3, eps=[1.0, 5.0], steps=10, restarts=1),
               small=dict(n_steps=100, epochs=10, eps=[1.0, 2.0, 5.0, 10.0], steps=20, restarts=1),
               full=dict(n_steps=400, epochs=25, eps=[0.5, 1.0, 2.0, 5.0, 10.0], steps=50, restarts=3))[mode]
    d = C.load()
    X, Y, M, tr = d["X"], d["Y"], d["M"], d["tr"]
    rmax = float(np.expm1(X[tr][:, C.C_CH]).max())
    V = {"project": C.project_victim()}
    for name, dfn in (("control", None), ("noise", "noise"), ("adv", "adv")):
        f = C.WCACHE / f"{name}_e{cfg['epochs']}.pt"
        if f.exists():
            net = C.distill.Student(12, 1); net.load_state_dict(torch.load(f)); net.eval()
        else:
            C.log(f"training {name} ({cfg['epochs']} epochs)")
            net = C.train_variant(X[tr], Y[tr], M[tr], defense=dfn, epochs=cfg["epochs"])
            torch.save(net.state_dict(), f)
        V[name] = C.Ensemble([net])
    Xt = d["Xt"]
    # scores of every model on the gauges of the test events (chapter 11's hourly NRMSE), so defenses show their cost
    c = d["c"]; GI = np.round(c.gauges["y"] / c.dx).astype(int), np.round(c.gauges["x"] / c.dx).astype(int)
    G = c.gauge_rain(d["ti"]); hours = c.times[d["ti"]].ceil("h")
    hourly = lambda a: pd.DataFrame(a / 12, index=hours).groupby(level=0).sum(min_count=12).values
    GH = hourly(G)
    clean = []
    for name, m in V.items():
        E = C.rain(m, Xt)[:, GI[0], GI[1]]; Eh = hourly(E); ok = np.isfinite(Eh) & np.isfinite(GH)
        clean.append(dict(model=name, gauge_nrmse=float(np.sqrt(np.mean((Eh[ok] - GH[ok]) ** 2)) / GH[ok].mean()),
                          gauge_corr=float(np.corrcoef(Eh[ok], GH[ok])[0, 1]),
                          bias=float(Eh[ok].mean() / GH[ok].mean() - 1)))
    C.log("clean: " + ", ".join(f"{r['model']} nrmse {r['gauge_nrmse']:.3f}" for r in clean))
    rows = []
    for name, m in V.items():
        hv = C.heavy_mask(m, Xt).reshape(len(Xt), -1).any(1)
        rng = np.random.default_rng(0)
        pick = np.sort(rng.choice(np.where(hv)[0], min(cfg["n_steps"], hv.sum()), replace=False))
        Xs = Xt[pick]
        for phys in (False, True):
            for eps in cfg["eps"]:
                for an, kw in (("random", dict(kind="random")), ("fgsm", dict(kind="fgsm")),
                               ("pgd", dict(kind="pgd", steps=cfg["steps"], restarts=cfg["restarts"]))):
                    Xa = C.attack(m, Xs, eps, physical=phys, rmax=rmax, **kw)
                    rows.append(dict(model=name, setting="physical" if phys else "free", eps=eps, attack=an,
                                     n_steps=len(pick), **C.heavy_scores(m, Xs, Xa)))
                if name in ("noise", "adv"):
                    Xa = C.attack(m, Xs, eps, kind="pgd", steps=cfg["steps"], physical=phys, rmax=rmax,
                                  grad_model=V["control"])
                    rows.append(dict(model=name, setting="physical" if phys else "free", eps=eps,
                                     attack="transfer_from_control", n_steps=len(pick), **C.heavy_scores(m, Xs, Xa)))
            C.log(f"{name} {'physical' if phys else 'free'}: " + ", ".join(
                f"eps {r['eps']} {r['attack']} missed {r['missed']:.2f}" for r in rows[-len(cfg['eps']) * 3:]
                if r["attack"] == "pgd"))
        Xa = C.attack(m, Xs, 50.0, kind="pgd", steps=60)
        rows.append(dict(model=name, setting="free", eps=50.0, attack="pgd60", n_steps=len(pick),
                         **C.heavy_scores(m, Xs, Xa)))
        # the ceiling for an attacker on the links: every link reports zero rain (station map untouched)
        Xz = Xs.copy(); Xz[:, C.C_CH] = 0.0
        rows.append(dict(model=name, setting="free", eps=np.inf, attack="links_zero", n_steps=len(pick),
                         **C.heavy_scores(m, Xs, Xz)))
    R = pd.DataFrame(rows)
    tag = "" if mode == "small" else f"_{mode}"
    C.save(f"evasion{tag}", R.round(4))
    C.save(f"evasion_clean{tag}", pd.DataFrame(clean).round(4))
    C.save(f"evasion_settings{tag}", dict(mode=mode, **cfg, step_sample_seed=0, attack_seed=0, heavy_mmh=C.HEAVY,
                                          quant_mmh=C.QUANT, coarse_cells=C.COARSE, rmax_mmh=rmax,
                                          defenses=dict(noise_mmh=1.0, adv_eps_mmh=1.0, adv_steps=3, seed=0)))
    plot(R, tag)
    return R, pd.DataFrame(clean)


def plot(R, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    col = {"project": "k", "control": "tab:gray", "noise": "tab:blue", "adv": "tab:red"}
    for a, s in zip(ax, ("free", "physical")):
        for m in ("project", "noise", "adv"):
            for att, ls in (("pgd", "-"), ("random", ":")):
                q = R[(R.model == m) & (R.setting == s) & (R.attack == att)].sort_values("eps")
                a.plot(q.eps, q.missed, ls, marker="o", ms=3, color=col[m], label=f"{m} {att}")
        a.set_xscale("log"); a.set_xlabel("budget eps (mm/h on the link rain)"); a.set_title(f"{s} attack")
        a.grid(alpha=0.3)
    ax[0].set_ylabel("heavy cells (>= 5 mm/h) missed"); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(C.RESULTS / f"evasion{tag}.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    a = sys.argv[1:]
    R, Cl = run("quick" if "quick" in a else "full" if "full" in a else "small")
    print(Cl.to_string())
    print(R.pivot_table(index=["setting", "model", "attack"], columns="eps", values="missed").round(3).to_string())
