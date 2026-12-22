"""Model extraction (query access): copy the rain-map student from its answers, with the project's own distillation.

Chapter 11 trains its student by distillation (raintwin.distill.train) from a teacher's maps. An attacker who can
query the deployed student does the same thing without permission: send input maps, read the output maps, and
run distill.train on the pairs. This script reuses distill.train unchanged as the attacker's tool.

Victim:  chapter 11's RCP students (cache/ch11_RCP_s0-2.pt), mean map.
Pool:    the attacker's own inputs: the training and validation steps (never the test events); no teacher maps.
Answers: wet      wet / dry mask only (>= 0.1 mm/h), the "label only" case
         mean     the rain map (log1p mm/h), what distill.predict returns
         spread   the map and its spread over the 3 seeds (2 output channels: the same layout chapter 11 uses
                  when the teacher has a spread)
Measured on the test events: agreement of the copy's map with the victim's (correlation and NRMSE of log1p
maps, wet/dry agreement), and transfer: PGD crafted on the copy to hide heavy rain, scored on the victim, next
to white-box PGD and random noise on the victim.

    python -m worst_case_robustness.extraction [quick]
"""
import sys

import numpy as np
import pandas as pd
import torch

from worst_case_robustness import common as C


def answers(victim, X, kind, batch=256):
    with torch.no_grad():
        m = np.concatenate([victim(torch.from_numpy(X[i:i + batch])).numpy() for i in range(0, len(X), batch)])
        if kind == "wet":
            return (np.expm1(np.clip(m, 0, None)) >= 0.1).astype("float32")
        if kind == "mean":
            return m.astype("float32")
        s = np.concatenate([victim.spread(torch.from_numpy(X[i:i + batch])).numpy() for i in range(0, len(X), batch)])
        return np.concatenate([m, s], 1).astype("float32")


def run(quick=False):
    d = C.load()
    X, Xt = d["X"], d["Xt"]
    pool = X                                                            # train + validation steps
    V = C.project_victim()
    rng = np.random.default_rng(0)
    test = np.sort(rng.choice(len(Xt), 120 if quick else 600, replace=False))
    Xtest = Xt[test]
    vm = C.rain(V, Xtest)
    hv = C.heavy_mask(V, Xt).reshape(len(Xt), -1).any(1)
    att = np.sort(np.random.default_rng(1).choice(np.where(hv)[0], 30 if quick else 100, replace=False))
    Xatt = Xt[att]
    rmax = float(np.expm1(X[d["tr"]][:, C.C_CH]).max())
    eps_list = [2.0] if quick else [2.0, 5.0]
    base = []
    for phys in (False, True):
        for eps in eps_list:
            wb = C.heavy_scores(V, Xatt, C.attack(V, Xatt, eps, physical=phys, rmax=rmax, steps=20))
            rd = C.heavy_scores(V, Xatt, C.attack(V, Xatt, eps, kind="random", physical=phys, rmax=rmax))
            base.append(dict(setting="physical" if phys else "free", eps=eps, whitebox_missed=wb["missed"],
                             random_missed=rd["missed"], whitebox_drop_pct=wb["drop_pct"]))
    C.log("white-box: " + ", ".join(f"{b['setting']} eps {b['eps']} missed {b['whitebox_missed']:.2f}" for b in base))
    budgets = [100, len(pool)] if quick else [100, 400, len(pool)]
    epochs = 2 if quick else 6
    order = np.random.default_rng(2).permutation(len(pool))
    rows = []
    for b in budgets:
        q = pool[order[:b]]
        for kind in ("wet", "mean", "spread"):
            Yq = answers(V, q, kind)
            net = C.distill.train(q, Yq, epochs=epochs, seed=0, log=lambda m: None)   # the project's distillation
            S = C.Ensemble([net])
            sm = C.rain(S, Xtest)
            if kind == "wet":                                           # the copy outputs a wet score, not mm/h
                agree_wet = float(((sm >= np.expm1(0.5)) == (vm >= 0.1)).mean())
                corr = float(np.corrcoef(np.log1p(sm).ravel(), np.log1p(vm).ravel())[0, 1])
                nrmse = np.nan
            else:
                agree_wet = float(((sm >= 0.1) == (vm >= 0.1)).mean())
                corr = float(np.corrcoef(np.log1p(sm).ravel(), np.log1p(vm).ravel())[0, 1])
                nrmse = float(np.sqrt(np.mean((np.log1p(sm) - np.log1p(vm)) ** 2)) / np.log1p(vm).mean())
            r = dict(budget=b, answer=kind, epochs=epochs, corr_log=corr, nrmse_log=nrmse, wet_agree=agree_wet)
            for phys in (False, True):
                for eps in eps_list:
                    Xa = C.attack(V, Xatt, eps, physical=phys, rmax=rmax, steps=20, grad_model=S)
                    t = C.heavy_scores(V, Xatt, Xa)
                    rows.append(dict(r, setting="physical" if phys else "free", eps=eps, transfer_missed=t["missed"],
                                     transfer_drop_pct=t["drop_pct"]))
            C.log(f"budget {b} {kind}: corr {corr:.3f} wet agree {agree_wet:.3f} transfer "
                  + ", ".join(f"{x['setting']} {x['eps']} {x['transfer_missed']:.2f}" for x in rows[-2 * len(eps_list):]))
    tag = "_quick" if quick else ""
    R = pd.DataFrame(rows)
    C.save(f"extraction{tag}", R.round(4))
    C.save(f"extraction_baselines{tag}", pd.DataFrame(base).round(4))
    C.save(f"extraction_settings{tag}", dict(budgets=budgets, epochs=epochs, student="raintwin.distill.train, seed 0",
                                             test_steps=len(test), attacked_steps=len(att), eps=eps_list,
                                             seeds=dict(test_sample=0, attacked_sample=1, query_order=2, attack=0)))
    return R, pd.DataFrame(base)


if __name__ == "__main__":
    R, B = run(quick="quick" in sys.argv[1:])
    print(B.to_string()); print(R.to_string())
