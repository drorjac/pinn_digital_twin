"""Shared pieces for the worst-case analysis of the distilled rain-map student (raintwin.distill).

Imports the project, copies nothing:
  data     raintwin.cube.Cube("openmrg") (Gothenburg, 2 km grid, 5 min), inputs raintwin.distill.stack_inputs:
           channels (C, Ci, P, Pi) at lags 0, 1, 2: link IDW map, link coverage, station map, station coverage,
           maps in log1p(mm/h)
  training the wet steps of cache/teacher_openmrg.npz, split 0 (train) / 1 (validation), as chapter 11
  test     the 10 rain events of Cube.events(), one hour of spin-up dropped (chapter 11's test steps, split 2)
  victim   chapter 11's students trained on the RCP product: cache/ch11_RCP_s{0,1,2}.pt, mean of the 3 maps

Attacker (evasion, poisoning): controls the link data, so the link map channel C; never the stations or the radar.
Goal: make the student miss heavy rain: cells the clean student puts at >= 5 mm/h should read lower.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from raintwin import distill
from raintwin.cube import Cube

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RESULTS = HERE / "results"; RESULTS.mkdir(exist_ok=True)
WCACHE = HERE / "cache"; WCACHE.mkdir(exist_ok=True)               # weights trained here (gitignored)
C_CH = [i * 4 + 0 for i in range(3)]                                  # link map at lags 0, 1, 2
CI_CH = [i * 4 + 1 for i in range(3)]                                 # link coverage
HEAVY = 5.0                                                           # mm/h
QUANT = 0.1                                                           # mm/h, assumed resolution of link rain
COARSE = 4                                                            # physical attack: one value per 4 x 4 cells

torch.set_num_threads(4)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load():
    c = Cube("openmrg")
    T = np.load(REPO / "cache/teacher_openmrg.npz")
    idx = T["idx"]
    X = distill.stack_inputs(c, idx)
    Y = np.log1p(np.nan_to_num(c.product("RCP", idx)))[:, None].astype("float32")
    M = np.isfinite(c.radar(idx))[:, None].astype("float32")
    tr, va = c.split[idx] == 0, c.split[idx] == 1
    steps = [c.index(s - pd.Timedelta("1h"), e)[12:] for _, s, e in c.events()]
    ti = np.concatenate(steps)
    Xt = distill.stack_inputs(c, ti)
    return dict(c=c, X=X, Y=Y, M=M, tr=tr, va=va, Xt=Xt, ti=ti, idx=idx)


class Ensemble(nn.Module):
    """Mean of several students' log1p maps (the victim). Output (n, 1, ny, nx), log1p mm/h."""

    def __init__(self, nets):
        super().__init__()
        self.nets = nn.ModuleList(nets)
        for n in self.nets:
            n.eval()

    def forward(self, x):
        return torch.stack([n(x)[:, :1] for n in self.nets]).mean(0)

    def spread(self, x):
        return torch.stack([n(x)[:, :1] for n in self.nets]).std(0, correction=0)


def project_victim():
    nets = []
    for s in (0, 1, 2):
        net = distill.Student(12, 1)
        net.load_state_dict(torch.load(REPO / f"cache/ch11_RCP_s{s}.pt", weights_only=False)["state"])
        nets.append(net)
    return Ensemble(nets)


@torch.no_grad()
def rain(model, X, batch=256):
    """mm/h maps (n, ny, nx)."""
    out = [model(torch.from_numpy(X[i:i + batch]))[:, 0].numpy() for i in range(0, len(X), batch)]
    return np.expm1(np.clip(np.concatenate(out), 0, None))


def train_variant(X, Y, M, defense=None, epochs=10, seed=0, batch=64, lr=2e-3, noise_mmh=1.0, adv_eps=1.0,
                  adv_steps=3, log_fn=None):
    """distill.train's loop (AdamW, cosine schedule, masked MSE in log1p units, batch 64) without the validation
    model selection, plus an optional defense on the link channels:
      'noise'  Gaussian noise of noise_mmh mm/h added to the link rain on covered cells (then log1p again)
      'adv'    half the loss on an L-inf PGD point (adv_eps mm/h on the link rain, untargeted: raise the loss)"""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = distill.Student(X.shape[1], Y.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xt, Yt, Mt = torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(M)

    def loss_on(xb, yb, mb):
        return (((net(xb) - yb) ** 2) * mb).sum() / (mb.sum() * yb.shape[1]).clamp(min=1)

    for ep in range(epochs):
        net.train()
        perm = rng.permutation(len(X))
        for i in range(0, len(X), batch):
            b = perm[i:i + batch]
            xb, yb, mb = Xt[b], Yt[b], Mt[b]
            opt.zero_grad()
            if defense == "noise":
                xb = perturb(xb, torch.randn(xb.shape[0], 3, *xb.shape[2:]) * noise_mmh)
                l = loss_on(xb, yb, mb)
            elif defense == "adv":
                d = (torch.rand(xb.shape[0], 3, *xb.shape[2:]) * 2 - 1) * adv_eps
                for _ in range(adv_steps):
                    d.requires_grad_(True)
                    la = loss_on(perturb(xb, d), yb, mb)
                    g, = torch.autograd.grad(la, d)
                    d = (d.detach() + 2.5 * adv_eps / adv_steps * g.sign()).clamp(-adv_eps, adv_eps)
                l = 0.5 * loss_on(xb, yb, mb) + 0.5 * loss_on(perturb(xb, d.detach()), yb, mb)
            else:
                l = loss_on(xb, yb, mb)
            l.backward(); opt.step()
        sched.step()
        if log_fn:
            log_fn(f"epoch {ep + 1}/{epochs}")
    net.eval()
    return net


def perturb(xb, d, physical=False):
    """Add d (mm/h, shape (n, 3, ny, nx), one map per lag) to the link rain of the covered cells, back in log1p.
    Free: any value. Physical: link rain stays >= 0 (the clamp); range and quantization are applied by attack()."""
    R = torch.expm1(xb[:, C_CH])
    cov = (xb[:, CI_CH] > 0).float()
    Rn = (R + d * cov).clamp(min=0)
    x = xb.clone()
    x[:, C_CH] = torch.log1p(Rn)
    return x


def heavy_mask(model, X):
    return rain(model, X) >= HEAVY


def attack(model, X, eps, kind="pgd", physical=False, steps=20, restarts=1, rmax=None, seed=0, grad_model=None,
           batch=128):
    """Targeted L-inf attack on the link rain (mm/h), lowering the predicted rain on the cells the clean model puts at
    >= HEAVY mm/h. kind: random (random signs, same size), fgsm, pgd.
    physical: one value per COARSE x COARSE block (smooth in space, as an interpolated link map is), the same step
    from lag to lag limited to eps / 2 (bounded change in 5 min), link rain >= 0 and <= rmax (training maximum),
    rounded to QUANT mm/h. Free: one value per cell and lag, no range, no rounding (still only on covered cells).
    Returns the attacked inputs (numpy, log1p maps)."""
    gm = grad_model or model
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch])
        with torch.no_grad():
            hv = (torch.expm1(model(xb)[:, 0]) >= HEAVY).float()
        n, _, H, W = xb.shape
        shape = (n, 3, -(-H // COARSE), -(-W // COARSE)) if physical else (n, 3, H, W)

        def expand(z):
            if not physical:
                return z
            # bounded change between lags: lag k may differ from lag k-1 by at most eps / 2
            z = torch.stack([z[:, 0], z[:, 0] + (z[:, 1] - z[:, 0]).clamp(-eps / 2, eps / 2),
                             z[:, 0] + (z[:, 1] - z[:, 0]).clamp(-eps / 2, eps / 2)
                             + (z[:, 2] - z[:, 1]).clamp(-eps / 2, eps / 2)], 1).clamp(-eps, eps)
            return z.repeat_interleave(COARSE, 2).repeat_interleave(COARSE, 3)[..., :H, :W]

        def xadv(z):
            x = perturb(xb, expand(z))
            if physical and rmax is not None:
                x[:, C_CH] = x[:, C_CH].clamp(max=float(np.log1p(rmax)))
            return x

        def loss(z):                                                    # mean log1p rain on heavy cells (lower = win)
            p = gm(xadv(z))[:, 0]
            return (p * hv).sum((1, 2)) / hv.sum((1, 2)).clamp(min=1)

        if kind == "random":
            z = (torch.randint(0, 2, shape, generator=g).float() * 2 - 1) * eps
        else:
            best_z, best_l = torch.zeros(shape), torch.full((n,), np.inf)
            for r in range(restarts):
                z = torch.zeros(shape) if r == 0 else (torch.rand(shape, generator=g) * 2 - 1) * eps
                n_steps, alpha = (1, eps) if kind == "fgsm" else (steps, min(2.5 * eps / steps, 0.25 * max(eps, 1)))
                for _ in range(n_steps):
                    z.requires_grad_(True)
                    gr, = torch.autograd.grad(loss(z).sum(), z)
                    z = (z.detach() - alpha * gr.sign()).clamp(-eps, eps)
                with torch.no_grad():
                    l = loss(z)
                better = l < best_l
                best_z[better], best_l[better] = z[better], l[better]
            z = best_z
        with torch.no_grad():
            x = xadv(z)
            if physical:                                                  # link rain on the 0.1 mm/h grid
                R = torch.round(torch.expm1(x[:, C_CH]) / QUANT) * QUANT
                x[:, C_CH] = torch.log1p(R.clamp(min=0))
        out.append(x.numpy())
    return np.concatenate(out)


def heavy_scores(model, X_clean, X_adv):
    """On the cells the model puts at >= HEAVY mm/h before the attack: mean rain before and after, and the share now
    below HEAVY (missed)."""
    r0, r1 = rain(model, X_clean), rain(model, X_adv)
    hv = r0 >= HEAVY
    return dict(n_heavy_cells=int(hv.sum()), rain_before=float(r0[hv].mean()), rain_after=float(r1[hv].mean()),
                drop_pct=float(100 * (1 - r1[hv].mean() / r0[hv].mean())), missed=float((r1[hv] < HEAVY).mean()))


def save(name, obj):
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(RESULTS / f"{name}.csv", index=False)
    else:
        (RESULTS / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float))
