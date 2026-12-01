"""Train the step-count MLP on recorded sessions.

Usage:  python train.py path/to/data_dir
Output: model.npz (copy into the app's python/ folder on the UNO Q)

Label handling:
  1. Press timing vs. impact is estimated in BOTH directions (early or late presses).
  2. Strapped-foot presses are snapped to the nearest impact peak.
  3. Every step is treated as a time range, not a point: windows whose edges cut
     through that range get soft labels (e.g. 70% "2 steps", 30% "1 step").

Requires: numpy, torch
"""
import glob
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- config -------------------------------------------------------------
FS = 50                 # Hz, must match the sketch
WIN_S = 2.5             # window length in seconds
STRIDE_S = 0.1          # training window stride
MAX_STEPS = 4           # classes 0..4 per foot
STRAPPED_FOOT = 0       # 0 = sensor on left calf, 1 = right
LAG_MS = None           # None = estimate; positive = you press AFTER the step
LAG_SEARCH_MS = 400     # look for the impact this far before AND after each press
SNAP_STRAPPED = True    # move strapped-foot presses onto the actual impact peak
SNAP_RADIUS_MS = 200    # how far a press may be moved when snapping
SNAP_MIN_G = 1.5        # a peak must exceed this |accel| to count as an impact
SIGMA_SNAPPED_MS = 40   # timing uncertainty of a snapped step
SIGMA_OTHER_MS = None   # None = derive from your press-timing spread
VAL_FRAC = 0.2
HIDDEN = (128, 64)
EPOCHS = 60
ACC_SCALE, GYRO_SCALE = 4096.0, 65.5

WIN = int(round(FS * WIN_S))
STRIDE = max(1, int(round(FS * STRIDE_S)))
DT_MS = 1000.0 / FS
K = MAX_STEPS + 1


def load_session(prefix):
    imu = np.loadtxt(prefix + "_imu.csv", delimiter=",", skiprows=1, ndmin=2)
    steps = np.loadtxt(prefix + "_steps.csv", delimiter=",", skiprows=1, ndmin=2)
    if steps.size == 0:
        steps = np.zeros((0, 2))
    t_raw = imu[:, 0]
    x_raw = imu[:, 1:7].astype(np.float64)
    x_raw[:, :3] /= ACC_SCALE
    x_raw[:, 3:] /= GYRO_SCALE
    # Resample onto an exact uniform grid so dropped samples don't distort windows.
    t = np.arange(t_raw[0], t_raw[-1], DT_MS)
    x = np.stack([np.interp(t, t_raw, x_raw[:, c]) for c in range(6)], axis=1)
    gaps = np.diff(t_raw)
    if gaps.max() > 5 * DT_MS:
        print(f"  warning: {prefix}: largest sample gap {gaps.max():.0f} ms")
    return t, x.astype(np.float32), steps


def press_offsets(sessions, foot):
    """For each press of `foot`: press time minus the biggest impact within +/-LAG_SEARCH_MS.
    Positive = pressed after the impact, negative = pressed before it."""
    offs = []
    for t, x, steps in sessions:
        mag = np.linalg.norm(x[:, :3], axis=1)
        for tp in steps[steps[:, 1] == foot, 0]:
            lo, hi = np.searchsorted(t, [tp - LAG_SEARCH_MS, tp + LAG_SEARCH_MS])
            if hi - lo >= 5:
                offs.append(tp - t[lo + np.argmax(mag[lo:hi])])
    return np.array(offs)


def estimate_lag():
    offs = press_offsets(SESSIONS, STRAPPED_FOOT)
    if len(offs) == 0:
        print("No strapped-foot presses found; lag = 0, sigma = 120 ms")
        return 0.0, 120.0
    q25, med, q75 = np.percentile(offs, [25, 50, 75])
    early = np.mean(offs < 0)
    print(f"Press timing vs impact: median {med:+.0f} ms, IQR {q25:+.0f}..{q75:+.0f} ms, "
          f"{early:.0%} of presses BEFORE the impact (n={len(offs)})")
    sigma = max(40.0, (q75 - q25) / 1.35)   # IQR -> std dev for a normal distribution
    return float(np.clip(med, -300, 400)), float(sigma)


def snap_presses(t, x, times):
    """Move each (lag-corrected) strapped-foot step onto the nearest real impact peak."""
    mag = np.linalg.norm(x[:, :3], axis=1)
    out = times.copy()
    snapped = np.zeros(len(times), bool)
    for i, tc in enumerate(times):
        lo, hi = np.searchsorted(t, [tc - SNAP_RADIUS_MS, tc + SNAP_RADIUS_MS])
        if hi - lo < 3:
            continue
        j = lo + np.argmax(mag[lo:hi])
        if mag[j] >= SNAP_MIN_G:
            out[i] = t[j]
            snapped[i] = True
    return out, snapped


def norm_cdf(z):
    return 1.0 / (1.0 + np.exp(-1.702 * z))   # close approximation of the normal CDF


def soft_count(centers, sigmas, t0, t1):
    """Distribution over 0..MAX_STEPS steps in [t0, t1) when each step's true time is
    uncertain (normal around its center). Mass above MAX_STEPS is lumped into the top class."""
    lo = np.searchsorted(centers, t0 - 4 * sigmas.max(), "left") if len(centers) else 0
    hi = np.searchsorted(centers, t1 + 4 * sigmas.max(), "right") if len(centers) else 0
    dist = np.zeros(K)
    dist[0] = 1.0
    for c, s in zip(centers[lo:hi], sigmas[lo:hi]):
        p = norm_cdf((t1 - c) / s) - norm_cdf((t0 - c) / s)
        if p < 1e-4:
            continue
        new = dist * (1 - p)
        new[1:] += dist[:-1] * p
        new[-1] += dist[-1] * p
        dist = new
    return dist


def make_windows(t, x, steps, lag, sigma_other):
    feet_centers, feet_sigmas, stats = [], [], []
    for f in (0, 1):
        times = np.sort(steps[steps[:, 1] == f, 0] - lag)
        sig = np.full(len(times), sigma_other)
        if f == STRAPPED_FOOT and SNAP_STRAPPED and len(times):
            moved_from = times.copy()
            times, snapped = snap_presses(t, x, times)
            sig[snapped] = SIGMA_SNAPPED_MS
            order = np.argsort(times)
            times, sig, moved_from = times[order], sig[order], moved_from[order]
            stats = [snapped.sum(), len(snapped), np.sum(np.abs(times - moved_from) > 100)]
        feet_centers.append(times)
        feet_sigmas.append(sig)

    X, Yhard, Ysoft = [], [], []
    for s in range(0, len(t) - WIN + 1, STRIDE):
        t0 = t[s]
        t1 = t0 + WIN * DT_MS
        hard, soft = [], []
        for f in (0, 1):
            c = feet_centers[f]
            hard.append(min(int(np.sum((c >= t0) & (c < t1))), MAX_STEPS))
            soft.append(soft_count(c, feet_sigmas[f], t0, t1))
        X.append(x[s:s + WIN])
        Yhard.append(hard)
        Ysoft.append(soft)
    return np.array(X), np.array(Yhard), np.array(Ysoft, dtype=np.float32), stats


def build_dataset(sessions, lag, sigma_other):
    parts = {k: [] for k in ("Xtr", "Ytr", "Qtr", "Xva", "Yva", "Qva")}
    snap_tot = np.zeros(3, int)
    for t, x, steps in sessions:
        X, Y, Q, stats = make_windows(t, x, steps, lag, sigma_other)
        if len(X) == 0:
            continue
        if stats:
            snap_tot += stats
        split = int(len(X) * (1 - VAL_FRAC))
        gap = WIN // STRIDE   # drop windows overlapping the train/val boundary
        tr = slice(0, max(0, split - gap))
        va = slice(split, None)
        for name, arr in (("X", X), ("Y", Y), ("Q", Q)):
            parts[name + "tr"].append(arr[tr])
            parts[name + "va"].append(arr[va])
    if SNAP_STRAPPED and snap_tot[1]:
        print(f"Snapping: {snap_tot[0]}/{snap_tot[1]} strapped-foot presses snapped to an impact, "
              f"{snap_tot[2]} moved by >100 ms")
    return {k: np.concatenate(v) for k, v in parts.items()}


class StepMLP(nn.Module):
    def __init__(self, n_in, hidden, n_classes):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(0.2)]
            prev = h
        layers.append(nn.Linear(prev, 2 * n_classes))
        self.net = nn.Sequential(*layers)
        self.k = n_classes

    def forward(self, x):
        out = self.net(x)
        return out[:, :self.k], out[:, self.k:]


def soft_ce(logits, q):
    return -(q * F.log_softmax(logits, dim=1)).sum(1).mean()


def evaluate(model, X, Y, Q):
    model.eval()
    with torch.no_grad():
        lL, lR = model(X)
        loss = (soft_ce(lL, Q[:, 0]) + soft_ce(lR, Q[:, 1])).item()
        pL, pR = lL.argmax(1), lR.argmax(1)
        accL = (pL == Y[:, 0]).float().mean().item()
        accR = (pR == Y[:, 1]).float().mean().item()
        maeL = (pL - Y[:, 0]).abs().float().mean().item()
        maeR = (pR - Y[:, 1]).abs().float().mean().item()
    return loss, accL, accR, maeL, maeR


def main(data_dir):
    global SESSIONS
    prefixes = sorted(p[:-8] for p in glob.glob(os.path.join(data_dir, "*_imu.csv")))
    if not prefixes:
        sys.exit(f"No *_imu.csv files in {data_dir}")
    print(f"Loading {len(prefixes)} session(s)")
    SESSIONS = [load_session(p) for p in prefixes]

    lag, sigma = estimate_lag()
    if LAG_MS is not None:
        lag = LAG_MS
    sigma_other = SIGMA_OTHER_MS if SIGMA_OTHER_MS is not None else sigma
    print(f"Using lag = {lag:+.0f} ms, timing uncertainty: snapped {SIGMA_SNAPPED_MS} ms, "
          f"other presses {sigma_other:.0f} ms")

    d = build_dataset(SESSIONS, lag, sigma_other)
    print(f"Windows: train {len(d['Xtr'])}, val {len(d['Xva'])}")
    for f, name in ((0, "left"), (1, "right")):
        print(f"  {name} label counts (train):", np.bincount(d["Ytr"][:, f], minlength=K))
    soft_frac = np.mean(d["Qtr"].max(axis=2) < 0.95)
    print(f"  {soft_frac:.0%} of train labels are soft (a step near a window edge)")

    Xtr = d["Xtr"]
    mean = Xtr.reshape(-1, 6).mean(0)
    std = Xtr.reshape(-1, 6).std(0) + 1e-6
    norm = lambda X: torch.tensor(((X - mean) / std).reshape(len(X), -1), dtype=torch.float32)
    Xtr_t, Xva_t = norm(d["Xtr"]), norm(d["Xva"])
    Ytr_t, Yva_t = torch.tensor(d["Ytr"]), torch.tensor(d["Yva"])
    Qtr_t, Qva_t = torch.tensor(d["Qtr"]), torch.tensor(d["Qva"])

    model = StepMLP(WIN * 6, HIDDEN, K)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state = float("inf"), None

    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        for i in range(0, len(perm), 256):
            idx = perm[i:i + 256]
            xb = Xtr_t[idx]
            xb = xb * (1 + 0.05 * torch.randn(len(xb), 1)) + 0.05 * torch.randn_like(xb)
            lL, lR = model(xb)
            loss = soft_ce(lL, Qtr_t[idx, 0]) + soft_ce(lR, Qtr_t[idx, 1])
            opt.zero_grad()
            loss.backward()
            opt.step()

        vloss, accL, accR, maeL, maeR = evaluate(model, Xva_t, Yva_t, Qva_t)
        if vloss < best:
            best = vloss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if epoch % 5 == 0 or epoch == EPOCHS - 1:
            print(f"epoch {epoch:3d}  val loss {vloss:.3f}  acc L {accL:.2f} R {accR:.2f}  "
                  f"MAE L {maeL:.2f} R {maeR:.2f}")

    model.load_state_dict(best_state)
    _, accL, accR, maeL, maeR = evaluate(model, Xva_t, Yva_t, Qva_t)
    print(f"Best: acc L {accL:.2f} R {accR:.2f}  MAE L {maeL:.2f} R {maeR:.2f}")

    linears = [m for m in model.net if isinstance(m, nn.Linear)]
    out = {"n_layers": len(linears), "mean": mean, "std": std,
           "win": WIN, "fs": FS, "max_steps": MAX_STEPS}
    for i, lin in enumerate(linears):
        out[f"W{i}"] = lin.weight.detach().numpy()
        out[f"b{i}"] = lin.bias.detach().numpy()
    np.savez("model.npz", **out)
    print("Saved model.npz")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
