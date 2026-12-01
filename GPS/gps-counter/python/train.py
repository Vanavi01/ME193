"""Train the step-count MLP on recorded sessions.

Usage:  python train.py path/to/data_dir
Output: model.npz (copy into the app's python/ folder on the UNO Q)

Requires: numpy, torch
"""
import glob
import os
import sys
import numpy as np
import torch
import torch.nn as nn

# ---- config -------------------------------------------------------------
FS = 50                 # Hz, must match the sketch
WIN_S = 2.5             # window length in seconds
STRIDE_S = 0.1          # training window stride (small = more position variety)
MAX_STEPS = 4           # classes 0..4 per foot
STRAPPED_FOOT = 0       # 0 = sensor on left calf, 1 = right (used for lag estimate)
LAG_MS = None           # None = estimate from data; or set e.g. 200
VAL_FRAC = 0.2          # last 20% of each session is validation
HIDDEN = (128, 64)
EPOCHS = 60
ACC_SCALE, GYRO_SCALE = 4096.0, 65.5

WIN = int(round(FS * WIN_S))
STRIDE = max(1, int(round(FS * STRIDE_S)))
DT_MS = 1000.0 / FS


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


def estimate_lag(sessions, foot):
    """Median delay between the impact peak on the strapped leg and its button press."""
    lags = []
    for t, x, steps in sessions:
        mag = np.linalg.norm(x[:, :3], axis=1)
        for tp in steps[steps[:, 1] == foot, 0]:
            m = (t >= tp - 600) & (t <= tp)
            if m.sum() >= 5:
                lags.append(tp - t[m][np.argmax(mag[m])])
    if not lags:
        return 0.0
    lags = np.array(lags)
    print(f"Press lag: median {np.median(lags):.0f} ms, IQR "
          f"{np.percentile(lags, 25):.0f}-{np.percentile(lags, 75):.0f} ms (n={len(lags)})")
    return float(np.clip(np.median(lags), 0, 400))


def make_windows(t, x, steps, lag):
    true_t = steps[:, 0] - lag
    feet = steps[:, 1].astype(int)
    X, Y, clipped = [], [], 0
    for s in range(0, len(t) - WIN + 1, STRIDE):
        t0 = t[s]
        t1 = t0 + WIN * DT_MS
        inwin = (true_t >= t0) & (true_t < t1)
        c = [int(np.sum(inwin & (feet == f))) for f in (0, 1)]
        clipped += any(v > MAX_STEPS for v in c)
        X.append(x[s:s + WIN])
        Y.append([min(v, MAX_STEPS) for v in c])
    return np.array(X), np.array(Y), clipped


def build_dataset(sessions, lag):
    Xtr, Ytr, Xva, Yva, clipped, total = [], [], [], [], 0, 0
    for t, x, steps in sessions:
        X, Y, c = make_windows(t, x, steps, lag)
        if len(X) == 0:
            continue
        clipped += c
        total += len(X)
        split = int(len(X) * (1 - VAL_FRAC))
        gap = WIN // STRIDE   # drop overlapping windows at the boundary (no leakage)
        Xtr.append(X[:max(0, split - gap)]); Ytr.append(Y[:max(0, split - gap)])
        Xva.append(X[split:]); Yva.append(Y[split:])
    if clipped:
        print(f"warning: {clipped}/{total} windows had >{MAX_STEPS} steps on a foot (clipped)")
    return (np.concatenate(Xtr), np.concatenate(Ytr),
            np.concatenate(Xva), np.concatenate(Yva))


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


def evaluate(model, X, Y, loss_fn):
    model.eval()
    with torch.no_grad():
        lL, lR = model(X)
        loss = (loss_fn(lL, Y[:, 0]) + loss_fn(lR, Y[:, 1])).item()
        pL, pR = lL.argmax(1), lR.argmax(1)
        accL = (pL == Y[:, 0]).float().mean().item()
        accR = (pR == Y[:, 1]).float().mean().item()
        maeL = (pL - Y[:, 0]).abs().float().mean().item()
        maeR = (pR - Y[:, 1]).abs().float().mean().item()
    return loss, accL, accR, maeL, maeR


def main(data_dir):
    prefixes = sorted(p[:-8] for p in glob.glob(os.path.join(data_dir, "*_imu.csv")))
    if not prefixes:
        sys.exit(f"No *_imu.csv files in {data_dir}")
    print(f"Loading {len(prefixes)} session(s)")
    sessions = [load_session(p) for p in prefixes]

    lag = LAG_MS if LAG_MS is not None else estimate_lag(sessions, STRAPPED_FOOT)
    print(f"Using lag = {lag:.0f} ms")

    Xtr, Ytr, Xva, Yva = build_dataset(sessions, lag)
    print(f"Windows: train {len(Xtr)}, val {len(Xva)}")
    for f, name in ((0, "left"), (1, "right")):
        print(f"  {name} label counts (train):", np.bincount(Ytr[:, f], minlength=MAX_STEPS + 1))

    mean = Xtr.reshape(-1, 6).mean(0)
    std = Xtr.reshape(-1, 6).std(0) + 1e-6
    norm = lambda X: torch.tensor(((X - mean) / std).reshape(len(X), -1), dtype=torch.float32)
    Xtr_t, Xva_t = norm(Xtr), norm(Xva)
    Ytr_t, Yva_t = torch.tensor(Ytr), torch.tensor(Yva)

    model = StepMLP(WIN * 6, HIDDEN, MAX_STEPS + 1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    best, best_state = float("inf"), None

    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        for i in range(0, len(perm), 256):
            idx = perm[i:i + 256]
            xb = Xtr_t[idx]
            # Light augmentation: random gain per window and sensor noise.
            xb = xb * (1 + 0.05 * torch.randn(len(xb), 1)) + 0.05 * torch.randn_like(xb)
            lL, lR = model(xb)
            loss = loss_fn(lL, Ytr_t[idx, 0]) + loss_fn(lR, Ytr_t[idx, 1])
            opt.zero_grad()
            loss.backward()
            opt.step()

        vloss, accL, accR, maeL, maeR = evaluate(model, Xva_t, Yva_t, loss_fn)
        if vloss < best:
            best = vloss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if epoch % 5 == 0 or epoch == EPOCHS - 1:
            print(f"epoch {epoch:3d}  val loss {vloss:.3f}  acc L {accL:.2f} R {accR:.2f}  "
                  f"MAE L {maeL:.2f} R {maeR:.2f}")

    model.load_state_dict(best_state)
    _, accL, accR, maeL, maeR = evaluate(model, Xva_t, Yva_t, loss_fn)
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