"""Train the navigator policy on the laptop (the board's Train button does the same for kNN).

    scp -r arduino@<board>.local:~/ArduinoApps/<app>/python/data ./data
    scp -r arduino@<board>.local:~/ArduinoApps/<app>/python/models ./models   # step counters
    python training/train_nav.py --data ./data --models ./models --route "classroom -> nolop"
    # or, inside the board folder (gps-counter/python):  python train_nav.py --route "classroom -> nolop"
    python training/train_nav.py ... --model mlp          # small neural net instead of kNN
    scp models/nav_*.npz arduino@<board>.local:~/ArduinoApps/<app>/python/models/

It replays every walk through the exact odometry code the board uses (app/python/nav_core.py),
builds labels from your (reviewed) events, prints a leave-one-walk-out evaluation and saves
models/nav_<route>.npz.

Requires: numpy (+ torch for --model mlp)
"""
import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
for _cand in (_HERE, os.path.join(_HERE, "..", "app", "python")):   # board folder or framework
    if os.path.exists(os.path.join(_cand, "nav_core.py")):
        sys.path.insert(0, _cand)
        break
import nav_core as nc  # noqa: E402


def fit_mlp(walks, hidden=(32, 32), epochs=300, seed=0):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    X = np.concatenate([w["X"][w["valid"]] for w in walks]).astype(np.float32)
    y = np.concatenate([w["y"][w["valid"]] for w in walks])
    wt = np.concatenate([w["w"][w["valid"]] for w in walks]).astype(np.float32)
    mean, std = X.mean(0), X.std(0) + 1e-3
    # Balance classes: maneuvers are rare compared to "straight".
    cls_w = np.bincount(y, minlength=nc.NA).astype(np.float32)
    cls_w = np.where(cls_w > 0, cls_w.sum() / (nc.NA * np.maximum(cls_w, 1)), 0) ** 0.5
    Xt = torch.tensor((X - mean) / std)
    yt = torch.tensor(y)
    wt_t = torch.tensor(wt * cls_w[y])
    layers, prev = [], X.shape[1]
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(0.1)]
        prev = h
    layers.append(nn.Linear(prev, nc.NA))
    net = nn.Sequential(*layers)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-3)
    for _ in range(epochs):
        net.train()
        xb = Xt + 0.05 * torch.randn_like(Xt)        # small feature noise = cheap augmentation
        loss = (F.cross_entropy(net(xb), yt, reduction="none") * wt_t).sum() / wt_t.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    lin = [m for m in net if isinstance(m, nn.Linear)]
    m = {"kind": "mlp", "n_layers": len(lin), "mean": mean, "std": std, "info": "{}"}
    for i, l in enumerate(lin):
        m[f"W{i}"] = l.weight.detach().numpy()
        m[f"b{i}"] = l.bias.detach().numpy()
    return m


class _NpzLike(dict):
    files = property(lambda self: list(self.keys()))


def mlp_policy(m):
    return nc.MLPPolicy(_NpzLike(m))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--models", default="models", help="step_<user>.npz in, nav_<route>.npz out")
    ap.add_argument("--route", help="route to train (default: every route found)")
    ap.add_argument("--step-model", help="fallback step counter for walkers without "
                    "models/step_<name>.npz (default: model.npz next to the data folder)")
    ap.add_argument("--model", choices=("knn", "mlp"), default="knn")
    ap.add_argument("--k", type=int, default=nc.DEFAULT_K)
    ap.add_argument("--force", action="store_true", help=f"allow more than {nc.MAX_WALKS} walks")
    ap.add_argument("--list", action="store_true", help="just list walks")
    args = ap.parse_args()

    store = nc.WalkStore(args.data)
    cfg = nc.load_config(args.data)
    legacy = args.step_model or os.path.join(os.path.dirname(os.path.abspath(args.data)), "model.npz")
    finder = nc.ModelFinder([args.models], legacy)
    os.makedirs(args.models, exist_ok=True)

    summ = store.summaries()
    if args.list or not summ:
        for s in summ:
            print(s)
        if not summ:
            print(f"No walks in {args.data}")
        return
    routes = [args.route] if args.route else sorted({s["route"] for s in summ})
    for u in sorted({s["user"] for s in summ}):
        sm = finder.step(u)
        print(f"walker {u!r}: step length {nc.step_len(cfg, u)} m, step model "
              f"{sm.path if sm else 'NONE -> peak-detector fallback'}")

    for route in routes:
        out = os.path.join(args.models, f"nav_{nc.slug(route)}.npz")
        print(f"\n=== {route} ===")
        if args.model == "knn":
            try:
                nc.train_route(store, finder, cfg, route, out, k=args.k, force=args.force)
            except ValueError as e:
                sys.exit(f"Not trained: {e}")
            continue
        n_total = len(store.training_ids())
        if n_total > nc.MAX_WALKS and not args.force:
            sys.exit(f"{n_total} training walks in total > {nc.MAX_WALKS}; exclude some or pass --force")
        walks, rev = nc.collect_training(store, finder, cfg, route)
        if not walks and not rev:
            sys.exit(f"Not trained: no labeled walks for {route!r}")
        print(f"walks {list(walks)} + reversed walks {list(rev)} of the opposite route")
        report, acc = nc.evaluate_lowo(walks, lambda ws: mlp_policy(fit_mlp(ws)),
                                       extra=list(rev.values()))
        print(report)
        allw = list(walks.values()) + list(rev.values())
        m = fit_mlp(allw)
        m["info"] = json.dumps({"route": route, "kind": "mlp", "walks": list(walks),
                                "reversed_walks": list(rev), "features": nc.FEATURE_NAMES,
                                "users": sorted({w["meta"]["user"] for w in allw}),
                                "lowo_acc": None if acc is None else round(acc, 3)})
        np.savez(out, **m)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
