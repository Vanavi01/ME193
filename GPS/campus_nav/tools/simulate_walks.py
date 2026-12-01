"""Generate synthetic walks in the board's exact file format, to test the pipeline without hardware.

    python tools/simulate_walks.py --out sim_data
    python training/train_nav.py --data sim_data --models sim_models

Simulated sensor: calf-mounted IMU, z = up when standing. Each stride swings the calf about the
sensor x-axis and produces a heel-strike spike; turns rotate about "up"; stairs are slower with
harder impacts. Gyro bias + noise included. Taps are deliberately sloppy (late, jittery,
sometimes missing) like real demonstrations. No step model -> nav_core uses its peak detector.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app", "python"))
import nav_core as nc  # noqa: E402

ROUTE = [("walk", 25), ("turn", 90), ("walk", 15), ("stairs", 6), ("walk", 10), ("turn", -90),
         ("walk", 30), ("turn", 90), ("walk", 8)]


def synth(route, rng, step_len, cadence=1.8, bias=(0.8, -0.5, 0.6)):
    """Returns t_ms, raw int16 (N,6), and the true event times (ms) per maneuver."""
    fs, dt = nc.FS, nc.DT
    acc, gyr, truth = [], [], []
    phase = 0.0
    pitch = 0.0
    yaw = 0.0

    def emit(n, stride_hz, yaw_rate=0.0, impact=2.3, swing=150.0):
        nonlocal phase, pitch
        for _ in range(n):
            if stride_hz > 0:
                prev = phase
                phase += stride_hz * dt
                gx = swing * np.cos(2 * np.pi * phase)
                strike = np.floor(phase) != np.floor(prev)
            else:
                gx, strike = 0.0, False
            pitch += gx * dt
            pitch *= 0.995                      # keep the calf roughly vertical on average
            th = np.radians(pitch)
            a = np.array([0.0, np.sin(th), np.cos(th)])
            if strike:
                a[2] += impact
            a += rng.normal(0, 0.04, 3)
            g = np.array([gx, 0.0, yaw_rate]) + bias + rng.normal(0, 0.4, 3)
            acc.append(a)
            gyr.append(g)

    emit(int(2.5 * fs), 0)                                  # stand still: calibration
    for kind, val in route:
        t_now = len(acc) * 20
        stride_hz = cadence / 2 * rng.uniform(0.92, 1.08)
        if kind == "walk":
            secs = val * rng.uniform(0.95, 1.05) / (step_len * stride_hz * 2)
            emit(int(secs * fs), stride_hz)
        elif kind == "stairs":
            truth.append(("stairs", t_now))
            secs = val / (0.3 * stride_hz * 1.5)            # short steps, slower
            emit(int(secs * fs), stride_hz * 0.75, impact=3.0, swing=200)
        elif kind == "turn":
            truth.append(("left" if val > 0 else "right", t_now))
            secs = 2.0
            emit(int(secs * fs), stride_hz * 0.8, yaw_rate=val / secs)
    truth.append(("arrived", len(acc) * 20))
    emit(int(1.5 * fs), 0)
    acc, gyr = np.array(acc), np.array(gyr)
    raw = np.concatenate([np.clip(acc * nc.ACC_SCALE, -32768, 32767),
                          np.clip(gyr * nc.GYRO_SCALE, -32768, 32767)], 1).astype(int)
    t = 1_000_000 + np.arange(len(raw)) * 20
    return t, raw, [(a, int(1_000_000 + tm)) for a, tm in truth]


def sloppy_taps(truth, rng, src):
    taps = []
    for a, t in truth:
        if a in ("left", "right") and rng.random() < 0.08:
            continue                                         # forgot to tap
        lag = rng.normal(800, 700) if a != "arrived" else rng.normal(300, 300)
        taps.append({"t": int(t + lag), "action": a, "src": src})
    if rng.random() < 0.3:                                   # an accidental extra tap
        taps.append({"t": int(truth[0][1] - 9000), "action": "right", "src": src})
    return sorted(taps, key=lambda e: e["t"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="sim_data")
    ap.add_argument("--route", default="Sim: Halligan to Tisch")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    store = nc.WalkStore(args.out)
    users = {"alice": 0.72, "bob": 0.66}
    cfg = {"users": {u: {"step_len_m": round(s + rng.normal(0, 0.02), 2)} for u, s in users.items()},
           "routes": [args.route]}
    nc.save_config(args.out, cfg)
    plan = [("alice", "demo"), ("bob", "demo"), ("alice", "demo"), ("bob", "demo"),
            ("alice", "dagger"), ("bob", "dagger"), ("alice", "test")]
    for user, mode in plan:
        wid = store.next_id()
        t, raw, truth = synth(ROUTE, rng, users[user])
        with open(store.path(wid, "_imu.csv"), "w") as f:
            f.write("t_ms,ax,ay,az,gx,gy,gz\n")
            for ti, r in zip(t, raw):
                f.write(f"{ti}," + ",".join(str(v) for v in r) + "\n")
        if mode == "demo":
            ev = sloppy_taps(truth, rng, "tap")
        elif mode == "dagger":   # corrections only where the (imaginary) policy was wrong
            ev = [{"t": int(tm + rng.normal(500, 300)), "action": a, "src": "correction"}
                  for a, tm in truth if a in ("stairs",) or rng.random() < 0.3]
        else:
            ev = []
        meta = {"id": wid, "route": args.route, "user": user, "mode": mode,
                "started": f"sim {wid}", "events_raw": ev, "events": None, "excluded": False,
                "duration_s": round(len(t) / nc.FS, 1), "truth": truth}
        store.save(meta)
        print(f"walk {wid}: {user} {mode} {len(t) / nc.FS:.0f} s, {len(ev)} taps")
    print(f"Wrote {args.out}/  (truth events are stored in each json under 'truth')")


if __name__ == "__main__":
    main()
