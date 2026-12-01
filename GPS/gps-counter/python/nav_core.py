"""Campus navigator core - shared by the UNO Q app (main.py) and the laptop (training/train_nav.py).

Pipeline (the SAME code runs live and offline, so training features never drift from live ones):

    raw IMU, 50 Hz
      -> Odometry: trained step counter (distance) + gyro about gravity (heading)
      -> one "tick" every 0.5 s with a small feature vector
            (how far you've walked, how far since the last turn, how many left/right turns,
             which way you face, are you mid-turn, cadence, ...)
      -> Policy, behavior-cloned from your demonstrations
      -> action: straight / left / right / stairs / arrived

Labels: during a walk you tap sparse EVENTS ("left" when you turn left, "stairs" where stairs
start, "arrived" at the door). Offline, turn events are snapped onto turns the gyro actually
measured, then expanded into a dense per-tick label: "announce LEFT from LEAD_M meters before
the turn until it's done". That's why tapping a little late or early doesn't matter.

DAgger: in DAgger mode the policy navigates and you tap a correction whenever it's wrong.
Corrections become events like demo taps but with higher weight, and turns you actually made
are auto-proposed as events (the policy may have announced them correctly so you never tapped).
Everything can be fixed in the Review tab before training.
"""
import glob
import json
import os
import re
from collections import deque

import numpy as np

# ---- sensor constants (must match sketch.ino and the step counter's train.py) ----------
FS = 50
DT = 1.0 / FS
ACC_SCALE = 4096.0          # LSB per g   (+/-8 g)
GYRO_SCALE = 65.5           # LSB per dps (+/-500 dps)

# ---- odometry ---------------------------------------------------------------------------
HOP = 25                    # samples per navigation tick (0.5 s)
TICK_S = HOP * DT
CALIB_S = 1.0               # need this long STILL at the start of a walk (gyro bias + gravity).
CALIB_STILL_DPS = 6.0       # "still" = gyro within this of its mean for CALIB_S
CALIB_WALK_DPS = 100.0      # walking started before a still second -> use the stillest 0.5 s seen
CALIB_MAX_S = 10.0          # give up waiting after this long and use the stillest 0.5 s seen
HEADING_SIGN = 1.0          # +1: left turns increase heading. Flip if your mount reads backwards.
# Tuned on the real classroom<->nolop walks (2026-11-23): the calf-mounted gyro drifts about
# -0.8..-4 deg per step while walking, so turn detection has to absorb drift quickly.
GRAV_TAU_S = 4.0            # low-pass time constant for the gravity ("up") direction
SEG_TAU_S = 5.0             # slow drift / gentle curves get absorbed with this time constant
TURN_ONSET_DEG = 25.0       # heading departs this far from the segment heading -> turn starts
TURN_MIN_DEG = 40.0         # a finished turn must total at least this to count
TURN_SETTLE_DPS = 12.0      # turn ends when heading rate drops below this
TURN_MAX_S = 10.0
ZUPT_MAX_RATE = 0.2         # steps/s; below this we may be standing still -> refine gyro bias
ZUPT_MAX_DPS = 3.0
DEFAULT_STEP_LEN_M = 0.7    # per-user; set it in the Setup tab (walk 20 steps, measure, divide)
FALLBACK_WIN = int(2.5 * FS)

# ---- actions & labels -------------------------------------------------------------------
ACTIONS = ["straight", "left", "right", "stairs", "arrived"]
AIDX = {a: i for i, a in enumerate(ACTIONS)}
NA = len(ACTIONS)

LEAD_M = 4.0                # announce a maneuver this far before it
AFTER_M = 1.0               # ...and keep announcing it this far after (plus until the turn ends)
ARRIVE_LEAD_M = 2.0
STAIRS_MAX_M = 15.0         # a stairs segment ends at the next event, or after this far
DEDUP_S = 1.5               # repeated taps of the same action within this window count once
DEFAULT_K = 15              # kNN neighbours (7 was too jumpy once there were 10 walks: more false alarms)
USE_REVERSED = True         # train route A->B also on (time-reversed) walks of route B->A
SNAP_TURNS = True           # move left/right taps onto the turn the gyro measured
SNAP_S = 6.0                # ...if one of the same direction is within this many seconds
AUTO_TURN_MODES = ("dagger",)   # unreviewed walks of these modes get detected turns as events
AUTO_ARRIVED = True         # no "arrived" tap -> assume you arrived where you pressed Stop
STRAIGHT_RADIUS_M = 1.5     # a "straight" correction forces straight within this distance
CORR_RADIUS_M = 3.0         # ticks this close to a DAgger correction get weight W_CORR
W_CORR = 3.0
TRAIN_MODES = ("demo", "dagger")
MAX_WALKS = 10              # assignment limit: <= 10 walks TOTAL. Every Demo/DAgger recording
                            # (Start..Stop, however many steps) is one walk, across all routes
                            # and both partners. Excluded walks and Test walks don't count.

# (name, scale). kNN distance divides each feature by its scale: a difference of one `scale`
# counts as much as any other feature's. These are THE knobs for few-shot behavior cloning.
FEATURES = [
    ("dist",            10.0),   # m walked since start
    ("dist_since_turn",  5.0),   # m since the last detected turn
    ("left_turned",      0.7),   # total degrees of completed left turns / 90 (robust to a double
    ("right_turned",     0.7),   #   turn being detected as one 160 deg turn or as two 80s)
    ("cos_h",         1000.0),   # heading relative to the start direction. EFFECTIVELY OFF: the calf
    ("sin_h",         1000.0),   #   gyro drifts 1-4 deg/step, so absolute heading is unreliable (LOWO 0.63 -> 0.67
                                 #   with it off). Set both back to 1.0 to use heading again.
    ("recent_turn",      1.0),   # heading change over the last 3 s / 90 deg
    ("in_turn",          1.0),   # 1 while a turn is in progress
    ("step_rate",        4.0),   # steps/s
    ("acc_std",          1.0),   # g, gait intensity (stairs/running look different)
    ("stairs",           0.5),   # P(stairs) from an optional stairs classifier, else 0
]
FEATURE_NAMES = [f for f, _ in FEATURES]
FEATURE_SCALE = np.array([s for _, s in FEATURES])


def slug(name):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(name)).strip("_") or "unnamed"


# =========================================================================================
# Small numpy MLP (same .npz layout as the step counter: n_layers, W{i}, b{i}, mean, std)
# =========================================================================================
class MLP:
    def __init__(self, m):
        n = int(m["n_layers"])
        self.W = [np.asarray(m[f"W{i}"], np.float32) for i in range(n)]
        self.b = [np.asarray(m[f"b{i}"], np.float32) for i in range(n)]
        self.mean = np.asarray(m["mean"], np.float32)
        self.std = np.asarray(m["std"], np.float32)

    def logits(self, x):
        h = ((np.asarray(x, np.float32) - self.mean) / self.std).reshape(-1)
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = W @ h + b
            if i < len(self.W) - 1:
                h = np.maximum(h, 0.0)
        return h


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


class StepModel:
    """Your trained step counter (model.npz from unoQ_step_counter) used as a step-rate sensor."""

    def __init__(self, path):
        m = np.load(path)
        self.net = MLP(m)
        self.win = int(m["win"])
        self.k = int(m["max_steps"]) + 1
        self.path = path

    def expected_steps(self, window):
        """Expected number of steps (left + right) inside one window of shape (win, 6)."""
        h = self.net.logits(window)
        ks = np.arange(self.k)
        return float(softmax(h[:self.k]) @ ks + softmax(h[self.k:]) @ ks)


class StairsModel:
    """OPTIONAL stairs classifier: same .npz layout, 2 outputs [not stairs, stairs], input = one
    window of shape (win, 6). Train it however you like and save as models/stairs_<user>.npz."""

    def __init__(self, path):
        m = np.load(path)
        self.net = MLP(m)
        self.win = int(m["win"])

    def prob(self, window):
        if len(window) < self.win:
            return 0.0
        return float(softmax(self.net.logits(window[-self.win:]))[1])


class PeakStepDetector:
    """Fallback when no step model is available: count impact peaks on the strapped leg.
    Each impact is one stride = 2 steps. Good enough for testing the pipeline."""

    def __init__(self, thresh_g=1.5, min_gap_s=0.6):
        self.thresh = thresh_g
        self.gap = int(min_gap_s * FS)
        self.prev = deque(maxlen=3)
        self.i = 0
        self.last = -10 ** 9

    def push(self, mag):
        self.prev.append(mag)
        self.i += 1
        if len(self.prev) == 3:
            a, b, c = self.prev
            if b > a and b >= c and b > self.thresh and (self.i - 1 - self.last) >= self.gap:
                self.last = self.i - 1
                return 2.0
        return 0.0


# =========================================================================================
# Odometry: streaming, identical live and offline
# =========================================================================================
class Odometry:
    def __init__(self, step_model=None, step_len_m=DEFAULT_STEP_LEN_M, stairs_model=None):
        self.step_model = step_model
        self.stairs_model = stairs_model
        self.step_len = float(step_len_m)
        self.win = max(step_model.win if step_model else FALLBACK_WIN,
                       stairs_model.win if stairs_model else 0)
        self.reset()

    def reset(self):
        self.n = 0
        self.calib = []
        self.calib_hops = []
        self.calibrated = False
        self.calib_motion = None        # gyro std during calibration (dps); big = you moved
        self.bias = np.zeros(3)
        self.g_lp = np.array([0.0, 0.0, 1.0])
        self.buf = deque(maxlen=self.win)
        self.hop_gyro = []
        self.hop_steps = 0.0
        self.peaks = PeakStepDetector()
        self.heading = self.steps = self.dist = self.x = self.y = 0.0
        self.feat = Featurizer()

    @property
    def turns(self):
        return self.feat.turns

    def push(self, t, s):
        """Feed one sample (t in MCU ms, s = [ax, ay, az] in g + [gx, gy, gz] in dps).
        Returns a tick dict every HOP samples, else None."""
        s = np.asarray(s, np.float64)
        self.n += 1
        self.buf.append(s)
        if not self.calibrated:
            self.calib.append(s)
            if len(self.calib) % HOP == 0:
                self._try_calibrate()
        else:
            a, w = s[:3], s[3:] - self.bias
            self.g_lp += (DT / GRAV_TAU_S) * (a - self.g_lp)
            up = self.g_lp / (np.linalg.norm(self.g_lp) + 1e-9)
            self.heading += HEADING_SIGN * float(w @ up) * DT     # yaw rate about "up"
            self.hop_gyro.append(s[3:])
            if self.step_model is None:
                self.hop_steps += self.peaks.push(float(np.linalg.norm(a)))
        if self.n % HOP:
            return None
        return self._tick(int(t))

    def _try_calibrate(self):
        """Called every HOP samples until calibrated. Waits for CALIB_S of stillness instead of
        trusting the first seconds blindly (fidgeting after Start ruined the bias in early walks)."""
        hop = np.array(self.calib[-HOP:])
        dev = float(np.abs(hop[:, 3:] - hop[:, 3:].mean(0)).max())
        self.calib_hops.append((dev, hop))
        need = max(1, int(round(CALIB_S / TICK_S)))
        recent = self.calib_hops[-need:]
        if len(recent) == need and all(d < CALIB_STILL_DPS for d, _ in recent):
            chosen = recent
        elif dev > CALIB_WALK_DPS or len(self.calib) >= CALIB_MAX_S * FS:
            chosen = [min(self.calib_hops[:-1] or self.calib_hops, key=lambda h: h[0])]
        else:
            return
        c = np.concatenate([h for _, h in chosen])
        self.bias = c[:, 3:].mean(0)
        self.g_lp = c[:, :3].mean(0)
        self.calib_motion = max(d for d, _ in chosen)     # dps; > CALIB_STILL_DPS = poor calib
        self.calibrated = True
        self.calib, self.calib_hops = [], []

    # ---- per tick ------------------------------------------------------------------------
    def _tick(self, t):
        inc = 0.0
        if self.calibrated:
            if self.step_model is not None:
                if len(self.buf) >= self.step_model.win:
                    w = np.array(self.buf)[-self.step_model.win:]
                    # Overlapping windows: each sample is covered win/HOP times, so scaling by
                    # HOP/win integrates the step RATE without double counting.
                    inc = self.step_model.expected_steps(w) * HOP / self.step_model.win
            else:
                inc = self.hop_steps
        self.hop_steps = 0.0
        rate = inc / TICK_S
        dd = inc * self.step_len
        self.steps += inc
        self.dist += dd
        hr = np.radians(self.heading)
        self.x += dd * np.cos(hr)
        self.y += dd * np.sin(hr)
        self._zupt(rate)
        buf = np.array(self.buf)
        acc_std = float(np.linalg.norm(buf[:, :3], axis=1).std()) if len(buf) > 1 else 0.0
        stairs = self.stairs_model.prob(buf) if (self.stairs_model and self.calibrated) else 0.0
        tick = {"t": t, "calib": not self.calibrated, "steps": round(self.steps, 2),
                "dist": round(self.dist, 2), "heading": round(self.heading, 1),
                "x": round(self.x, 2), "y": round(self.y, 2), "rate": round(rate, 2),
                "acc_std": round(acc_std, 4), "stairs": round(stairs, 3)}
        tick["feats"], done = self.feat.update(tick)
        if done:
            tick["turn"] = done
        return tick

    def _zupt(self, rate):
        """Standing still? Nudge the gyro bias toward what the gyro reads now (less drift)."""
        if self.calibrated and len(self.hop_gyro) >= HOP // 2:
            g = np.array(self.hop_gyro)
            m = g.mean(0)
            if (rate < ZUPT_MAX_RATE and np.abs(g - m).max() < ZUPT_MAX_DPS
                    and np.linalg.norm(m - self.bias) < ZUPT_MAX_DPS):
                self.bias += 0.1 * (m - self.bias)
        self.hop_gyro = []


class Featurizer:
    """Turn detection + policy features from the per-tick odometry signals (t, dist, heading,
    rate, acc_std, stairs). Kept separate from Odometry so it can also run on a time-REVERSED
    walk: a nolop->classroom walk replayed backwards becomes classroom->nolop training data."""

    def __init__(self):
        self.started = False
        self.hist = deque(maxlen=int(round(3.0 / TICK_S)) + 1)
        self.prev_heading = self.seg_heading = 0.0
        self.last_turn_dist = 0.0
        self.turn = None
        self.turns = []
        self.left_deg = self.right_deg = 0.0

    def update(self, k):
        """k: tick dict. Returns (feature list, finished turn or None)."""
        if k["calib"]:
            return [0.0] * len(FEATURES), None
        h, d, t = k["heading"], k["dist"], k["t"]
        if not self.started:
            self.started = True
            self.prev_heading = self.seg_heading = h
        done = self._update_turns(t, h, d)
        self.hist.append(h)
        hr = np.radians(h)
        feats = [d, d - self.last_turn_dist, self.left_deg / 90.0, self.right_deg / 90.0,
                 float(np.cos(hr)), float(np.sin(hr)), (h - self.hist[0]) / 90.0,
                 1.0 if self.turn else 0.0, k["rate"], k["acc_std"], k["stairs"]]
        return feats, done

    def _update_turns(self, t, h, d):
        rate_h = (h - self.prev_heading) / TICK_S
        self.prev_heading = h
        if self.turn is None:
            if abs(h - self.seg_heading) > TURN_ONSET_DEG:
                self.turn = {"t_start": t, "d_start": round(d, 2), "h0": self.seg_heading}
            else:
                self.seg_heading += (TICK_S / SEG_TAU_S) * (h - self.seg_heading)
            return None
        dur = (t - self.turn["t_start"]) / 1000.0
        if (abs(rate_h) < TURN_SETTLE_DPS and dur >= 2 * TICK_S) or dur > TURN_MAX_S:
            ang = h - self.turn["h0"]
            done = None
            if abs(ang) >= TURN_MIN_DEG:
                done = {"t_start": self.turn["t_start"], "t_end": t,
                        "d_start": self.turn["d_start"], "d_end": round(d, 2),
                        "angle": round(ang, 1), "dir": "left" if ang > 0 else "right"}
                self.turns.append(done)
                if ang > 0:
                    self.left_deg += ang
                else:
                    self.right_deg -= ang
                self.last_turn_dist = d
            self.seg_heading = h
            self.turn = None
            return done
        return None


def raw_to_phys(raw):
    return [raw[0] / ACC_SCALE, raw[1] / ACC_SCALE, raw[2] / ACC_SCALE,
            raw[3] / GYRO_SCALE, raw[4] / GYRO_SCALE, raw[5] / GYRO_SCALE]


def load_imu(path):
    """Robust to a truncated file (power loss leaves NUL bytes / a partial last line)."""
    rows = []
    with open(path, errors="replace") as f:
        next(f, None)
        for line in f:
            parts = line.replace("\0", "").strip().split(",")
            if len(parts) == 7:
                try:
                    rows.append([float(p) for p in parts])
                except ValueError:
                    pass
    a = np.array(rows, dtype=np.float64).reshape(-1, 7)
    if a.size == 0:
        return np.zeros(0), np.zeros((0, 6))
    t = a[:, 0]
    x = a[:, 1:7].astype(np.float64)
    x[:, :3] /= ACC_SCALE
    x[:, 3:] /= GYRO_SCALE
    return t, x


def replay(t, x, odo):
    odo.reset()
    ticks = []
    for ti, xi in zip(t, x):
        k = odo.push(ti, xi)
        if k is not None:
            ticks.append(k)
    return ticks, list(odo.turns)


# =========================================================================================
# Storage: data/walk_NNN_imu.csv (raw, like the step counter), walk_NNN.json (meta + events),
#          walk_NNN_policy.csv (what the navigator said, DAgger/Test walks only)
# =========================================================================================
class WalkStore:
    def __init__(self, data_dir):
        self.dir = data_dir
        os.makedirs(self.dir, exist_ok=True)
        self._cache = {}

    def path(self, wid, suffix):
        return os.path.join(self.dir, f"walk_{int(wid):03d}{suffix}")

    def ids(self):
        out = []
        for p in glob.glob(os.path.join(self.dir, "walk_*.json")):
            m = re.match(r"walk_(\d+)\.json$", os.path.basename(p))
            if m:
                out.append(int(m.group(1)))
        return sorted(out)

    def next_id(self):
        n = 0
        while os.path.exists(self.path(n, "_imu.csv")) or os.path.exists(self.path(n, ".json")):
            n += 1
        return n

    def load(self, wid):
        p = self.path(wid, ".json")
        mt = os.path.getmtime(p)
        c = self._cache.get(wid)
        if c is None or c[0] != mt:
            with open(p) as f:
                c = (mt, json.load(f))
            self._cache[wid] = c
        return json.loads(json.dumps(c[1]))   # copy

    def save(self, meta):
        p = self.path(meta["id"], ".json")
        tmp = p + ".tmp"
        with open(tmp, "w") as f:
            json.dump(meta, f, indent=1)
        os.replace(tmp, p)

    def imu(self, wid):
        return load_imu(self.path(wid, "_imu.csv"))

    def policy_log(self, wid):
        """(t, raw_action, shown_action) arrays, or None."""
        p = self.path(wid, "_policy.csv")
        if not os.path.exists(p):
            return None
        a = np.loadtxt(p, delimiter=",", skiprows=1, ndmin=2)
        if a.size == 0:
            return None
        return a[:, 0], a[:, 1].astype(int), a[:, 2].astype(int)

    def summaries(self):
        out = []
        for wid in self.ids():
            try:
                m = self.load(wid)
            except (OSError, ValueError):
                continue
            out.append({k: m.get(k) for k in ("id", "route", "user", "mode", "excluded",
                                              "duration_s", "started")}
                       | {"reviewed": m.get("events") is not None,
                          "n_events": len(m.get("events") or m.get("events_raw") or [])})
        return out

    def training_ids(self, route=None):
        """Demo/DAgger walks that count toward training (route=None: all routes)."""
        return [s["id"] for s in self.summaries()
                if (route is None or s["route"] == route)
                and s["mode"] in TRAIN_MODES and not s["excluded"]]


def load_config(data_dir):
    p = os.path.join(data_dir, "config.json")
    cfg = {"users": {}, "routes": []}
    if os.path.exists(p):
        with open(p) as f:
            cfg.update(json.load(f))
    return cfg


def save_config(data_dir, cfg):
    os.makedirs(data_dir, exist_ok=True)
    with open(os.path.join(data_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)


def step_len(cfg, user):
    return float(cfg.get("users", {}).get(user, {}).get("step_len_m", DEFAULT_STEP_LEN_M))


def find_model(dirs, prefix, user):
    """models/<prefix>_<user>.npz, then models/<prefix>.npz. Returns a path or None."""
    for d in dirs:
        for name in (f"{prefix}_{slug(user)}.npz", f"{prefix}.npz"):
            p = os.path.join(d, name)
            if os.path.exists(p):
                return p
    return None


class ModelFinder:
    """Loads (and caches) each user's step counter / optional stairs model."""

    def __init__(self, dirs, legacy_step_path=None):
        self.dirs = dirs
        self.legacy = legacy_step_path
        self._cache = {}

    def _get(self, cls, prefix, user):
        p = find_model(self.dirs, prefix, user)
        if p is None and prefix == "step" and self.legacy and os.path.exists(self.legacy):
            p = self.legacy
        if p is None:
            return None
        key = (p, os.path.getmtime(p))
        if key not in self._cache:
            self._cache[key] = cls(p)
        return self._cache[key]

    def step(self, user):
        return self._get(StepModel, "step", user)

    def stairs(self, user):
        return self._get(StairsModel, "stairs", user)

    def odometry(self, cfg, user):
        return Odometry(self.step(user), step_len(cfg, user), self.stairs(user))


# =========================================================================================
# Labels: sparse events -> dense per-tick actions
# =========================================================================================
def tick_index(tick_t, t):
    return int(np.clip(np.searchsorted(tick_t, t), 0, len(tick_t) - 1))


def resolve_events(meta, ticks, turns):
    """Final events used for training. Uses reviewed events if the walk has been reviewed,
    otherwise the raw taps plus auto-proposals. Each event gets i (tick), dist, snapped flag."""
    if not ticks:
        return []
    reviewed = meta.get("events") is not None
    evs = [dict(e) for e in (meta["events"] if reviewed else meta.get("events_raw", []))
           if e.get("action") in AIDX]
    # Collapse repeated taps (same action within DEDUP_S): mashing "arrived" 9 times = once.
    deduped = []
    for e in sorted(evs, key=lambda e: e["t"]):
        if any(p["action"] == e["action"] and e["t"] - p["t"] < DEDUP_S * 1000 for p in deduped[-3:]):
            continue
        deduped.append(e)
    tick_t = np.array([k["t"] for k in ticks])
    used = set()
    out = []
    for e in deduped:
        e.setdefault("src", "tap")
        e["t_tap"] = e.get("t_tap", e["t"])
        if SNAP_TURNS and e["action"] in ("left", "right") and not e.get("nosnap"):
            best = None
            for j, tr in enumerate(turns):
                if tr["dir"] != e["action"] or j in used:
                    continue
                dt = min(abs(tr["t_start"] - e["t_tap"]), abs(tr["t_end"] - e["t_tap"])) / 1000
                if dt <= SNAP_S and (best is None or dt < best[0]):
                    best = (dt, j)
            if best is not None:
                used.add(best[1])
                e["t"] = turns[best[1]]["t_start"]
                e["t_end"] = turns[best[1]]["t_end"]
                e["snapped"] = True
        out.append(e)
    if not reviewed:
        if meta.get("mode") in AUTO_TURN_MODES:
            for j, tr in enumerate(turns):
                if j not in used:
                    out.append({"t": tr["t_start"], "t_tap": tr["t_start"], "t_end": tr["t_end"],
                                "action": tr["dir"], "src": "auto", "snapped": True})
        if AUTO_ARRIVED and not any(e["action"] == "arrived" for e in out):
            out.append({"t": ticks[-1]["t"], "t_tap": ticks[-1]["t"], "action": "arrived",
                        "src": "auto"})
    for e in out:
        e["i"] = tick_index(tick_t, e["t"])
        e["dist"] = ticks[e["i"]]["dist"]
    return sorted(out, key=lambda e: e["t"])


def event_segments(events, ticks):
    """Where each maneuver physically happens, in meters along the walk: [{action, d0, d1, src}].

    left/right  the measured turn (start..end) if snapped, else the tap point
    stairs      from the stairs tap to the NEXT event (a "straight" tap, a turn, ...), max
                STAIRS_MAX_M. Tapping Stairs at the bottom and Straight at the top is the
                intended way to mark a flight, but a following turn also ends it.
    arrived     the arrival point
    straight    a DAgger correction ("you announced something that isn't there") forces
                straight; a straight tap in a demo is only an end marker for stairs."""
    if not ticks:
        return []
    tick_t = np.array([k["t"] for k in ticks])
    evs = sorted(events, key=lambda e: e["t"])
    segs = []
    for i, e in enumerate(evs):
        a, d0 = e["action"], e["dist"]
        if a in ("left", "right"):
            d1 = ticks[tick_index(tick_t, e["t_end"])]["dist"] if "t_end" in e else d0
        elif a == "stairs":
            nxt = next((f["dist"] for f in evs[i + 1:] if f["t"] > e["t"]), d0)
            d1 = min(nxt, d0 + STAIRS_MAX_M)
        elif a == "straight" and e.get("src") != "correction":
            continue
        else:
            d1 = d0
        segs.append({"action": a, "d0": round(d0, 2), "d1": round(max(d0, d1), 2),
                     "src": e.get("src", "tap")})
    return segs


def dense_labels(ticks, segs):
    """Segments -> y (action index per tick), w (sample weight), valid (usable for training).
    Announce each maneuver from LEAD_M before it until AFTER_M after it. Later priorities
    overwrite earlier ones: stairs < turns < arrived < straight corrections."""
    n = len(ticks)
    d = np.array([k["dist"] for k in ticks])
    y = np.zeros(n, int)
    w = np.ones(n)
    valid = np.array([not k["calib"] for k in ticks], bool)
    prio = {"stairs": 0, "left": 1, "right": 1, "arrived": 2, "straight": 3}
    for s in sorted(segs, key=lambda s: (prio[s["action"]], s["d0"])):
        a = s["action"]
        if a == "arrived":
            m = d >= s["d0"] - ARRIVE_LEAD_M
        elif a == "straight":
            m = (d >= s["d0"] - STRAIGHT_RADIUS_M) & (d <= s["d1"] + STRAIGHT_RADIUS_M)
        else:
            m = (d >= s["d0"] - LEAD_M) & (d <= s["d1"] + AFTER_M)
        y[m] = AIDX[a]
        if s.get("src") == "correction":
            near = (d >= s["d0"] - CORR_RADIUS_M) & (d <= s["d1"] + CORR_RADIUS_M)
            w[near] = np.maximum(w[near], W_CORR)
    return y, w, valid


def _pack(meta, ticks, turns, events, segs):
    y, w, valid = dense_labels(ticks, segs)
    X = np.array([k["feats"] for k in ticks]) if ticks else np.zeros((0, len(FEATURES)))
    return {"meta": meta, "ticks": ticks, "turns": turns, "events": events, "segments": segs,
            "X": X, "y": y, "w": w, "valid": valid}


def process_walk(store, finder, cfg, wid):
    """Replay a walk through odometry and build its labels. Cached by file mtimes."""
    meta = store.load(wid)
    key = (wid, os.path.getmtime(store.path(wid, "_imu.csv")),
           os.path.getmtime(store.path(wid, ".json")), step_len(cfg, meta["user"]),
           getattr(finder.step(meta["user"]), "path", None))
    c = getattr(store, "_proc", {})
    store._proc = c
    if key in c:
        return c[key]
    t, x = store.imu(wid)
    ticks, turns = replay(t, x, finder.odometry(cfg, meta["user"]))
    events = resolve_events(meta, ticks, turns)
    out = _pack(meta, ticks, turns, events, event_segments(events, ticks))
    for old in [k for k in c if k[0] == wid]:
        del c[old]     # stale version of this walk
    c[key] = out
    return out


def reverse_walk(w):
    """Mirror a processed walk in time: walking B->A played backwards is a walk A->B.
    Distances count from the other end, left/right swap (heading changes flip sign), every
    maneuver segment is mirrored, and the original start becomes the destination ("arrived").
    Features are recomputed by the same Featurizer, so they look like a live A->B walk."""
    tk = [k for k in w["ticks"] if not k["calib"]]
    if len(tk) < 2:
        return None
    D, h_end, s_end = tk[-1]["dist"], tk[-1]["heading"], tk[-1]["steps"]
    ta, tb = tk[0]["t"], tk[-1]["t"]
    fz = Featurizer()
    ticks = []
    for k in reversed(tk):
        r = {kk: v for kk, v in k.items() if kk not in ("turn", "feats")}
        r.update(t=ta + tb - k["t"], dist=round(D - k["dist"], 2),
                 heading=round(k["heading"] - h_end, 1), steps=round(s_end - k["steps"], 2))
        r["feats"], done = fz.update(r)
        if done:
            r["turn"] = done
        ticks.append(r)
    flip = {"left": "right", "right": "left"}
    segs = [dict(s, action=flip.get(s["action"], s["action"]),
                 d0=round(D - s["d1"], 2), d1=round(D - s["d0"], 2))
            for s in w["segments"] if s["action"] != "arrived"]
    segs.append({"action": "arrived", "d0": D, "d1": D, "src": "auto"})
    meta = dict(w["meta"], reversed=True)
    return _pack(meta, ticks, list(fz.turns), [], segs)


def _route_key(name):
    return [p.strip().lower() for p in re.split(r"->|→", str(name))]


def reverse_routes(route, all_routes, cfg=None):
    """Routes recorded in the opposite direction of `route`: config "reverse_routes" mapping,
    else by name ("classroom -> nolop" <-> "nolop -> classroom")."""
    explicit = (cfg or {}).get("reverse_routes", {}).get(route)
    if explicit is not None:
        return list(explicit)
    k = _route_key(route)
    return [r for r in all_routes if r != route and len(k) == 2 and _route_key(r) == k[::-1]]


def has_labels(w):
    """False for a walk with no maneuver taps at all (only straight / auto 'arrived')."""
    return any(s["action"] != "arrived" or s["src"] != "auto" for s in w["segments"])


# =========================================================================================
# Policies
# =========================================================================================
class KNNPolicy:
    """Weighted k-nearest-neighbours over hand-scaled features. With <= 10 walks this beats a
    neural net: it can't overfit in weird ways, 'training' is instant (runs on the board), and
    DAgger aggregation is literally appending rows."""
    kind = "knn"

    def __init__(self, X, y, w, k=7, scale=FEATURE_SCALE, info=None):
        self.X = np.asarray(X, np.float64)
        self.y = np.asarray(y, int)
        self.w = np.asarray(w, np.float64)
        self.k = int(k)
        self.scale = np.asarray(scale, np.float64)
        self.info = info or {}

    def predict_proba(self, f):
        d = np.sqrt((((self.X - np.asarray(f)) / self.scale) ** 2).sum(1))
        k = min(self.k, len(d))
        idx = np.argpartition(d, k - 1)[:k]
        p = np.bincount(self.y[idx], weights=self.w[idx] / (d[idx] + 0.05), minlength=NA)
        return p / p.sum()

    def save(self, path):
        np.savez(path, kind="knn", X=self.X, y=self.y, w=self.w, k=self.k, scale=self.scale,
                 info=json.dumps(self.info))


class MLPPolicy:
    kind = "mlp"

    def __init__(self, m):
        self.net = MLP(m)
        self.info = json.loads(str(m["info"])) if "info" in m.files else {}

    def predict_proba(self, f):
        return softmax(self.net.logits(f))


def load_policy(path):
    m = np.load(path)
    kind = str(m["kind"])
    if kind == "knn":
        return KNNPolicy(m["X"], m["y"], m["w"], int(m["k"]), m["scale"], json.loads(str(m["info"])))
    if kind == "mlp":
        return MLPPolicy(m)
    raise ValueError(f"unknown policy kind {kind!r}")


class ActionSmoother:
    """Averages probabilities over 2 ticks and only switches the shown action after the new one
    wins `confirm` ticks in a row, so the instruction doesn't flicker."""

    def __init__(self, confirm=2):
        self.confirm = confirm
        self.p = None
        self.cur = AIDX["straight"]
        self.cand, self.cnt = None, 0

    def update(self, p):
        p = np.asarray(p, float)
        self.p = p if self.p is None else 0.5 * self.p + 0.5 * p
        a = int(np.argmax(self.p))
        if a == self.cur:
            self.cand, self.cnt = None, 0
        else:
            self.cnt = self.cnt + 1 if a == self.cand else 1
            self.cand = a
            if self.cnt >= self.confirm:
                self.cur, self.cand, self.cnt = a, None, 0
        return self.cur


# =========================================================================================
# Training (kNN, numpy only, so it can run on the board) + leave-one-walk-out evaluation
# =========================================================================================
def gather(store, finder, cfg, wids):
    return {wid: process_walk(store, finder, cfg, wid) for wid in wids}


def simulate(policy, walk):
    """Run the policy over a processed walk like it would run live. Returns shown actions."""
    sm = ActionSmoother()
    out = np.zeros(len(walk["ticks"]), int)
    for i, k in enumerate(walk["ticks"]):
        out[i] = sm.update(policy.predict_proba(k["feats"])) if not k["calib"] else AIDX["straight"]
    return out


def score(pred, walk):
    """Frame accuracy + maneuver hit/miss/false-alarm counts for one walk."""
    y, valid = walk["y"], walk["valid"]
    d = np.array([k["dist"] for k in walk["ticks"]])
    acc = float((pred[valid] == y[valid]).mean()) if valid.any() else float("nan")
    hits = misses = 0
    missed = []
    for s in walk["segments"]:
        if s["action"] == "straight":
            continue
        if s["action"] == "arrived":
            lo, hi = s["d0"] - ARRIVE_LEAD_M - 2.0, 1e9
        else:
            lo, hi = s["d0"] - LEAD_M - 2.0, s["d1"] + AFTER_M + 3.0
        m = (d >= lo) & (d <= hi) & valid
        if np.any(pred[m] == AIDX[s["action"]]):
            hits += 1
        else:
            misses += 1
            missed.append(f"{s['action']}@{s['d0']:.0f}m")
    # false alarms: runs of a predicted maneuver that never overlap a true label of that action
    false = 0
    fl = []
    i = 0
    while i < len(pred):
        j = i
        while j + 1 < len(pred) and pred[j + 1] == pred[i]:
            j += 1
        if pred[i] != AIDX["straight"] and not np.any(y[i:j + 1] == pred[i]):
            false += 1
            fl.append(f"{ACTIONS[pred[i]]}@{d[i]:.0f}m")
        i = j + 1
    return {"acc": acc, "hits": hits, "misses": misses, "false": false,
            "missed": missed, "false_at": fl}


def fit_knn(walks, k=DEFAULT_K):
    rows = [(w["X"][w["valid"]], w["y"][w["valid"]], w["w"][w["valid"]]) for w in walks]
    X = np.concatenate([r[0] for r in rows])
    y = np.concatenate([r[1] for r in rows])
    wt = np.concatenate([r[2] for r in rows])
    return KNNPolicy(X, y, wt, k)


def evaluate_lowo(walks, fit, extra=()):
    """Leave-one-walk-out: train on all but one walk (+ `extra`, e.g. reversed walks of the
    opposite route, which are never held out), test on the held-out walk."""
    lines, tot = [], {"hits": 0, "misses": 0, "false": 0}
    accs = []
    ids = list(walks)
    if len(ids) < 2 and not extra:
        return "Leave-one-walk-out needs >= 2 walks.", None
    for wid in ids:
        pol = fit([walks[j] for j in ids if j != wid] + list(extra))
        s = score(simulate(pol, walks[wid]), walks[wid])
        accs.append(s["acc"])
        for kk in tot:
            tot[kk] += s[kk]
        m = walks[wid]["meta"]
        detail = ""
        if s["missed"] or s["false_at"]:
            detail = "   [" + ", ".join(["missed " + x for x in s["missed"]] +
                                         ["false " + x for x in s["false_at"]]) + "]"
        lines.append(f"  walk {wid:3d} ({m['user']}, {m['mode']:6s}) frame acc {s['acc']:.2f}  "
                     f"maneuvers hit {s['hits']} missed {s['misses']}  false alarms {s['false']}"
                     + detail)
    summ = (f"LOWO mean frame acc {np.nanmean(accs):.2f}; maneuvers hit {tot['hits']}/"
            f"{tot['hits'] + tot['misses']}; false alarms {tot['false']}")
    return "\n".join(lines + [summ]), float(np.nanmean(accs))


def describe(wid, w, log):
    n_ev = sum(s["action"] != "arrived" or s["src"] != "auto" for s in w["segments"])
    n_snap = sum(bool(e.get("snapped")) for e in w["events"])
    dist = w["ticks"][-1]["dist"] if w["ticks"] else 0
    segs = ", ".join(f"{s['action']} {s['d0']:.0f}" + (f"-{s['d1']:.0f}" if s["d1"] - s["d0"] >= 1 else "")
                     for s in w["segments"])
    log(f"  walk {wid:3d}{' (reversed)' if w['meta'].get('reversed') else ''}: {w['meta']['user']:6s} "
        f"{w['meta']['mode']:6s} {dist:5.1f} m, {len(w['turns'])} turns seen, {n_ev} labels "
        f"({n_snap} snapped): {segs}")


def collect_training(store, finder, cfg, route, log=print):
    """Forward walks of `route` + reversed walks of the opposite route. Unlabeled walks are
    skipped with a warning (they would teach 'straight' everywhere)."""
    fwd, rev = {}, {}
    all_routes = sorted({s["route"] for s in store.summaries()} | set(cfg.get("routes", [])))
    for wid in store.training_ids(route):
        w = process_walk(store, finder, cfg, wid)
        if has_labels(w):
            fwd[wid] = w
        else:
            log(f"  SKIPPED walk {wid} ({w['meta']['user']}): no event taps - label it in Review")
    if USE_REVERSED:
        for r in reverse_routes(route, all_routes, cfg):
            for wid in store.training_ids(r):
                w = process_walk(store, finder, cfg, wid)
                if not has_labels(w):
                    log(f"  SKIPPED walk {wid} ({w['meta']['user']}, {r}): no event taps")
                    continue
                rw = reverse_walk(w)
                if rw is not None:
                    rev[wid] = rw
    return fwd, rev


def train_route(store, finder, cfg, route, out_path, k=DEFAULT_K, force=False, log=print):
    n_total = len(store.training_ids())
    if n_total > MAX_WALKS and not force:
        raise ValueError(f"{n_total} training walks in total > limit of {MAX_WALKS} "
                         f"(every Demo/DAgger session is one walk). Exclude some in the Review tab.")
    walks, rev = collect_training(store, finder, cfg, route, log)
    if not walks and not rev:
        raise ValueError(f"No labeled demo/DAgger walks for route {route!r}")
    users = sorted({w["meta"]["user"] for w in list(walks.values()) + list(rev.values())})
    log(f"Route {route!r}: walks {list(walks)}" +
        (f" + reversed walks {list(rev)} of the opposite route" if rev else "") +
        f", users {users}  ({n_total}/{MAX_WALKS} training walks used in total)")
    for wid, w in walks.items():
        describe(wid, w, log)
    for wid, w in rev.items():
        describe(wid, w, log)
    allw = list(walks.values()) + list(rev.values())
    counts = np.bincount(np.concatenate([w["y"][w["valid"]] for w in allw]), minlength=NA)
    log("  label counts: " + ", ".join(f"{a}={c}" for a, c in zip(ACTIONS, counts)))
    report, acc = evaluate_lowo(walks, lambda ws: fit_knn(ws, k), extra=list(rev.values()))
    log(report)
    pol = fit_knn(allw, k)
    pol.info = {"route": route, "kind": "knn", "walks": list(walks), "reversed_walks": list(rev),
                "users": users, "k": k, "features": FEATURE_NAMES,
                "lowo_acc": None if acc is None else round(acc, 3)}
    pol.save(out_path)
    log(f"Saved {out_path}")
    return pol, report
