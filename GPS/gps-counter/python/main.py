"""Campus navigator - Linux side (UNO Q).

Everything is driven from the mobile web page (assets/index.html):

  Walk tab
    Demo    you walk the route and tap events (Left / Right / Stairs / Arrived) as they happen
    DAgger  the navigator gives instructions; tap the correct action whenever it's wrong
    Test    the navigator gives instructions; nothing is used for training (evaluation)
  Review tab   fix the events of any walk before training (move, relabel, delete, add, exclude)
  Setup tab    users (step length), models, Train button (kNN runs right here on the board)

Every walk is saved raw (data/walk_NNN_imu.csv) and re-processed from scratch when training,
so you can change odometry/feature code later without re-walking.

Models (python/models/):
  step_<user>.npz     each partner's trained step counter (model.npz from unoQ_step_counter)
  stairs_<user>.npz   optional stairs classifier
  nav_<route>.npz     the navigator policy, written by the Train button or training/train_nav.py
"""
from arduino.app_utils import *
from arduino.app_bricks.web_ui import WebUI
import os
import threading
import time
import numpy as np

import nav_core as nc

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
MODELS_DIR = os.path.join(HERE, "models")
LEGACY_STEP_MODEL = os.path.join(HERE, "model.npz")   # step counter dropped in as-is
os.makedirs(MODELS_DIR, exist_ok=True)

lock = threading.RLock()
store = nc.WalkStore(DATA_DIR)
finder = nc.ModelFinder([MODELS_DIR], LEGACY_STEP_MODEL)


def policy_path(route):
    return os.path.join(MODELS_DIR, f"nav_{nc.slug(route)}.npz")


def load_policy(route):
    p = policy_path(route)
    if not route or not os.path.exists(p):
        return None
    try:
        return nc.load_policy(p)
    except Exception as e:  # noqa: BLE001 - report anything to the page
        print(f"Failed to load {p}: {e}")
        return None


class Controller:
    def __init__(self):
        self.cfg = nc.load_config(DATA_DIR)
        self.mode = "demo"
        self.route = self.cfg["routes"][0] if self.cfg["routes"] else None
        self.user = next(iter(self.cfg["users"]), None)
        self.recording = False
        self.meta = None
        self.imu_f = self.pol_f = None
        self.odo = None
        self.policy = load_policy(self.route)
        self.smoother = None
        self.last_t = 0
        self.started_at = None
        self.last_tick = None
        self.out_ticks = []        # queued for the page
        self.training = False

    # ---- settings -----------------------------------------------------------------------
    def set_mode(self, mode):
        with lock:
            if self.recording:
                return "Stop the walk first"
            if mode not in ("demo", "dagger", "test"):
                return "Unknown mode"
            self.mode = mode

    def set_route(self, route):
        route = (route or "").strip()
        with lock:
            if self.recording:
                return "Stop the walk first"
            if not route:
                return "Empty route name"
            if route not in self.cfg["routes"]:
                self.cfg["routes"].append(route)
                nc.save_config(DATA_DIR, self.cfg)
            self.route = route
            self.policy = load_policy(route)

    def set_user(self, user, step_len_m=None):
        user = (user or "").strip()
        with lock:
            if not user:
                return "Empty user name"
            if self.recording and user != self.user:
                return "Stop the walk first"
            u = self.cfg["users"].setdefault(user, {"step_len_m": nc.DEFAULT_STEP_LEN_M})
            if step_len_m is not None:
                try:
                    v = float(step_len_m)
                except (TypeError, ValueError):
                    return "Step length must be a number"
                if not 0.3 <= v <= 1.5:
                    return "Step length should be 0.3-1.5 m"
                u["step_len_m"] = v
            nc.save_config(DATA_DIR, self.cfg)
            self.user = user

    # ---- walk ---------------------------------------------------------------------------
    def start(self):
        with lock:
            if self.recording:
                return None
            if not self.route or not self.user:
                return "Pick a route and a user first"
            if self.mode in ("dagger", "test"):
                self.policy = load_policy(self.route)
                if self.policy is None:
                    return f"No trained navigator for '{self.route}' yet - record demos and Train"
            if self.mode in nc.TRAIN_MODES:
                n = len(store.training_ids())
                if n >= nc.MAX_WALKS:
                    return (f"Already {n} training walks in total (limit {nc.MAX_WALKS}). "
                            f"Exclude one in Review, or use Test mode.")
            wid = store.next_id()
            self.meta = {"id": wid, "route": self.route, "user": self.user, "mode": self.mode,
                         "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                         "step_len_m": nc.step_len(self.cfg, self.user),
                         "step_model": getattr(finder.step(self.user), "path", None),
                         "policy": self.policy.info if (self.policy and self.mode != "demo") else None,
                         "events_raw": [], "events": None, "excluded": False}
            store.save(self.meta)
            self.imu_f = open(store.path(wid, "_imu.csv"), "w")
            self.imu_f.write("t_ms,ax,ay,az,gx,gy,gz\n")
            if self.mode != "demo":
                self.pol_f = open(store.path(wid, "_policy.csv"), "w")
                self.pol_f.write("t_ms,raw,shown," + ",".join(f"p_{a}" for a in nc.ACTIONS) + "\n")
            self.odo = finder.odometry(self.cfg, self.user)
            self.smoother = nc.ActionSmoother()
            self.last_tick = None
            self.started_at = time.time()
            self.recording = True
            print(f"Walk {wid} started: {self.meta}")

    def stop(self):
        with lock:
            if not self.recording:
                return None
            self.recording = False
            for f in (self.imu_f, self.pol_f):
                if f:
                    f.close()
            self.imu_f = self.pol_f = None
            self.meta["duration_s"] = round(time.time() - self.started_at, 1)
            if self.last_tick:
                self.meta["dist_m"] = self.last_tick["dist"]
                self.meta["steps"] = self.last_tick["steps"]
            if self.odo is not None:
                self.meta["calib_motion_dps"] = self.odo.calib_motion
            store.save(self.meta)
            print(f"Walk {self.meta['id']} stopped: {len(self.meta['events_raw'])} events")

    def label(self, action, t=None):
        """A tap on an action button (or a physical button)."""
        if action not in nc.AIDX:
            return "Unknown action"
        with lock:
            if not self.recording:
                return "Start a walk first"
            src = {"demo": "tap", "dagger": "correction", "test": "note"}[self.mode]
            ev = {"t": int(t if t is not None else self.last_t), "action": action, "src": src}
            if self.last_tick:
                ev["dist"] = self.last_tick["dist"]
            self.meta["events_raw"].append(ev)
            store.save(self.meta)      # never lose labels to a crash or dead battery
            self.out_ticks.append({"event": ev})

    # ---- data from the MCU --------------------------------------------------------------
    def on_imu(self, t, raw):
        with lock:
            self.last_t = t
            if not self.recording:
                return
            self.imu_f.write(f"{t}," + ",".join(str(v) for v in raw) + "\n")
            tick = self.odo.push(t, nc.raw_to_phys(raw))
            if tick is None:
                return
            out = {k: tick[k] for k in ("t", "calib", "steps", "dist", "heading", "x", "y", "rate")}
            if "turn" in tick:
                out["turn"] = tick["turn"]["dir"]
            if not self.odo.calibrated:
                out["calib_wait"] = round(self.odo.n / nc.FS, 1)     # seconds waiting for stillness
            if self.mode != "demo" and self.policy is not None and not tick["calib"]:
                p = self.policy.predict_proba(tick["feats"])
                shown = self.smoother.update(p)
                out["action"] = nc.ACTIONS[shown]
                out["probs"] = [round(float(v), 3) for v in p]
                # Turns on this route come in quick succession ("left" stays up across two
                # turns): re-announce when a turn finishes and a maneuver is still pending.
                if "turn" in tick and out["action"] in ("left", "right", "stairs"):
                    out["again"] = True
                self.pol_f.write(f"{t},{int(np.argmax(p))},{shown}," +
                                 ",".join(f"{v:.3f}" for v in p) + "\n")
            self.last_tick = tick
            self.out_ticks.append(out)

    # ---- periodic -----------------------------------------------------------------------
    def take_ticks(self):
        with lock:
            out, self.out_ticks = self.out_ticks, []
            return out

    def flush(self):
        with lock:
            for f in (self.imu_f, self.pol_f):
                if f:
                    f.flush()

    def status(self):
        walks = store.summaries()
        with lock:
            counts = {}
            for w in walks:
                if w["mode"] in nc.TRAIN_MODES and not w["excluded"]:
                    counts[w["route"]] = counts.get(w["route"], 0) + 1
            users = {u: {"step_len_m": v.get("step_len_m", nc.DEFAULT_STEP_LEN_M),
                         "step_model": os.path.basename(getattr(finder.step(u), "path", "") or "")
                         or None,
                         "stairs_model": bool(finder.stairs(u))}
                     for u, v in self.cfg["users"].items()}
            policies = {}
            for r in self.cfg["routes"]:
                p = policy_path(r)
                if os.path.exists(p):
                    policies[r] = {"updated": time.strftime("%m-%d %H:%M",
                                                            time.localtime(os.path.getmtime(p)))}
            return {"mode": self.mode, "route": self.route, "user": self.user,
                    "recording": self.recording,
                    "walk": self.meta["id"] if (self.meta and self.recording) else None,
                    "elapsed": round(time.time() - self.started_at, 1) if self.recording else 0,
                    "n_events": len(self.meta["events_raw"]) if (self.meta and self.recording) else 0,
                    "routes": self.cfg["routes"], "users": users, "train_counts": counts,
                    "train_total": sum(counts.values()),
                    "policies": policies, "policy_loaded": self.policy is not None,
                    "max_walks": nc.MAX_WALKS, "actions": nc.ACTIONS,
                    "training": self.training}


ctrl = Controller()


# ---- MCU -> Python ----------------------------------------------------------------------
def imu(t: int, ax: int, ay: int, az: int, gx: int, gy: int, gz: int):
    ctrl.on_imu(t, (ax, ay, az, gx, gy, gz))


def step(t: int, foot: int):
    # Optional physical buttons from the step-counter sketch: D2 -> "left", D3 -> "right".
    ctrl.label("left" if int(foot) == 0 else "right", t)


def status(code: int):
    msgs = {0: "MPU OK", 1: "MPU init FAILED - check wiring", 2: "MPU read error"}
    print("MCU status:", msgs.get(code, code))


Bridge.provide("imu", imu)
Bridge.provide("step", step)
Bridge.provide("status", status)

# ---- Web page -> Python -----------------------------------------------------------------
ui = WebUI()


def notice(text):
    ui.send_message("notice", {"text": text})


def walk_payload(wid):
    """Everything the Review tab needs to draw and edit one walk."""
    w = nc.process_walk(store, finder, ctrl.cfg, wid)
    ticks = w["ticks"]
    tick_t = np.array([k["t"] for k in ticks]) if ticks else np.zeros(0)
    payload = {
        "meta": {k: v for k, v in w["meta"].items() if k not in ("events_raw", "events")},
        "reviewed": w["meta"].get("events") is not None,
        "ticks": [[k["t"], k["dist"], k["heading"], k["x"], k["y"], int(k["calib"])] for k in ticks],
        "turns": w["turns"],
        "events": [{k: e[k] for k in ("t", "t_tap", "action", "src", "dist", "snapped", "t_end",
                                       "nosnap") if k in e} for e in w["events"]],
        "raw_events": w["meta"].get("events_raw", []),
        "labels": w["y"].tolist(),
        "weights": w["w"].round(2).tolist(),
    }
    log = store.policy_log(wid)
    if log is not None and len(ticks):
        lt, _, shown = log
        idx = np.clip(np.searchsorted(lt, tick_t), 0, len(lt) - 1)
        payload["said"] = [int(shown[i]) if abs(lt[i] - tt) < 1000 else 0
                           for i, tt in zip(idx, tick_t)]
    pol = load_policy(w["meta"]["route"])
    if pol is not None and len(ticks):
        payload["pred"] = nc.simulate(pol, w).tolist()
        payload["pred_in_training"] = wid in (pol.info.get("walks") or [])
    return payload


def run_bg(fn):
    def wrap():
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            notice(f"Error: {e}")
    threading.Thread(target=wrap, daemon=True).start()


def do_train(route, force):
    if ctrl.training:
        notice("Already training")
        return
    ctrl.training = True
    lines = []
    try:
        nc.train_route(store, finder, ctrl.cfg, route, policy_path(route), force=force,
                       log=lines.append)
        if route == ctrl.route:
            with lock:
                ctrl.policy = load_policy(route)
        ui.send_message("train_result", {"route": route, "ok": True, "report": "\n".join(lines)})
    except Exception as e:  # noqa: BLE001
        ui.send_message("train_result", {"route": route, "ok": False,
                                         "report": "\n".join(lines + [f"FAILED: {e}"])})
    finally:
        ctrl.training = False
        ui.send_message("status", ctrl.status())


def save_review(data):
    wid = int(data["id"])
    meta = store.load(wid)
    if ctrl.recording and ctrl.meta and ctrl.meta["id"] == wid:
        notice("Can't edit the walk that's recording")
        return
    if "excluded" in data:
        meta["excluded"] = bool(data["excluded"])
    if data.get("reset"):
        meta["events"] = None
    elif "events" in data:
        evs = []
        for e in data["events"]:
            if e.get("action") not in nc.AIDX:
                continue
            ev = {"t": int(e["t"]), "t_tap": int(e.get("t_tap", e["t"])), "action": e["action"],
                  "src": str(e.get("src", "edit"))}
            if e.get("nosnap"):
                ev["nosnap"] = True
            evs.append(ev)
        meta["events"] = sorted(evs, key=lambda e: e["t"])
    store.save(meta)
    ui.send_message("walk", walk_payload(wid))


def on_control(client_id, data):
    if not isinstance(data, dict):
        return
    a = data.get("action")
    err = None
    if a == "start":
        err = ctrl.start()
    elif a == "stop":
        err = ctrl.stop()
    elif a == "set_mode":
        err = ctrl.set_mode(data.get("mode"))
    elif a == "set_route":
        err = ctrl.set_route(data.get("route"))
    elif a == "set_user":
        err = ctrl.set_user(data.get("user"), data.get("step_len_m"))
    elif a == "label":
        err = ctrl.label(data.get("label"))
    elif a == "list_walks":
        ui.send_message("walks", {"walks": store.summaries()})
    elif a == "get_walk":
        run_bg(lambda: ui.send_message("walk", walk_payload(int(data["id"]))))
    elif a == "save_walk":
        run_bg(lambda: save_review(data))
    elif a == "train":
        route = data.get("route") or ctrl.route
        run_bg(lambda: do_train(route, bool(data.get("force"))))
    if err:
        notice(err)
    ui.send_message("status", ctrl.status())


ui.on_message("control", on_control)

# ---- main loop: navigation ticks at 10 Hz, status + flush at 1 Hz -----------------------
_n = 0


def loop():
    global _n
    time.sleep(0.1)
    ticks = ctrl.take_ticks()
    if ticks:
        ui.send_message("nav", {"ticks": ticks})
    _n += 1
    if _n % 10 == 0:
        ctrl.flush()
        ui.send_message("status", ctrl.status())


App.run(user_loop=loop)
