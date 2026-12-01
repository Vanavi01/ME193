"""Step counter - Linux side (UNO Q).

Everything is driven from the web page (assets/index.html):
  Record mode: each Start..Stop becomes data/session_NNN_imu.csv + _steps.csv
  Count mode:  each Start..Stop runs model.npz and counts steps live

Train on the laptop with train.py and copy model.npz into this folder,
then restart the app to load it.

The IMU is always streamed to the page for graphing, recording or not.
"""
from arduino.app_utils import *
from arduino.app_bricks.web_ui import WebUI
from collections import deque
import glob
import os
import threading
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
MODEL_PATH = os.path.join(HERE, "model.npz")

ACC_SCALE = 4096.0   # LSB per g   (+/-8 g)
GYRO_SCALE = 65.5    # LSB per dps (+/-500 dps)
FS = 50
STREAM_MAX = 500

lock = threading.Lock()


class Model:
    def __init__(self, path):
        m = np.load(path)
        n_layers = int(m["n_layers"])
        self.W = [m[f"W{i}"] for i in range(n_layers)]
        self.b = [m[f"b{i}"] for i in range(n_layers)]
        self.mean, self.std = m["mean"], m["std"]
        self.win = int(m["win"])
        self.max_steps = int(m["max_steps"])
        self.info = {k: round(float(m[k]), 2) for k in
                     ("val_acc_l", "val_acc_r", "val_mae_l", "val_mae_r", "trained_at", "n_sessions")
                     if k in m.files}
        self.info.setdefault("trained_at", os.path.getmtime(path))
        self.reset()

    def reset(self):
        self.buf = deque(maxlen=self.win)
        self.tbuf = deque(maxlen=self.win)   # MCU timestamps of the samples in buf
        self.since_last = 0
        self.total = np.zeros(2)

    def forward(self, x):
        h = x
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = W @ h + b
            if i < len(self.W) - 1:
                h = np.maximum(h, 0.0)
        k = self.max_steps + 1
        probs = []
        for logits in (h[:k], h[k:]):
            e = np.exp(logits - logits.max())
            probs.append(e / e.sum())
        return probs

    def push(self, sample, t):
        """Add one sample. Returns a result dict each time a window completes."""
        self.buf.append(sample)
        self.tbuf.append(t)
        self.since_last += 1
        # Non-overlapping windows so each step is counted once.
        if len(self.buf) == self.win and self.since_last >= self.win:
            self.since_last = 0
            x = ((np.array(self.buf) - self.mean) / self.std).reshape(-1)
            pL, pR = self.forward(x)
            ks = np.arange(self.max_steps + 1)
            eL, eR = float(pL @ ks), float(pR @ ks)
            self.total += [eL, eR]   # expected value: smoother than argmax
            return {"t0": int(self.tbuf[0]), "t1": int(self.tbuf[-1]) + 20,
                    "pl": [round(float(p), 3) for p in pL],
                    "pr": [round(float(p), 3) for p in pR],
                    "el": round(eL, 2), "er": round(eR, 2)}
        return None


def load_model():
    global MODEL_ERROR
    if not os.path.exists(MODEL_PATH):
        MODEL_ERROR = f"No model.npz found at {MODEL_PATH}"
        print(MODEL_ERROR)
        return None
    try:
        model = Model(MODEL_PATH)
        MODEL_ERROR = None
        print(f"Loaded model from {MODEL_PATH}")
        return model
    except Exception as e:
        MODEL_ERROR = f"model.npz is there but failed to load: {e}"
        print(MODEL_ERROR)
        return None


_line_cache = {}


def sessions_summary():
    files = sorted(glob.glob(os.path.join(DATA_DIR, "session_*_imu.csv")))
    total = 0
    for f in files:
        size = os.path.getsize(f)
        cached = _line_cache.get(f)
        if cached is None or cached[0] != size:
            with open(f) as fh:
                cached = (size, max(0, sum(1 for _ in fh) - 1))
            _line_cache[f] = cached
        total += cached[1]
    return {"count": len(files), "minutes": round(total / FS / 60, 1)}


class Controller:
    def __init__(self):
        self.mode = "record"
        self.recording = False
        self.run_id = 0
        self.session = None
        self.started_at = None
        self.imu_f = self.step_f = None
        self.n_imu = 0
        self.n_steps = [0, 0]
        self.stream_imu = []
        self.stream_steps = []
        self.stream_preds = []
        self.model = load_model()

    # ---- controls (each returns an error message or None) -----------------
    def set_mode(self, mode):
        with lock:
            if self.recording:
                return "Stop before switching modes"
            if mode == "infer" and self.model is None:
                return MODEL_ERROR or "No model loaded"
            if mode in ("record", "infer"):
                self.mode = mode

    def start(self):
        with lock:
            if self.recording:
                return None
            self.n_imu = 0
            self.n_steps = [0, 0]
            if self.mode == "record":
                os.makedirs(DATA_DIR, exist_ok=True)
                n = 0   # numbered names: the board's clock may be wrong offline
                while os.path.exists(os.path.join(DATA_DIR, f"session_{n:03d}_imu.csv")):
                    n += 1
                self.session = f"session_{n:03d}"
                base = os.path.join(DATA_DIR, self.session)
                self.imu_f = open(base + "_imu.csv", "w")
                self.step_f = open(base + "_steps.csv", "w")
                self.imu_f.write("t_ms,ax,ay,az,gx,gy,gz\n")
                self.step_f.write("t_ms,foot\n")
                print(f"Recording to {base}_*.csv")
            else:
                self.model.reset()
                self.session = None
            self.run_id += 1
            self.started_at = time.time()
            self.recording = True

    def stop(self):
        with lock:
            if not self.recording:
                return None
            self.recording = False
            for f in (self.imu_f, self.step_f):
                if f:
                    f.close()
            self.imu_f = self.step_f = None
            print(f"Stopped: {self.n_imu} samples, L={self.n_steps[0]} R={self.n_steps[1]}")

    # ---- data from the MCU --------------------------------------------------
    def on_imu(self, t, raw):
        phys = [raw[0] / ACC_SCALE, raw[1] / ACC_SCALE, raw[2] / ACC_SCALE,
                raw[3] / GYRO_SCALE, raw[4] / GYRO_SCALE, raw[5] / GYRO_SCALE]
        with lock:
            self.stream_imu.append([t] + [round(v, 3) for v in phys])
            if len(self.stream_imu) > STREAM_MAX:
                del self.stream_imu[:-STREAM_MAX]
            if not self.recording:
                return
            self.n_imu += 1
            if self.mode == "record":
                self.imu_f.write(f"{t}," + ",".join(str(v) for v in raw) + "\n")
            else:
                res = self.model.push(np.array(phys, dtype=np.float32), t)
                if res is not None:
                    self.stream_preds.append(res)

    def on_step(self, t, foot):
        foot = int(foot)
        with lock:
            self.stream_steps.append([t, foot])
            if not self.recording:
                return   # shown on the graph but not saved
            self.n_steps[foot] += 1
            if self.mode == "record":
                self.step_f.write(f"{t},{foot}\n")

    # ---- periodic -----------------------------------------------------------
    def take_stream(self):
        with lock:
            out = {"imu": self.stream_imu, "steps": self.stream_steps, "preds": self.stream_preds}
            self.stream_imu, self.stream_steps, self.stream_preds = [], [], []
            return out

    def flush(self):
        with lock:
            for f in (self.imu_f, self.step_f):
                if f:
                    f.flush()

    def status(self):
        sessions = sessions_summary()   # file I/O outside the lock
        with lock:
            s = {"mode": self.mode, "recording": self.recording,
                 "run_id": self.run_id, "session": self.session, "samples": self.n_imu,
                 "left": self.n_steps[0], "right": self.n_steps[1],
                 "elapsed": round(time.time() - self.started_at, 1) if self.recording else 0,
                 "sessions": sessions,
                 "model": self.model.info if self.model is not None else None}
            if self.mode == "infer" and self.model is not None:
                s["pred_left"] = round(float(self.model.total[0]), 1)
                s["pred_right"] = round(float(self.model.total[1]), 1)
            return s


ctrl = Controller()


# ---- MCU -> Python ------------------------------------------------------
def imu(t: int, ax: int, ay: int, az: int, gx: int, gy: int, gz: int):
    ctrl.on_imu(t, (ax, ay, az, gx, gy, gz))


def step(t: int, foot: int):
    ctrl.on_step(t, foot)


def status(code: int):
    msgs = {0: "MPU OK", 1: "MPU init FAILED - check wiring", 2: "MPU read error"}
    print("MCU status:", msgs.get(code, code))


Bridge.provide("imu", imu)
Bridge.provide("step", step)
Bridge.provide("status", status)


# ---- Web page -> Python -------------------------------------------------
ui = WebUI()


def on_key_step(client_id, data):
    try:
        foot = int(data["foot"])
    except (KeyError, TypeError, ValueError):
        return
    if foot in (0, 1):
        # The MCU timestamps on arrival and sends it back as a normal "step".
        Bridge.notify("key_step", foot)


def on_control(client_id, data):
    if not isinstance(data, dict):
        return
    action = data.get("action")
    err = None
    if action == "start":
        err = ctrl.start()
    elif action == "stop":
        err = ctrl.stop()
    elif action == "set_mode":
        err = ctrl.set_mode(data.get("mode"))
    if err:
        ui.send_message("notice", {"text": err})
    ui.send_message("status", ctrl.status())


ui.on_message("key_step", on_key_step)
ui.on_message("control", on_control)


# ---- main loop: stream at 10 Hz, status + flush at 1 Hz -----------------
_tick = 0


def loop():
    global _tick
    time.sleep(0.1)
    data = ctrl.take_stream()
    if data["imu"] or data["steps"] or data["preds"]:
        ui.send_message("data", data)
    _tick += 1
    if _tick % 10 == 0:
        ctrl.flush()
        ui.send_message("status", ctrl.status())


App.run(user_loop=loop)
