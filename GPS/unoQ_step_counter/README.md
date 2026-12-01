# Uno Q Step Counter

Counts left and right steps with an MPU-6050 accelerometer/gyroscope strapped to one calf, running a small neural network on an Arduino Uno Q. On a 200-step test walk it predicted 99.7 steps per foot against 100 actual (about 0.3% error).

## How it works

The Uno Q's microcontroller samples 6 channels of motion data (3-axis acceleration and 3-axis angular velocity) at 50 Hz and sends them to the board's Linux side, which serves a web page with live graphs and controls. To collect training data you walk while pressing A or D (or tapping on a phone) for every left or right step. Each press is timestamped on the same clock as the sensor data, and each Start/Stop is saved as a session. Because presses are imperfect labels, training corrects them in three ways: it estimates your average press timing relative to heel strike (in either direction), snaps strapped-leg presses onto the actual impact peaks, and treats every step's time as slightly uncertain, so steps near a window edge get soft labels split between two possible counts.

The network is a fully connected MLP. Its input is a 2.5 s window (125 samples × 6 channels = 750 normalized values), followed by hidden layers of 128 and 64 ReLU units with dropout, and 10 outputs split into two softmax heads giving the probability of 0–4 steps for each foot. It is trained with Adam and a soft-label cross-entropy loss, keeping the checkpoint with the lowest validation loss. On the board, the weights run in plain numpy on consecutive non-overlapping windows, and the expected step count from each window is added to a running total.

## Repository layout

```
app/                    Arduino App Lab app (runs on the Uno Q)
  sketch/sketch.ino     MCU: IMU sampling, buttons, timestamps
  python/main.py        Linux: recording, live inference, web backend
  assets/index.html     Web page: controls, live graphs, step labeling
training/
  train.py              Laptop training script -> model.npz
  requirements.txt
```

## Hardware

- Arduino Uno Q
- MPU-6050 / MPU-6500 breakout (e.g. GY-521)
- Wiring: SDA → SDA, SCL → SCL, GND → GND, AD0 → GND. VCC → 3.3V, or 5V if the breakout has an onboard regulator. Alternatively use the Qwiic connector and set `#define IMU_WIRE Wire1` in the sketch.
- Physical buttons are optional (D2 = left, D3 = right, to GND).

## Setup

1. Create an app in Arduino App Lab and add the **WebUI** brick (this generates `app.yaml`).
2. Copy the contents of `app/` into the app folder on the board (`~/ArduinoApps/<app>/`).
3. On the laptop: `pip install -r training/requirements.txt`.
4. In `training/train.py`, set `STRAPPED_FOOT` (0 = sensor on left calf, 1 = right).

## Workflow

Commands use `<board>` for the board's hostname or IP and `<app>` for the app folder name.

**Run the app** (over SSH, or with the App Lab GUI):
```bash
arduino-app-cli app start ~/ArduinoApps/<app>
arduino-app-cli app logs ~/ArduinoApps/<app> --all   # should show "MPU OK"
arduino-app-cli app stop ~/ArduinoApps/<app>
```
Open `http://<board>.local:7000` (or `http://<board-IP>:7000`). If the network blocks it, tunnel: `ssh -L 7000:localhost:7000 arduino@<board>.local`, then open `http://localhost:7000`.

**Record:** choose Record mode, press Start, walk while tapping A/D (or the tap zones) for every step, then press Stop. Keep sessions to 3–5 minutes and vary speed, turns, stairs and standing.

**Train** (on the laptop):
```bash
scp -r arduino@<board>.local:~/ArduinoApps/<app>/python/data ./data
python training/train.py ./data
scp model.npz arduino@<board>.local:~/ArduinoApps/<app>/python/
```
Then restart the app, which only loads `model.npz` at startup.

**Count:** choose Count mode, press Start, and walk. The page shows each window's prediction overlaid on the sensor graphs, a running predicted-vs-tapped total, and the model's probabilities for the most recent window. Tapping during Count mode is optional and only used for comparison.

## Notes

- Sample rate (50 Hz), window length and sensor scales must match between `sketch.ino`, `main.py` and `train.py`.
- Validation uses the last 20% of each session, so keep one extra session out of training entirely and use Count mode to measure real accuracy.
