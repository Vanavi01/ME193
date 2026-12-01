# Campus Navigator (Uno Q, no GPS / Wi-Fi positioning)

A behavior-cloned navigator built on top of the [Uno Q step counter](https://github.com/LeiaHannes/unoQ_step_counter).
You walk a route a few times while tapping what the navigator *should* say ("turn left", "stairs",
"arrived"). It learns to give those instructions from dead-reckoned odometry. You then improve it
with DAgger corrections, using no more than 10 walks in total.

## How it works

```
IMU 50 Hz ──► Odometry (nav_core.Odometry, runs identically live and offline)
               • trained step counter on overlapping windows → step rate → distance (× step length)
               • gyro projected on gravity ("up") → heading; turn detector; standing-still bias fix
               ▼  one tick every 0.5 s
             features: dist, dist since last turn, total left/right degrees turned, heading (cos/sin),
                       recent heading change, mid-turn flag, cadence, gait intensity, P(stairs)
               ▼
             policy (kNN by default, optional MLP) ──► straight / left / right / stairs / arrived
               ▼
             smoother (no flicker) ──► phone: big arrow, speech, vibration
```

The course hints map onto the design like this:

| Hint | What the framework does |
|---|---|
| Build on the step counter, not raw IMU | The policy never sees raw IMU. It sees ~11 odometry features built from your step counter and the gyro. |
| UI for training, navigation, DAgger | A mobile web page served by the board with three tabs: **Walk** (Demo / DAgger / Test), **Review** and **Setup**. |
| Labeling during a demo is hard | You only tap **sparse events** at the moment they happen. Left/right taps are **snapped** to the turn the gyro measured (±6 s), and each event is expanded into a dense label ("announce from 4 m before until the turn ends"). In DAgger walks, measured turns you didn't tap are proposed automatically, and "arrived" defaults to where you pressed Stop. |
| Correct data before training | The **Review** tab shows each walk as a heading timeline plus a dead-reckoned map. You can move, relabel, delete or add events, or exclude a whole walk, and see the resulting labels, what the navigator said, and what the current model predicts. |
| Train on both partners | Each walker has their own step model (`step_<name>.npz`) and step length. Distances are in meters, so both partners' walks go into one policy. |

**Why kNN instead of a neural net?** With 10 walks of a few hundred ticks each, a weighted k-NN
over hand-scaled features is hard to overfit badly and trains in under a second on the board. DAgger
aggregation is just adding the new rows. An MLP option is included (`--model mlp`) so you can compare.

## Layout

```
app/                       Arduino App Lab app (copy to ~/ArduinoApps/<app>/ on the board)
  sketch/sketch.ino        unchanged from the step counter (50 Hz IMU over the Bridge)
  python/main.py           board: recording, live navigation, DAgger, review + train handlers
  python/nav_core.py       SHARED: odometry, features, labeling, kNN/MLP policy, training, eval
  python/models/           step_<walker>.npz, [stairs_<walker>.npz], nav_<route>.npz
  python/data/             walk_NNN_imu.csv (raw), walk_NNN.json (meta + events), walk_NNN_policy.csv
  assets/index.html        mobile web UI
training/train_nav.py      same training on the laptop (+ MLP option)
tools/simulate_walks.py    synthetic walks in the same format, to test without hardware
```

## Setup

1. Make a new App Lab app with the **WebUI** brick and copy `app/` into it.
2. Copy each partner's trained step counter to `python/models/step_<name>.npz`, using the
   `model.npz` from the step-counter repo. A plain `python/model.npz` also works as a shared fallback.
   With no model at all, a simple impact-peak detector is used instead, which is fine for testing.
3. Strap the IMU on the same way you did for the step counter. The step counter only works with
   the placement it was trained on.
4. Start the app and open `http://<board>.local:7000` on your phone (or tunnel it, as in the step-counter README).
5. **Setup tab:** add both walkers and set their step length. To measure it, walk 20 normal steps,
   measure the distance and divide by 20.

## Workflow for one route (≤ 10 training walks)

Suggested budget (10 total): **4 demos (2 each) → Train → 2–4 DAgger walks → Train → Test walks**.

1. **Walk tab → Demo.** Pick the route and walker. Stand at the start facing the same direction
   every time, press **Start** and **stand still until the arrow appears** (gyro calibration waits for 1 s of stillness). Walk normally and tap
   **Left / Right** as you turn, **Stairs** as you reach stairs, and **Arrived** at the door, then
   press Stop. Being a second or two late is fine. Arrow keys / S / Enter work on a laptop, and the
   physical D2/D3 buttons are Left/Right.
2. **Review tab.** Open each walk. Check that the dashed tap lines snapped onto the shaded turns
   (detected turns), fix any stray taps, then press **Save**. Saving accepts the events and
   recomputes the label band.
3. **Setup → Train.** Read the leave-one-walk-out report: per-walk frame accuracy, maneuvers
   announced vs. missed, and false alarms. Another walk is only worth spending if that report says
   it would help.
4. **Walk tab → DAgger.** The navigator now talks (turn on *speak*). Follow it, and **tap the correct
   action whenever it's wrong**: Left/Right/Stairs at the moment it should have said that, Straight
   when it announces something that isn't there. Corrections are weighted 3×. Review the walk (turns you
   made are auto-proposed), then Train again.
5. **Walk tab → Test** to measure it on fresh walks. Test walks are saved and viewable in Review, but
   they are never used for training and don't count toward the 10.

**Walk limit: 10 in total.** Every Demo or DAgger recording (one Start→Stop, however many steps)
is one walk. The count covers both partners and all routes. The board refuses to start an 11th one,
and training refuses more than 10. Excluding a walk in Review frees up a slot. Test walks (no
corrections, never trained on) don't count. If your instructor counts them too, add `"test"` to
`TRAIN_MODES` in `nav_core.py`.

## Training on the laptop instead

```bash
scp -r arduino@<board>.local:~/ArduinoApps/<app>/python/{data,models} .
pip install -r training/requirements.txt
python training/train_nav.py --data data --models models                # kNN, all routes
python training/train_nav.py --data data --models models --model mlp    # compare an MLP
scp models/nav_*.npz arduino@<board>.local:~/ArduinoApps/<app>/python/models/
```
The policy is reloaded automatically when you pick the route or start a DAgger/Test walk. Walks
are stored raw and replayed at training time, so you can change odometry or feature code in
`nav_core.py` and retrain without walking again.

## Test without hardware

```bash
python tools/simulate_walks.py --out sim_data          # 4 demos, 2 DAgger, 1 test, 2 walkers
python training/train_nav.py --data sim_data --models sim_models
```
On the simulated route (3 turns + stairs), leave-one-walk-out catches 30 of 31 maneuvers with 0
false alarms. The one miss is a deliberately bogus tap that the Review tab is there to remove.

## Knobs (all in `app/python/nav_core.py`)

| Setting | Default | What it does |
|---|---|---|
| `FEATURES` scales | see file | the kNN distance. Lower a scale to make that feature matter more |
| `LEAD_M`, `AFTER_M` | 4 m, 1 m | how early an instruction is announced, and how long it stays up |
| `SNAP_S`, `SNAP_TURNS` | 6 s, on | how far a left/right tap may be moved onto a measured turn |
| `TURN_MIN_DEG`, `TURN_ONSET_DEG` | 45°, 15° | turn detector |
| `HEADING_SIGN` | +1 | flip if left turns show as negative heading in Review |
| `W_CORR` | 3 | weight of ticks near a DAgger correction |
| `AUTO_TURN_MODES`, `AUTO_ARRIVED` | dagger, on | automatic event proposals |
| `MAX_WALKS` | 10 | assignment limit |

## Ideas / TODO for your team

- **Stairs classifier (optional):** train a 2-class MLP on step-counter-style windows and save it as
  `models/stairs_<walker>.npz` (same `.npz` layout as the step counter, 2 outputs). Its probability
  becomes the `stairs` feature automatically.
- **Heading drift:** the MPU-6050 has no magnetometer. If long routes drift, rely more on
  `dist_since_turn` / turn counts and less on `cos_h`/`sin_h` (raise their scales).
- **Multiple destinations:** each route is its own policy. A route-picker on the phone already exists.
- **Report material:** the Review tab's label / said / model bands are useful plots for your write-up.

## Lessons from the first real walks (classroom ↔ nolop)

- **Reverse-direction walks are reused.** A walk of `B -> A` played backwards in time becomes
  training data for `A -> B`: distances count from the other end, left/right swap, and the start
  becomes "arrived". A navigator trained *only* on reversed nolop→classroom walks still navigated
  the real classroom→nolop walks (72–88% frame accuracy). Turn it off with `USE_REVERSED`.
- **Calibration waits for stillness.** Moving right after Start ruined the gyro bias in two
  walks, so the odometry now waits for 1 s of stillness (or uses the stillest moment before you
  start walking).
- **Calf-mounted heading drifts** −1 to −4° per step while walking. The turn detector was retuned
  (`GRAV_TAU_S=4`, `SEG_TAU_S=5`, `TURN_ONSET_DEG=25`, `TURN_MIN_DEG=40`), which raised matches
  from 19 to 22 of 24 tapped turns. Turn features use *total degrees turned*, so a double turn
  counts the same whether the gyro sees one 160° turn or two 80° turns.
- **Tapping style is supported:** repeated taps count once. In demos, Straight only ends a stairs
  flight. Walks with no taps are skipped in training (with a warning).
- **Truncated files** (power loss) are read up to the last complete line.
