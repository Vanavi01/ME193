# Campus Navigator: To-Do & Cheat Sheet

## Our data right now (classroom → nolop), as of 2026-11-23
The board's app is mirrored in `gps-counter/` (code, data and models). Upload the changed files
from there: `python/main.py`, `python/nav_core.py`, `python/train_nav.py`,
`python/models/nav_classroom_-_nolop.npz` and `assets/index.html`.
- **8 / 10 training walks used** (demos that aren't excluded): walks 0, 1, 2, 3, 4, 5, 9, 12.
- The classroom → nolop navigator trains on C→N walks 1, 4, 12, plus N→C walks 3, 5, 9 **played backwards**
  (same corridor, reversed direction). Leave-one-walk-out: 17/21 maneuvers, 0 false alarms.
- [ ] **Walk 0** ("red zone -> door", Leia) is a different route but still uses a slot → exclude it in Review to free the slot.
- [ ] **Walk 2** (Leia, C→N) has no taps, so training skips it while it still uses a slot. Either label it in Review
      (left ≈ 26 m, stairs ≈ 28–40 m, double left ≈ 41–46 m, left ≈ 54 m, stairs ≈ 55 m, arrived at the end)
      or exclude it.
- [ ] **Walk 5** (Victor, N→C) has no Stairs or Arrived taps. Add Stairs in Review (≈ 0.5 m and ≈ 17–27 m from nolop) and Save.
- [ ] Decide on the **first stairs** in C→N: walk 1 tapped it at 27.5 m, walks 4/12 at ≈ 34 m, and the N→C walks put it at ≈ 27–40 m.
      Agree on "tap Stairs at the FIRST step" and fix the others in Review.
- [ ] Walk 12's file was cut off ≈ 5 s early (board lost power or wasn't stopped cleanly). It's still usable.
- [ ] With 2 slots left (4 if you exclude walks 0 and 2), spend them on **DAgger** walks C→N, one each.

## Remember
- [ ] **10 walks TOTAL.** Every Demo or DAgger session (Start → Stop, any number of steps) = 1 walk, across both partners and all routes. Test walks don't count. The Walk tab shows `Training walks used: n / 10`.
- [ ] Plan the budget before walking: **4 demos (2 each) → train → up to 4 DAgger → train → Test walks**. That leaves 2 spare for a bad walk.
- [ ] A bad walk can be **excluded** in Review (frees its slot). Excluded walks don't count.
- [ ] **Strap the IMU exactly like for the step counter** (same leg, same orientation). The step model only works with that placement.
- [ ] **Stand still after Start until the arrow appears** (≥ 1 s of stillness is needed for gyro calibration; it waits for you). Walks 1 and 3 fidgeted. The new code recovers, but it's still better to stand still.
- [ ] **Start every walk at the same spot.** Walks of the reverse route (nolop → classroom) count as training data for classroom → nolop automatically (routes are matched by name: `A -> B` ↔ `B -> A`).
- [ ] Tap events **when they happen**: Left/Right as you turn, **Stairs at the first step and Straight at the last step** (that marks the flight), Arrived at the door. A little late is fine (turns snap to the gyro), and repeated taps count once. In demos, Straight only ends a stairs flight; elsewhere it's ignored.
- [ ] In DAgger, tap **only when the navigator is wrong** (Straight = "it announced something that isn't there").
- [ ] **Review and Save every walk before training.** Check that the dashed taps snapped onto the shaded turns, and delete stray taps.
- [ ] Both partners need: their own step model file and a measured step length (20 steps ÷ 20).
- [ ] If left turns show as right turns in Review: set `HEADING_SIGN = -1.0` in `app/python/nav_core.py`.
- [ ] Charge the board/battery and phone. Labels are saved on every tap, but a dead battery ends the walk (and still costs a slot).

## One-time setup
- [ ] In Arduino App Lab, create an app with the **WebUI** brick.
- [ ] Copy `campus_nav/app/*` into `~/ArduinoApps/<app>/` on the board.
- [ ] Copy each partner's step counter (`model.npz` from the step-counter repo):
      ```bash
      scp model.npz arduino@<board>.local:~/ArduinoApps/<app>/python/models/step_<name>.npz
      ```
- [ ] Start the app: `arduino-app-cli app start ~/ArduinoApps/<app>`. Logs should show "MPU OK" (`arduino-app-cli app logs ~/ArduinoApps/<app> --all`).
- [ ] Open `http://<board>.local:7000` on the phone. If it's blocked: `ssh -L 7000:localhost:7000 arduino@<board>.local`, then open `http://localhost:7000`.
- [ ] **Setup tab:** add both walkers and enter their step lengths. Check that each shows its `step_<name>.npz`, not "peak detector".
- [ ] **Walk tab:** "+ New route…", name it (e.g. *Halligan → Tisch*).

## How to run training

### Round 1: demos
1. [ ] Walk tab → **Demo**, pick route + walker → **Start** → stand still until the arrow appears → walk + tap → **Stop**. Do 4 walks: 2 each partner.
2. [ ] **Review** tab: open each walk, fix events, **Save**.
3. [ ] **Setup** tab → pick route → **Train**. Read the report:
   - `maneuvers hit X/Y`: should be close to Y/Y
   - `false alarms`: should be ~0
   - a walk with much lower accuracy than the others probably has bad labels. Fix it in Review, then train again (free; doesn't use a walk).

### Round 2: DAgger
4. [ ] Walk tab → **DAgger** → Start (enable *speak*) → follow the navigator, tap corrections when it's wrong → Stop.
5. [ ] Review the DAgger walk (turns you made are auto-proposed; delete any that aren't real maneuvers) → **Save**.
6. [ ] Setup → **Train** again. Repeat 4–6 while the report improves and walks remain.

### Evaluate
7. [ ] Walk tab → **Test** walks (free). Afterwards, in Review, compare the **said** band (what it told you) with the **label** band. Use this for your write-up.

### Alternative: train on the laptop
From the board mirror (fastest):
```bash
cd gps-counter/python
python train_nav.py --route "classroom -> nolop"          # uses ./data, ./models, ./model.npz
scp models/nav_classroom_-_nolop.npz arduino@<board>.local:~/ArduinoApps/<app>/python/models/
```
Or copy the data down first:
```bash
scp -r arduino@<board>.local:~/ArduinoApps/<app>/python/data   ./data
scp -r arduino@<board>.local:~/ArduinoApps/<app>/python/models ./models
pip install -r training/requirements.txt
python training/train_nav.py --data data --models models               # kNN (default)
python training/train_nav.py --data data --models models --model mlp   # compare a small MLP
scp models/nav_*.npz arduino@<board>.local:~/ArduinoApps/<app>/python/models/
```
No restart needed: the navigator reloads when you pick the route or start a DAgger/Test walk.

### Test everything without hardware
```bash
python tools/simulate_walks.py --out sim_data
python training/train_nav.py --data sim_data --models sim_models
```

## If something's off
| Symptom | Fix |
|---|---|
| Distance way off | Check step length in Setup and that the right `step_<name>.npz` is loaded |
| Turns announced too late/early | `LEAD_M` in `nav_core.py` (default 4 m) |
| Turns not detected (no shading in Review) | lower `TURN_MIN_DEG` (40°) or check `HEADING_SIGN` |
| Instructions flicker | it already needs 2 ticks to switch; raise `ActionSmoother(confirm=3)` in `main.py` |
| Heading drifts on long routes | expected: this calf mount drifts −1 to −4° per step. The turn detector absorbs it. If needed, raise the `cos_h`/`sin_h` scales in `FEATURES` so they matter less |
| A walk is skipped in training | it has no event taps. Label it in Review or exclude it |
