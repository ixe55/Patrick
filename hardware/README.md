# Patrick: hardware loop + on-robot fine-tuning

Camera → vision → policy → **two GPIO hardware-PWM servos**, running at 50 Hz on the Pi 5. On top of that loop, PPO fine-tuning starts from the sim policy and **keeps training on the real robot until it's good enough**.

## Wiring
| | Pi 5 header | Notes |
|---|---|---|
| Servo X signal | **GPIO12 (pin 32)** | PWM channel 0 |
| Servo Y signal | **GPIO13 (pin 33)** | PWM channel 1 |
| Servo ground | any GND (e.g. pin 34) | **tie to the servo supply's ground** |
| Servo power (red) | **not the Pi** | separate 6 V ≥ 5 A supply, plus a ~1000 µF cap across it |

The 3.3 V signal drives virtually all digital hobby servos directly. Servo X is the one pushing the plate's +x edge (the CAD frame).

## One-time Pi setup
```bash
echo "dtoverlay=pwm-2chan,pin=12,func=4,pin2=13,func2=4" | sudo tee -a /boot/firmware/config.txt
sudo reboot
pip install --break-system-packages opencv-python-headless onnxruntime stable-baselines3 gymnasium
# picamera2 ships with Raspberry Pi OS. torch: pip install torch (CPU wheel, needed for fine-tuning only)
```
Repo layout expected: `hardware/` (this), `vision/`, `sim/patrick_sim/`.

## Bring-up, in order
| Step | Command | What it does |
|---|---|---|
| 1 | `python pwm_servo.py` | Pin check: gently sweeps each servo. **+20° must raise the edge nearest that servo.** If not, set its `sign` to −1 in `config.json` |
| 2 | `python calibrate.py orientation` | **Ball off.** Tilts each axis ±30° and works out which image corner is which plate corner |
| 3 | `python calibrate.py check` | Prints the camera-measured tilt per command. In `calib_overlay.png`, red arrow → X servo, blue → Y servo |
| 4 | `python measure_servo_speed.py` | Real servo speed from the camera, saved to `config.json`. If >25 % off 0.11 s/60°, retrain in sim first |
| 5 | `python calibrate.py trim` | **Ball on.** A PD+integral loop holds the ball still; the average command is the servo offset that makes the plate level to gravity |
| 6 | `python run_policy.py --pd` | Classical PD on the real robot (sanity check of the whole loop) |
| 7 | `python run_policy.py` | Sim policy (ONNX) as the baseline |
| 8 | `python train_real.py` | **Fine-tune on the robot until satisfactory** (below) |
| 9 | `python run_policy.py` | Runs the newest fine-tuned policy automatically |

## Fine-tuning on the robot (`train_real.py`)
1. **Baseline:** 10 deterministic episodes with the sim policy, recording passes and falls.
2. **PPO continues from the sim weights** with deliberately gentle settings: LR 5e-5, clip 0.1, target-KL 0.015, smaller exploration noise (`--log-std -1.2`), 1024-step rollouts (~20 s of robot time).
3. **Auto-reset:** after each episode it levels the plate and a PD walks the ball to a random start point. It only beeps for you when the ball has **fallen off**, then waits until it sees the ball back on the plate.
4. **During each PPO update** (a few seconds on the Pi) a PD keeper thread holds the ball at the center. The transition across that pause is truncated and excluded from learning.
5. **Stops when** the last 20 episodes average ≥ `--target-passes` (default 20) with ≤ 10 % falls, or after `--minutes` (default 45). It then re-evaluates the final and best checkpoints deterministically, keeps the better one, and exports `patrick_policy.onnx`.
6. **Saved every rollout:** checkpoints, `progress.json`, and `data_*.npz` with every measured position, action and reward. That data can be used later to identify the real servo, latency and friction, and to retrain the sim to match. Ctrl-C is safe: it saves and levels the plate.

```bash
python train_real.py --minutes 45 --target-passes 20
python train_real.py --init runs_real/<run>/model.zip     # continue a previous session
```

## Tested on a deliberately mismatched digital twin
I can't run the real robot from here, so `python train_real.py --backend twin --twin-sim-speed` runs the **exact same env, reset logic, callbacks and PPO settings** against MuJoCo with physics the policy never trained on:
- 80 ms total latency
- servo 0.18 s/60°
- 12.5 mm horn (−17 % gain)
- 3° / −2.5° servo trim
- friction 0.3

Position measurements carry the vision pipeline's measured error. `--twin-render` uses real rendered frames and the real tracker instead, but runs slowly in the cloud.

| | Passes / 12 s | Falls |
|---|---|---|
| Sim policy on the twin (baseline) | 2.8 | 8 / 20 |
| **After 60 min of (simulated) robot time** | **17.5** | **0 / 20** |

The curve is in `example_twin_run/finetune_twin.png`. Expect roughly **10 min of poor exploration, real gains by 20–30 min, and a plateau around 45–60 min.** Resets add roughly 20–30 % wall-clock time on top.

### Sensitivity: what to get right before fine-tuning
Sim policy on the twin, one mismatch at a time (12 episodes each):

| Mismatch | Passes | Falls |
|---|---|---|
| none (20 ms latency, as trained) | 24.4 | 0 |
| latency 0 ms | 13.7 | 0 |
| latency 80 ms | 7.9 | 3 |
| servo 0.20 s/60° | 12.2 | 1 |
| servo trim 4° / −3° | 11.8 | 2 |
| horn 12 mm (−20 % gain) | 19.2 | 0 |
| friction 0.25 | 22.0 | 0 |

**Latency, servo speed and trim** matter most. Measure the first two (`measure_servo_speed.py`; for latency, log camera timestamp vs. control tick). Fix trim with `calibrate.py trim`. If latency or servo speed is far off, retraining in sim with the measured values first (30 min) and then fine-tuning works better than fine-tuning alone.

## Files
| File | What |
|---|---|
| `pwm_servo.py` | sysfs hardware PWM on GPIO12/13 (auto-detects the RP1 `pwmchip`); `lgpio` software-PWM fallback; angle → pulse with sign, center and scale calibration |
| `camera.py` | picamera2 + tracker in a background thread; control reads the latest measurement |
| `backends.py` | `HardwareBackend` (robot) and `TwinBackend` (MuJoCo twin) behind one interface |
| `real_env.py` | Gym env: same obs, action and reward as the sim, measured by the camera; auto-reset; fall detection |
| `train_real.py` | On-robot fine-tuning with stop criteria, checkpoints, data logging and ONNX export |
| `run_policy.py` | Run any policy, or the PD baseline, with stats and an optional live overlay |
| `calibrate.py` | Orientation, check and trim |
| `measure_servo_speed.py` | Real servo speed via the camera |
| `config.py` / `config.json` | Vision + servo calibration + servo speed (`config.json` is created by calibration) |

## Caveats
- **None of this has run on a Pi yet.** The twin exercises the environment, resets, PPO loop and exports, but not the picamera2 or sysfs calls themselves. The PWM pulse math was checked against a fake sysfs.
- **The Pi 5 PWM overlay varies by kernel.** If `pwm_servo.py` finds no 4-channel `pwmchip`, run `ls /sys/class/pwm/` and `cat /sys/class/pwm/pwmchip*/npwm`. The `--backend lgpio` software PWM is a working fallback.
- Servo scale `us_per_rad` assumes ~2000 µs over 180°. Many micro servos differ, so check that a 30° command gives ~8.9° of plate tilt in `calibrate.py check`.
- Real-robot RL wears the servos. Keep sessions under an hour, and stop if a servo gets hot.
