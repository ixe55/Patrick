# Patrick: MuJoCo simulation + RL self-passes

## What's here
| File | What |
|---|---|
| `patrick_mj.py` | MuJoCo model generated from the CAD parameters: closed chain (servo horn → ball-link rod → plate), U-joint gimbal, ping-pong ball, servo slew/torque limits |
| `check_model.py` | Sanity checks: kinematic gain vs CAD, ball restitution drop test, sim speed |
| `bounce_test.py` | How high a tilt flick can launch the ball (`bounce_results.json`) |
| `pass_env.py` | Gymnasium env `PatrickPass-v0` plus the PD baseline |
| `train.py` | PPO (Stable-Baselines3), 2 parallel envs |
| `eval_rubber.py` | Zero-shot test of the trained policy on a solid rubber ball (PPO 25.7 passes / 0 falls vs PD 12.7 / 24) |
| `evaluate.py` | PPO vs PD on identical seeds, videos, plots, ONNX export |
| `runs/ppo_pass/` | Trained model, `eval.json`, `results.png`, `ppo_passes.mp4`, `pd_passes.mp4`, `patrick_pass_policy.onnx` |

```
pip install mujoco gymnasium stable-baselines3 imageio imageio-ffmpeg onnx onnxscript
python check_model.py
python bounce_test.py
python train.py 3e6 my_run            # ~33 min on 2 CPU cores
MUJOCO_GL=egl python evaluate.py runs/my_run
```

## Model checks
- Servo 50° → plate 14.74°, the same as the CAD kinematic sweep. The linkage is modeled as the real closed loop, not as a gain.
- Ball: 40 mm, 2.7 g, hollow-sphere inertia. Contact restitution calibrated to e ≈ 0.84 (drop test).
- Servo: 0.11 s/60° slew (≈ 9.5 rad/s), 7.5 kg·cm torque limit, ±50° range.

## Can it bounce the ball? (bounce_test.py)
| Servo speed | Max hop, one axis | Max hop, diagonal (both servos, ball near a corner) |
|---|---|---|
| **1× (real servo)** | **3 mm** | **19 mm** |
| 2× | 30 mm | 149 mm |
| 4× | 170 mm | 700 mm |

At the real servo speed a tilt flick can't toss the ball, only nudge it. A real bounce/juggle needs servos roughly 2–4× faster, or a vertical (heave) actuator. The 4× and 8× hops are rough: by then the ball is leaving the plate sideways, so treat them as orders of magnitude.

## RL task: self-passes
Roll the ball to target A (within 20 mm, slower than 0.25 m/s), then to B, then back to A, as many times as possible in 12 s. Each episode gets a new random target pair 8–16 cm apart, at any orientation.

**Sim-to-real features**
- 50 Hz control.
- Camera: ball xy in the plate frame, delayed 1–2 frames, 1.5 mm noise.
- Velocity is estimated on board from the noisy positions; the policy never sees the true velocity.
- Randomized each episode: friction 0.4–0.8, servo speed ±20 %, ball mass ±10 %, plate mass ±20 %, servo trim σ = 1°.

**Observation (14):** ball xy, estimated velocity, servo setpoints, previous action, current target, target − ball, other target. Positions are normalized by 0.125 m, velocities by 0.5 m/s, angles by 50°.
**Action (2):** servo X/Y commands in [−1, 1] → ±50°.

### Results (50 episodes each, identical seeds)
| Controller | Passes / 12 s | Falls off plate | Median time per pass |
|---|---|---|---|
| **PPO (randomized physics)** | **24.4 ± 4.7** | **0 / 50** | **0.44 s** |
| PD baseline (randomized) | 16.8 ± 7.9 | 14 / 50 | 0.50 s |
| PPO (nominal physics) | 25.7 ± 8.1 | 0 / 50 | 0.42 s |
| PD baseline (nominal) | 16.3 ± 7.1 | 10 / 50 | 0.58 s |

The PD baseline is a hand-tuned PD on (target − ball) with the same delayed, noisy measurements, mapped to plate tilt through the 0.6·g·sinθ rolling model. It isn't optimized, so an LQR + Kalman filter (as on the float project) would be a fairer classical comparison.

## Running the policy on the Pi
`patrick_pass_policy.onnx` takes the 14-dim observation and outputs the 2 servo commands, as a plain MLP (2 × 128). `onnxruntime` runs it in well under 1 ms on a Pi 5.
1. Build the observation the same way as `pass_env.py`: plate-frame ball position from the camera, the EMA finite-difference velocity, and the same normalizations.
2. Command the servos at 50 Hz.

## Caveats
- **Servo speed is assumed.** The listing doesn't give it. Measure the real speed (time a 60° step) and set `PHYS["servo_speed"]`.
- **Rod length:** the sim uses 101 mm. If yours are 105 mm center to center, set `CAD["L_ROD"]` and retrain. The kinematics barely change.
- **Plate surface:** the sim assumes a flat plate with uniform friction. Sealed plywood should be close, but expect to retrain with randomization matched to measurements, or fine-tune on hardware.
- **Camera latency:** the sim randomizes 20–40 ms. Measure your real pipeline latency. If it's higher, widen the randomization range and retrain.
