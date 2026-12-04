# Patrick vision

Finds the ball position **in the plate frame** from the overhead camera, fast enough for 100+ fps on a Pi 5, then feeds the trained policy.

## How it works
1. **Plate:** grayscale, downscale 2×, Otsu threshold, contours. The plate is the bright 4-sided region enclosed by its **dark border** that doesn't touch the image edge, matched to last frame's plate for continuity. Its corners are refined with `cornerSubPix` at full resolution, then `solvePnP` (planar) gives the full plate pose.
2. **Ball:** color mask in a small window around the predicted position, falling back to a whole-plate search if the ball is lost. Then connected components, pick the blob with the expected area, and take its **centroid by pixel counting** (first moments over the pixel count).
   - Orange: high saturation and hue 0–25. Birch has a similar hue but much lower saturation.
   - White: saturation well below the least-saturated plate pixels. This threshold adapts to the measured plate color every 30 frames.
3. **Geometry:** the camera ray through the ball centroid is intersected with the plane 20 mm above the plate, in the plate frame. This removes the parallax (up to ~9 mm near the edges) and the effect of tilt.
4. **Velocity:** finite differences of the plate-frame positions at the 50 Hz control rate, then an EMA. This is identical to the training env, so the policy sees the same signal it learned on.

## Results (MuJoCo-rendered frames 768×432, blur + noise added, exact ground truth)
| Test | Detected | Mean error | 95th pct | Max | Time / frame* |
|---|---|---|---|---|---|
| Orange, plate driven through ±15° | 600/600 | 1.3 mm | 2.4 mm | 2.8 mm | 1.1 ms |
| White, same | 590/600 | 3.1 mm | 6.2 mm | 45 mm (one outlier) | 1.2 ms |
| **Orange, policy driven by vision only** | 600/600 | **0.9 mm** | 1.5 mm | 2.4 mm | 1.3 ms |
| White, policy driven by vision only | 600/600 | 1.6 mm | 2.0 mm | 3.8 mm | 1.2 ms |

*On the cloud CPU; expect roughly 2–3× longer on a Pi 5, which still allows 100+ fps.

In closed loop (camera → tracker → policy → plate), the PPO policy made 21 passes with orange and 15 with white in 12 s, with no falls. With perfect state it makes ~24. **Use the orange ball.**

## Hardware requirements
- **A dark border on the plate top, 4–6 mm wide.** The laser char on the cut edge is about 0.3 mm, under one pixel at this distance, and the base below is the same birch. Laser-engrave a filled border, or use black electrical tape or a marker. Without it the plate can't be told apart from the base.
- Even, diffuse lighting and a short exposure (`hw.py` sets 4 ms) to limit motion blur.
- Camera roughly centered over the plate, looking straight down. The orientation doesn't matter; `calibrate.py` figures it out.

## On the Pi
```
pip install opencv-python-headless onnxruntime adafruit-circuitpython-servokit   # picamera2 ships with Pi OS
python calibrate.py orange          # ball OFF the plate; tilts each axis, saves vision_cfg.json
python measure_servo_speed.py       # real servo speed -> update sim + observer.py, retrain if far from 0.11 s/60deg
python run_patrick.py --pd --show   # first test with the PD baseline and a live overlay
python run_patrick.py               # RL policy (patrick_pass_policy.onnx, single file)
```

| File | What |
|---|---|
| `tracker.py` | `VisionConfig`, `PlateBallTracker`, `calibrate_orientation` |
| `observer.py` | Builds the 14-dim policy observation exactly like the training env, including the servo slew estimate |
| `hw.py` | picamera2 capture with sensor timestamps; PCA9685 servo output; config save/load |
| `calibrate.py` | Orientation calibration and a tilt sanity check (`calib_overlay.png`) |
| `measure_servo_speed.py` | Servo speed from the vision-measured plate tilt |
| `run_patrick.py` | Main loop: vision every frame, policy at 50 Hz |
| `sim_vision_test.py` | The validation above (needs `../patrick_sim`) |
| `patrick_pass_policy.onnx` | Policy as a single file. Output matches SB3 to 2e-7; inference ~7 µs |

## Caveats
- **`hw.py`, `calibrate.py`, `run_patrick.py` and `measure_servo_speed.py` haven't been run on real hardware.** They follow the picamera2 and ServoKit APIs, but expect small fixes.
  - Check the PCA9685 channels, the servo direction (`sign`), the center pulse (1500 µs) and the µs/rad scale for your servos.
  - Confirm that `+` raises the +x/+y edge: after `calibrate.py`, the red arrow in `calib_overlay.png` must point toward the X servo.
- **The intrinsics are nominal** (fovy 67°, no distortion). The Camera Module 3 Wide has noticeable barrel distortion, so do a checkerboard calibration (`cv2.calibrateCamera`) and put K and dist in `vision_cfg.json`. Uncorrected, expect several mm of error near the plate edges.
- The sim renders are cleaner than a real camera: no glare from a lacquered plate, no rolling-shutter skew, ideal colors. Check the masks on real frames with `--show` and adjust the HSV thresholds in `_ball_mask` if needed.

