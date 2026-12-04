"""How high can Patrick launch the ball with a pure tilt flick?"""
import numpy as np, json
from patrick_mj import Patrick, PHYS

def flick(r, start_deg, speed_mult, diag=False, settle=0.25):
    p = Patrick(dt=0.0005, phys=dict(servo_speed=PHYS["servo_speed"] * speed_mult))
    s0 = np.radians(start_deg)
    # pre-tilt with ball held off (ball far away), then place ball at rest on the tilted plate
    p.reset(ball_xy=(5, 5))
    tgt0 = np.array([s0, s0 if diag else 0.0])
    p.step_servo(tgt0, settle)
    # place ball on the low side, resting on the plate surface in plate frame
    import mujoco
    site = p.data.site("plate_center"); R = site.xmat.reshape(3, 3)
    u = np.array([1, 1, 0]) / np.sqrt(2) if diag else np.array([1, 0, 0])
    pos = site.xpos + R @ (u * r + np.array([0, 0, p.phys["ball_r"]]))
    p.data.qpos[p.bq:p.bq + 3] = pos; p.data.qvel[p.bv:p.bv + 6] = 0
    mujoco.mj_forward(p.model, p.data)
    tgt = np.array([np.radians(50), np.radians(50) if diag else 0.0])
    gap_max, dt = 0.0, p.model.opt.timestep
    for _ in range(int(0.5 / dt)):
        p.step_servo(tgt, dt)
        gap_max = max(gap_max, p.ball_height_above_plate())
    return gap_max

res = []
for diag in (False, True):
    for speed_mult in (1, 2, 4, 8):
        best = (0, None)
        for r in ((0.06, 0.09, 0.115) if not diag else (0.09, 0.13, 0.16)):
            for start in (0, -50):
                g = flick(r, start, speed_mult, diag)
                if g > best[0]: best = (g, (r, start))
        res.append(dict(diag=diag, servo_speed_x=speed_mult, max_hop_mm=round(best[0] * 1000, 1),
                        best_r_mm=best[1][0] * 1000, start_deg=best[1][1]))
        print(res[-1])
json.dump(res, open("bounce_results.json", "w"), indent=1)
