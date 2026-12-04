import time, numpy as np, mujoco
from patrick_mj import Patrick, PLATE_TOP, m_
p = Patrick(dt=0.0005)
m, d = p.model, p.data
print("nq", m.nq, "nv", m.nv, "neq", m.neq, "constraint viol at reset:", np.abs(d.efc_pos[:6]).max() if d.nefc else 0)
# static gain: command servos, settle, read tilts
for deg in (10, 30, 50):
    p.reset(ball_xy=(5, 5))  # ball far away (it falls), irrelevant
    p.step_servo(np.radians([deg, 0]), 0.6)
    print(f"servo X {deg:2d} deg -> servo actual {np.degrees(p.servos()[0]):6.2f}, tilt_x {np.degrees(p.tilts()[0]):6.2f}, tilt_y {np.degrees(p.tilts()[1]):6.2f} deg")
p.reset(ball_xy=(5, 5)); p.step_servo(np.radians([0, 50]), 0.6)
print("servo Y 50 ->", np.round(np.degrees(p.tilts()), 2))
# drop test for restitution
for h in (0.10, 0.30):
    p.reset(ball_xy=(0.03, 0.02), ball_h=h)
    zs = []
    for i in range(int(2.0 / m.opt.timestep)):
        p.step_servo(np.zeros(2), m.opt.timestep); zs.append(p.ball_height_above_plate())
    zs = np.array(zs)
    # first rebound apex after first contact
    first = np.argmax(zs < 0.0005)
    apex = zs[first:first + int(0.6 / m.opt.timestep)].max()
    print(f"drop {h*100:.0f} cm -> rebound {apex*100:.2f} cm, e = {np.sqrt(apex / h):.3f}")
# speed
p.reset(); t = time.time(); n = 20000
for _ in range(n): mujoco.mj_step(m, d)
print(f"sim speed {n / (time.time() - t):.0f} steps/s at dt=0.5ms")
