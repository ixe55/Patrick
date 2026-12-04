"""Build the 14-dim policy observation exactly like pass_env.PatrickPassEnv._obs (control rate 50 Hz)."""
import numpy as np

HALF, VEL_SCALE, SERVO_RANGE, CTRL_DT = 0.125, 0.5, np.radians(50), 0.02
SERVO_SPEED = np.radians(60) / 0.11      # rad/s; set to your measured servo speed


class Observer:
    def __init__(self, targets):
        self.targets = [np.asarray(t, float) for t in targets]   # [A, B] in plate frame (m)
        self.ti = 0
        self.prev_meas = None
        self.vel = np.zeros(2)
        self.prev_action = np.zeros(2)
        self.setpoint = np.zeros(2)       # estimated servo position (slew model, like the sim)
        self.target = np.zeros(2)         # last commanded servo angles (rad)
        self.passes = 0

    def update(self, ball_xy, pass_radius=0.02, pass_speed=0.25):
        """Call once per control step with the latest vision measurement (or None if lost)."""
        # servo slewed toward the last command during the past control period
        step = SERVO_SPEED * CTRL_DT
        self.setpoint += np.clip(self.target - self.setpoint, -step, step)
        meas = self.prev_meas if ball_xy is None else np.asarray(ball_xy, float)
        if self.prev_meas is not None and meas is not None:
            v_raw = (meas - self.prev_meas) / CTRL_DT                 # digital differencing
            self.vel = 0.5 * self.vel + 0.5 * v_raw                   # same EMA as training
        self.prev_meas = meas
        # pass bookkeeping (switch target) using the measured state
        if meas is not None and np.linalg.norm(self.targets[self.ti] - meas) < pass_radius \
                and np.linalg.norm(self.vel) < pass_speed:
            self.ti = 1 - self.ti; self.passes += 1
        return self.obs()

    def obs(self):
        m = self.prev_meas if self.prev_meas is not None else np.zeros(2)
        tgt, oth = self.targets[self.ti], self.targets[1 - self.ti]
        return np.concatenate([m / HALF, self.vel / VEL_SCALE, self.setpoint / SERVO_RANGE,
                               self.prev_action, tgt / HALF, (tgt - m) / HALF, oth / HALF]).astype(np.float32)

    def commit(self, action):
        """Record the action actually sent (in [-1,1]); returns servo angles in rad."""
        a = np.clip(np.asarray(action, float), -1, 1)
        self.prev_action = a
        self.target = a * SERVO_RANGE
        return self.target
