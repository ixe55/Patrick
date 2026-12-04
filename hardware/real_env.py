"""
PatrickRealEnv: the self-pass task on the real robot (or the twin), with the SAME observation,
action and reward definitions as the training sim (sim/patrick_sim/pass_env.py), but everything
measured by the camera. Resets itself: levels the plate, re-centres the ball with a PD controller,
and only asks a human when the ball has left the plate.
"""
import time
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import paths  # noqa: F401
import observer as obs_mod
from observer import Observer

HALF, CTRL_DT = 0.125, 0.02


def pd_action(o, kp=4.0, kd=1.4):
    e, v = o[10:12] * HALF, o[2:4] * 0.5
    return np.clip(-(kp * e - kd * v) / 0.295 / np.radians(50), -1, 1)


class PatrickRealEnv(gym.Env):
    def __init__(self, backend, episode_s=12.0, servo_speed=None, seed=0, log=True):
        super().__init__()
        self.b = backend
        self.T = int(episode_s / CTRL_DT)
        if servo_speed is not None:
            obs_mod.SERVO_SPEED = servo_speed        # observer's slew estimate = measured servo speed
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.observation_space = spaces.Box(-5.0, 5.0, (14,), np.float32)
        self.rng = np.random.default_rng(seed)
        self.force_trunc = False
        self.log = log
        self.steps_log = []
        self.episodes = 0

    # ------------------------------------------------------------------ reset
    def _targets(self):
        ang = self.rng.uniform(0, np.pi); d = self.rng.uniform(0.08, 0.16)
        c = self.rng.uniform(-0.015, 0.015, 2); u = np.array([np.cos(ang), np.sin(ang)])
        return [c + u * d / 2, c - u * d / 2]

    def _recentre(self, goal, timeout=4.0):
        """PD the ball to `goal` (plate frame). Returns False if the ball is lost."""
        o = Observer([goal, goal]); lost = 0
        for _ in range(int(timeout / CTRL_DT)):
            xy = self.b.tick()
            lost = lost + 1 if xy is None else 0
            if lost > 10:
                return False
            ob = o.update(xy, pass_radius=-1)
            if o.prev_meas is not None and np.linalg.norm(goal - o.prev_meas) < 0.012 \
                    and np.linalg.norm(o.vel) < 0.04:
                return True
            self.b.command(o.commit(pd_action(ob, kp=3.0, kd=1.3)))
        return True

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        start = self.rng.uniform(-0.04, 0.04, 2)
        for attempt in range(5):
            self.b.command(np.zeros(2)); self.b.hold(0.2)
            if self.b.tick() is None:
                self.b.place_ball()
            if self._recentre(start):
                break
        self.b.command(np.zeros(2)); self.b.hold(0.25)              # level & let it settle (setpoint ~0)
        self.targets = self._targets()
        self.o = Observer(self.targets)
        xy = None
        for _ in range(3):
            xy = self.b.tick() if xy is None else xy
        self.o.prev_meas = None if xy is None else np.array(xy)
        self.o.vel[:] = 0
        ob = self.o.update(xy, pass_radius=-1)
        self.t, self.passes, self.lost = 0, 0, 0
        self.prev_dist = self._dist()
        self.force_trunc = False
        self.episodes += 1
        return ob, {}

    def _dist(self):
        m = self.o.prev_meas
        return 0.0 if m is None else float(np.linalg.norm(self.targets[self.o.ti] - m))

    # ------------------------------------------------------------------ step
    def step(self, action):
        a = np.clip(np.asarray(action, float), -1, 1)
        prev_a = self.o.prev_action.copy()
        self.b.command(self.o.commit(a))
        xy = self.b.tick()
        self.t += 1
        self.lost = self.lost + 1 if xy is None else 0
        ob = self.o.update(xy, pass_radius=-1)                         # passes handled here, not in Observer
        dist = self._dist()
        reward = 50.0 * (self.prev_dist - dist) - 0.02 * float(np.sum((a - prev_a) ** 2))
        if dist < 0.02 and np.linalg.norm(self.o.vel) < 0.25:
            reward += 5.0; self.passes += 1
            self.o.ti = 1 - self.o.ti
            dist = self._dist()
            ob = self.o.obs()
        self.prev_dist = dist
        m = self.o.prev_meas
        fell = self.lost > 5 or (m is not None and (np.abs(m) > HALF - 0.012).any() and self.lost > 0)
        if fell:
            reward -= 10.0
        truncated = self.t >= self.T
        if self.force_trunc:                     # transition straddled a PPO update: don't learn from it
            reward, truncated, self.force_trunc = 0.0, True, False
        if self.log:
            self.steps_log.append((time.time(), *(m if m is not None else (np.nan, np.nan)), *a, reward))
        return ob, float(reward), bool(fell), bool(truncated and not fell), \
            {"passes": self.passes, "fell": bool(fell)}

    # ------------------------------------------------------------------ PPO-update hooks
    def pause(self):
        self.b.pause()

    def resume(self):
        self.b.resume(); self.force_trunc = True

    def pop_log(self):
        out, self.steps_log = np.array(self.steps_log), []
        return out
