"""
MuJoCo model of Patrick, generated from the CAD parameters (patrick.py, mm -> m).

Closed kinematic chain, same as the hardware:
  servo horn (hinge) -> ball-link rod (ball joint) -> connect constraint at the plate attach point
  plate on a U-joint: outer hinge about x (lower yoke pin, fixed to post), inner hinge about y.
Servos: position actuators tracking a slew-limited setpoint (the slew limit lives in ServoModel).
"""
import numpy as np
import mujoco

# ---- geometry from patrick_cad/patrick.py (mm) ----
CAD = dict(L_ROD=101.0, H_HORN=15.0, R_ATT=45.0, Z_SHAFT=25.0, PLATE_OFF=29.5,
           PLATE_T=6.35, PLATE=250.0)


def derive(cad=None):
    """CAD dict (mm, with optional overrides) -> derived geometry in metres."""
    c = dict(CAD, **(cad or {}))
    c["Z_PIV"] = c["Z_SHAFT"] + c["L_ROD"]
    c["X_SHAFT"] = c["R_ATT"] - c["H_HORN"]
    return {k: v / 1000.0 for k, v in c.items()}


m_ = derive()

# ---- physical parameters (SI) ----
PHYS = dict(
    ball_r=0.020, ball_m=0.0027,              # ping-pong ball (hollow)
    plate_m=0.27,                             # 250x250x6.35 birch ply @ ~680 kg/m^3
    servo_stall=0.735,                        # 7.5 kg*cm
    servo_speed=np.radians(60) / 0.11,        # 0.11 s / 60 deg (typical for this class at 6 V)
    servo_range=np.radians(50),
    servo_kp=15.0, servo_kv=0.08,             # stiff position loop, torque-saturated
    friction=0.6, roll_fric=2e-5,
    restitution_k=2.0e5, restitution_b=55.0,  # contact spring/damper (calibrated, see calibrate())
)
PLATE_TOP = m_["PLATE_OFF"] + m_["PLATE_T"]   # above pivot


CAM_ABOVE_PLATE = 0.250          # lens height above level plate top (CAD CAM_ABOVE_PLATE)
CAM_FOVY = 67.0                  # Camera Module 3 Wide, vertical FOV in 16:9 modes (deg)


def build_xml(dt=0.0005, phys=PHYS, bouncy=True, border=0.004, ball_rgba="1 .45 .05 1", cad=None):
    p, g = phys, derive(cad)
    zp, Rt, H, L = g["Z_PIV"], g["R_ATT"], g["H_HORN"], g["L_ROD"]
    xs, zs = g["X_SHAFT"], g["Z_SHAFT"]
    hp, ht = g["PLATE"] / 2, g["PLATE_T"] / 2
    pc = g["PLATE_OFF"] + ht
    I_ball = 2.0 / 3.0 * p["ball_m"] * p["ball_r"] ** 2
    solref = (f'-{p["restitution_k"]} -{p["restitution_b"]}' if bouncy else "0.004 1")
    return f"""
<mujoco model="patrick">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{dt}" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual><global offwidth="1280" offheight="960"/><quality shadowsize="2048"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".92 .92 .92" rgb2=".85 .85 .85" width="256" height="256"/>
    <material name="grid" texture="grid" texrepeat="8 8"/>
    <material name="wood" rgba=".82 .68 .47 1"/>
    <material name="pla" rgba=".95 .55 .16 1"/>
    <material name="steel" rgba=".6 .6 .62 1"/>
  </asset>
  <default>
    <geom contype="0" conaffinity="0"/>
    <joint damping="0"/>
  </default>
  <worldbody>
    <light pos="0.3 -0.4 1.2" dir="-0.3 0.4 -1" diffuse=".8 .8 .8"/>
    <geom name="floor" type="plane" size="1 1 .01" pos="0 0 -0.00635" material="grid" contype="0" conaffinity="2"/>
    <geom type="box" size=".125 .1475 .003175" pos="0 0.0225 -0.003175" material="wood"/>
    <geom type="cylinder" size=".004 {zp/2 - 0.004}" pos="0 0 {zp/2 - 0.004}" material="steel"/>
    <geom type="box" size=".0114 .0064 .0115" pos="{xs-0.0056} -0.024 {zs}" rgba=".15 .15 .15 1"/>
    <geom type="box" size=".0064 .0114 .0115" pos="0.024 {xs-0.0056} {zs}" rgba=".15 .15 .15 1"/>

    <body name="gimbal" pos="0 0 {zp}">
      <joint name="tilt_x" type="hinge" axis="1 0 0" range="-0.6 0.6" damping="0.002"/>
      <inertial pos="0 0 0" mass="0.02" diaginertia="2e-6 2e-6 2e-6"/>
      <geom type="box" size=".006 .006 .006" material="steel"/>
      <body name="plate" pos="0 0 0">
        <joint name="tilt_y" type="hinge" axis="0 1 0" range="-0.6 0.6" damping="0.002"/>
        <geom name="plate" type="box" size="{hp} {hp} {ht}" pos="0 0 {pc}" mass="{p['plate_m']}" material="wood"/>
        <geom type="cylinder" size=".014 .006" pos="0 0 {g['PLATE_OFF'] - 0.006}" mass="0.008" material="pla"/>
        <geom type="cylinder" size=".007 .009" pos="0 0 0.009" mass="0.01" material="steel"/>
        <geom type="box" size=".007 .004 .018" pos="{Rt} -0.008 0.012" mass="0.003" material="pla"/>
        <geom type="box" size=".004 .007 .018" pos="0.008 {Rt} 0.012" mass="0.003" material="pla"/>
        <site name="attX" pos="{Rt} 0 0" size=".003"/>
        <site name="attY" pos="0 {Rt} 0" size=".003"/>
        <site name="plate_center" pos="0 0 {PLATE_TOP}" size=".002" rgba="0 0 0 0"/>
        {border_geoms(hp, PLATE_TOP, border)}
      </body>
    </body>

    <body name="hornX" pos="{xs} 0 {zs}">
      <joint name="servo_x" type="hinge" axis="0 -1 0" armature="2e-5" range="-1.2 1.2"/>
      <geom type="capsule" fromto="0 0 0 {H} 0 0" size=".003" mass="0.002" rgba=".95 .95 .95 1"/>
      <body name="rodX" pos="{H} 0 0">
        <joint name="rodX_ball" type="ball" damping="1e-5" armature="1e-7"/>
        <geom type="capsule" fromto="0 0 0 0 0 {L}" size=".0018" mass="0.004" material="steel"/>
      </body>
    </body>
    <body name="hornY" pos="0 {xs} {zs}">
      <joint name="servo_y" type="hinge" axis="1 0 0" armature="2e-5" range="-1.2 1.2"/>
      <geom type="capsule" fromto="0 0 0 0 {H} 0" size=".003" mass="0.002" rgba=".95 .95 .95 1"/>
      <body name="rodY" pos="0 {H} 0">
        <joint name="rodY_ball" type="ball" damping="1e-5" armature="1e-7"/>
        <geom type="capsule" fromto="0 0 0 0 0 {L}" size=".0018" mass="0.004" material="steel"/>
      </body>
    </body>

    <body name="ball" pos="0 0 {zp + PLATE_TOP + p['ball_r']}">
      <freejoint name="ball"/>
      <inertial pos="0 0 0" mass="{p['ball_m']}" diaginertia="{I_ball} {I_ball} {I_ball}"/>
      <geom name="ball" type="sphere" size="{p['ball_r']}" rgba="{ball_rgba}" contype="2" conaffinity="0"/>
    </body>
    <camera name="overhead" pos="0 0 {zp + PLATE_TOP + CAM_ABOVE_PLATE}" xyaxes="1 0 0 0 1 0" fovy="{CAM_FOVY}"/>
  </worldbody>

  <contact>
    <pair geom1="ball" geom2="plate" condim="6" friction="{p['friction']} {p['friction']} 0.0005 {p['roll_fric']} {p['roll_fric']}"
          solref="{solref}" solimp="0.95 0.99 0.0005"/>
  </contact>

  <equality>
    <connect body1="rodX" body2="plate" anchor="0 0 {L}" solref="0.002 1"/>
    <connect body1="rodY" body2="plate" anchor="0 0 {L}" solref="0.002 1"/>
  </equality>

  <actuator>
    <position name="sx" joint="servo_x" kp="{p['servo_kp']}" kv="{p['servo_kv']}"
              forcerange="-{p['servo_stall']} {p['servo_stall']}" ctrlrange="-{p['servo_range']} {p['servo_range']}"/>
    <position name="sy" joint="servo_y" kp="{p['servo_kp']}" kv="{p['servo_kv']}"
              forcerange="-{p['servo_stall']} {p['servo_stall']}" ctrlrange="-{p['servo_range']} {p['servo_range']}"/>
  </actuator>

  <sensor>
    <jointpos name="tilt_x" joint="tilt_x"/>
    <jointpos name="tilt_y" joint="tilt_y"/>
  </sensor>
</mujoco>
"""


def border_geoms(hp, ztop, w):
    """Dark engraved border on the plate top (visual only, massless)."""
    if w <= 0:
        return ""
    z = ztop + 0.0001; c = 'rgba=".13 .09 .06 1" mass="0"'
    return "\n".join([
        f'<geom type="box" size="{hp} {w/2} 0.0001" pos="0 {hp - w/2} {z}" {c}/>',
        f'<geom type="box" size="{hp} {w/2} 0.0001" pos="0 {-hp + w/2} {z}" {c}/>',
        f'<geom type="box" size="{w/2} {hp} 0.0001" pos="{hp - w/2} 0 {z}" {c}/>',
        f'<geom type="box" size="{w/2} {hp} 0.0001" pos="{-hp + w/2} 0 {z}" {c}/>'])


class Patrick:
    """Thin wrapper: model + servo slew limiting + helpers."""

    def __init__(self, dt=0.0005, phys=None, bouncy=True, **xml_kw):
        self.phys = dict(PHYS, **(phys or {}))
        self.g = derive(xml_kw.get("cad"))
        self.model = mujoco.MjModel.from_xml_string(build_xml(dt, self.phys, bouncy, **xml_kw))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.jx = m.joint("tilt_x").qposadr[0]; self.jy = m.joint("tilt_y").qposadr[0]
        self.sx = m.joint("servo_x").qposadr[0]; self.sy = m.joint("servo_y").qposadr[0]
        self.bq = m.joint("ball").qposadr[0]; self.bv = m.joint("ball").dofadr[0]
        self.plate_geom = m.geom("plate").id; self.ball_geom = m.geom("ball").id
        self.setpoint = np.zeros(2)
        self.reset()

    def reset(self, ball_xy=(0.0, 0.0), ball_vel=(0.0, 0.0, 0.0), ball_h=0.0):
        mujoco.mj_resetData(self.model, self.data)
        d = self.data
        d.qpos[self.bq:self.bq + 3] = [ball_xy[0], ball_xy[1],
                                       self.g["Z_PIV"] + PLATE_TOP + self.phys["ball_r"] + ball_h]
        d.qvel[self.bv:self.bv + 3] = ball_vel
        self.setpoint[:] = 0
        d.ctrl[:] = 0
        mujoco.mj_forward(self.model, d)

    def step_servo(self, target, duration):
        """Advance `duration` seconds; setpoint slews toward target at servo_speed."""
        m, d = self.model, self.data
        n = max(1, int(round(duration / m.opt.timestep)))
        target = np.clip(target, -self.phys["servo_range"], self.phys["servo_range"])
        dmax = self.phys["servo_speed"] * m.opt.timestep
        for _ in range(n):
            self.setpoint += np.clip(target - self.setpoint, -dmax, dmax)
            d.ctrl[:] = self.setpoint
            mujoco.mj_step(m, d)

    # --- state helpers (world frame) ---
    def ball_pos(self): return self.data.qpos[self.bq:self.bq + 3].copy()
    def ball_vel(self): return self.data.qvel[self.bv:self.bv + 3].copy()
    def tilts(self): return np.array([self.data.qpos[self.jx], self.data.qpos[self.jy]])
    def servos(self): return np.array([self.data.qpos[self.sx], self.data.qpos[self.sy]])

    def ball_in_plate(self):
        """Ball center in plate frame (origin at plate top center)."""
        site = self.data.site("plate_center")
        R = site.xmat.reshape(3, 3)
        return R.T @ (self.ball_pos() - site.xpos)

    def ball_height_above_plate(self):
        return self.ball_in_plate()[2] - self.phys["ball_r"]
