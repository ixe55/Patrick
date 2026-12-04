"""
Two servos straight off the Pi 5 GPIO with HARDWARE PWM (RP1 pwm0), no extra board.

Setup (once):  add to /boot/firmware/config.txt, then reboot
    dtoverlay=pwm-2chan,pin=12,func=4,pin2=13,func2=4
GPIO12 (header pin 32) = PWM channel 0 -> servo X signal
GPIO13 (header pin 33) = PWM channel 1 -> servo Y signal
Servo power comes from the separate 6 V supply; tie its ground to a Pi GND pin.
3.3 V signal drives virtually all digital hobby servos directly.

The pwmchip number differs between kernels (pwmchip0 / pwmchip2); we pick the RP1 PWM
block automatically (the one with 4 channels). `python pwm_servo.py` runs a pin check.
Fallback: lgpio software-timed PWM (works on Pi 5, more jitter) with --backend lgpio.
"""
import glob, os, time
import numpy as np

SERVO_RANGE = np.radians(50)


class SysfsPWM:
    def __init__(self, channel, chip=None, period_ns=20_000_000):
        self.chip = chip or self.find_chip()
        self.ch = channel
        base = f"{self.chip}/pwm{channel}"
        if not os.path.isdir(base):
            with open(f"{self.chip}/export", "w") as f:
                f.write(str(channel))
            for _ in range(50):                     # udev needs a moment to fix permissions
                if os.access(f"{base}/period", os.W_OK): break
                time.sleep(0.02)
        self.base = base
        self._w("enable", 0)
        self._w("duty_cycle", 0)
        self._w("period", period_ns)
        self.period = period_ns
        self._duty = open(f"{base}/duty_cycle", "w")   # keep open: fast writes at 50+ Hz
        self._w("enable", 1)

    @staticmethod
    def find_chip():
        chips = sorted(glob.glob("/sys/class/pwm/pwmchip*"))
        for c in chips:
            try:
                if int(open(f"{c}/npwm").read()) == 4:  # RP1 pwm0 (pwm1 is the fan, 1-2 ch)
                    return c
            except OSError:
                pass
        raise RuntimeError(f"no 4-channel PWM chip in {chips}; is the dtoverlay in config.txt? rebooted?")

    def _w(self, name, val):
        with open(f"{self.base}/{name}", "w") as f:
            f.write(str(int(val)))

    def pulse_us(self, us):
        self._duty.seek(0); self._duty.write(str(int(us * 1000))); self._duty.flush()

    def off(self):
        self.pulse_us(0); self._w("enable", 0)


class LgpioPWM:
    def __init__(self, gpio, freq=50):
        import lgpio
        self.lg, self.gpio, self.freq = lgpio, gpio, freq
        self.h = lgpio.gpiochip_open(4 if os.path.exists("/dev/gpiochip4") else 0)   # Pi 5 header = gpiochip4 on older kernels
        lgpio.gpio_claim_output(self.h, gpio)

    def pulse_us(self, us):
        self.lg.tx_servo(self.h, self.gpio, int(us), self.freq)

    def off(self):
        self.lg.tx_servo(self.h, self.gpio, 0, self.freq)


class Servos:
    """
    angles in rad, +X raises the plate's +x edge, +Y raises the +y edge (same convention as the sim).
    center_us / sign / us_per_rad: per-servo calibration. Typical: 1500 us center, ~2000 us over 180 deg.
    """

    def __init__(self, backend="sysfs", pins=(12, 13), channels=(0, 1), sign=(1, 1),
                 center_us=(1500, 1500), us_per_rad=(2000 / np.pi, 2000 / np.pi), freq=50,
                 limits_us=(900, 2100)):
        if backend == "sysfs":
            self.out = [SysfsPWM(c, period_ns=int(1e9 / freq)) for c in channels]
        else:
            self.out = [LgpioPWM(p, freq) for p in pins]
        self.sign, self.center = np.array(sign, float), np.array(center_us, float)
        self.k, self.lim = np.array(us_per_rad, float), limits_us
        self.last = np.zeros(2)
        self.write(np.zeros(2))

    def write(self, angles):
        a = np.clip(np.asarray(angles, float), -SERVO_RANGE, SERVO_RANGE)
        us = np.clip(self.center + self.sign * self.k * a, *self.lim)
        for o, u in zip(self.out, us):
            o.pulse_us(u)
        self.last = a

    def level(self):
        self.write(np.zeros(2))

    def off(self):
        for o in self.out:
            o.off()


if __name__ == "__main__":
    # pin check: sweeps each servo gently; watch that +X raises the edge nearest the X servo
    import sys
    s = Servos(backend=sys.argv[1] if len(sys.argv) > 1 else "sysfs")
    print("PWM chip:", getattr(s.out[0], "chip", "lgpio"))
    for axis in (0, 1):
        for deg in (0, 20, 0, -20, 0):
            a = np.zeros(2); a[axis] = np.radians(deg); s.write(a)
            print(f"servo {'XY'[axis]} -> {deg:+d} deg"); time.sleep(0.8)
    print("If +20 lowered the edge instead of raising it, set sign=-1 for that servo (config.json).")
    s.level()
