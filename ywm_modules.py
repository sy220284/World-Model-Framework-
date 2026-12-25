"""Six typed program interfaces and independent discrete interception experiments."""

from dataclasses import dataclass
import numpy as np
from ywm_program import execute

STAGES = ("象", "数", "理", "变", "势", "用")
# Restrict available operands at each boundary. No truth or future sensor data.
PORTS = {
    "象": ("position", "offset", "age"),
    "数": ("position", "ego", "age"),
    "理": ("velocity", "ego", "offset"),
    "变": ("velocity", "offset", "ego"),
    "势": ("position", "velocity", "horizon", "offset", "age"),
    "用": ("position", "ego", "horizon", "offset"),
}


def apply(bank, name, *args):
    obs = dict(zip(PORTS[name], args, strict=True))
    if name in bank:
        (y,) = execute(bank[name], obs)
    else:
        # Static reference: raw observation, zero initial velocity, no field,
        # inertial dynamics, single-step extrapolation, velocity servo.
        y = {
            "象": lambda p, b, s: p,
            "数": lambda p, q, g: np.zeros_like(p),
            "理": lambda v, u, k: np.zeros_like(v),
            "变": lambda v, f, a: v,
            "势": lambda p, v, h, d, w: p + v,
            "用": lambda target, ego, h, b: (target - ego) / 6,
        }[name](*args)
    if y.shape != args[0].shape or not np.isfinite(y).all():
        raise ValueError("invalid program output")
    return y


@dataclass
class Sensors:
    frame: np.ndarray
    previous: np.ndarray
    origin: np.ndarray
    zoom: np.ndarray
    gap: np.ndarray
    initial_speed: np.ndarray
    kick: np.ndarray
    drive: np.ndarray
    repeat: bool
    horizon: np.ndarray
    ego: np.ndarray
    drift: np.ndarray
    speed_known: np.ndarray | None = None

    def run(self, bank, *, prefix=None, changed=None):
        """Replay only the suffix downstream of a single changed program."""
        start = 0 if prefix is None else STAGES.index(changed)
        if start == 0:
            p = apply(bank, "象", self.frame, self.origin, self.zoom)
        else:
            p = prefix["象"]
        if start <= 1:
            q = apply(bank, "象", self.previous, self.origin, self.zoom)
            v = apply(bank, "数", p, q, self.gap)
        else:
            v = prefix["数"]
        if start <= 2:
            field = apply(bank, "理", v, self.initial_speed, self.kick)
            if self.speed_known is not None:
                field = np.where(self.speed_known, field, 0.0)
        else:
            field = prefix["理"]
        nxt = apply(bank, "变", v, field, self.drive) if start <= 3 else prefix["变"]
        h = self.horizon
        forecast = (
            apply(bank, "势", p, nxt, h, (nxt - v) * self.repeat, h * (h - 1) / 2)
            if start <= 4
            else prefix["势"]
        )
        command = apply(bank, "用", forecast, self.ego, h, self.drift)
        return dict(zip(STAGES, (p, v, field, nxt, forecast, command), strict=True))

    def actuate(self, command):
        position = self.ego.copy()
        for t in range(int(self.horizon.max())):
            position += (t < self.horizon) * (
                np.clip(command, -0.38, 0.38) + self.drift
            )
        return position


def scenes(seed, level, d, n=48):
    """A calibration impulse precedes the observation interval. Future thrust
    is applied once in the first curriculum and every tick in the second."""
    if level not in (1, 2) or d not in (2, 3):
        raise ValueError("unknown experiment")
    rng = np.random.default_rng(seed)

    def draw(scale):
        return rng.uniform(-scale, scale, (n, d))

    advanced = level == 2
    h = rng.integers(4, 9, (n, 1)).astype(float)
    gap = rng.integers(1, 5, (n, 1)).astype(float) if advanced else np.ones_like(h)
    zoom = rng.uniform(0.65, 1.8, (n, 1)) if advanced else np.ones_like(h)
    p, origin, ego = draw(0.32), draw(0.24), draw(0.26)
    initial, field, kick, drive, drift = (
        draw(0.04),
        draw(0.012),
        draw(0.02) * advanced,
        draw(0.01) * advanced,
        draw(0.055) * advanced,
    )
    v = initial + field + kick
    previous = p - v * gap
    sensor = Sensors(
        p * zoom + origin,
        previous * zoom + origin,
        origin,
        zoom,
        gap,
        initial,
        kick,
        drive,
        advanced,
        h,
        ego,
        drift,
    )
    target = p.copy()
    speed = v.copy()
    for t in range(int(h.max())):
        if advanced or t == 0:
            speed += field + drive
        if t == 0:
            nxt = speed.copy()
        target += (h > t) * speed
    # Separate reference inputs for fault isolation. Search sees scalar loss only.
    data = [
        ((sensor.frame, origin, zoom), p),
        ((p, previous, gap), v),
        ((v, initial, kick), field),
        ((v, field, drive), nxt),
        ((p, nxt, h, (nxt - v) * advanced, h * (h - 1) / 2), target),
        ((target, ego, h, drift), target),
    ]
    return sensor, dict(zip(STAGES, data, strict=True))


def costs(scene, name, y):
    sensor, data = scene
    if name == "用":
        y = sensor.actuate(y)
    return ((y - data[name][1]) ** 2).sum(1)


def local(scene, name, bank):
    return costs(scene, name, apply(bank, name, *scene[1][name][0]))


def score(scene, bank):
    outputs = scene[0].run(bank)
    losses = costs(scene, "用", outputs["用"])
    return dict(
        mse=float(losses.mean()),
        worst=float(losses.max()),
        success=float((losses <= 1e-8).mean()),
    )


def camera_sample(pixel, sample, x, t, h):
    """Translate a velocity servo proposal into the camera planner's coordinates."""
    prior, tick, speed, *known = sample
    d = len(pixel)
    origin = np.array([[64.0, 64.0, 0.0]])[:, :d]
    scale = np.array([[128 / 6, 128 / 6, 1.0]])[:, :d]
    zero = np.zeros((1, d))
    sensors = Sensors(
        pixel.numpy()[None],
        prior.numpy()[None],
        origin,
        scale,
        np.array([[t - tick]]),
        speed.numpy()[None],
        zero,
        zero,
        True,
        np.array([[h]]),
        x[0, :d].numpy()[None],
        zero,
    )
    sensors.speed_known = np.array([[known[0] if known else tick > 0]])
    return sensors


def camera_velocity(bank, pixel, sample, x, t, h):
    sensors = camera_sample(pixel, sample, x, t, h)
    return x.new_tensor(sensors.run(bank)["用"][0]).clamp(-0.38, 0.38)
