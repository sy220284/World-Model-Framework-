"""Common belief and task contracts. Time is measured in simulator ticks."""

from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class Belief:
    state: torch.Tensor
    valid: torch.Tensor
    age: torch.Tensor
    tick: int
    ids: tuple
    confidence: torch.Tensor
    variance: torch.Tensor
    velocity_valid: torch.Tensor

    @classmethod
    def update(cls, last, state, valid, variance=None):
        if not torch.isfinite(state).all():
            raise ValueError("non-finite belief")
        if last is None and not valid.all():
            raise ValueError("missing initial observation")
        age = (
            torch.zeros_like(valid, dtype=torch.long)
            if last is None
            else (last.age + 1) * (~valid)
        )
        if variance is None:
            variance = (0.005 + 0.025 * age.float()).square()
        if (
            variance.shape != valid.shape
            or not torch.isfinite(variance).all()
            or (variance < 0).any()
        ):
            raise ValueError("invalid variance")
        velocity_valid = torch.zeros_like(valid) if last is None else valid & last.valid
        return cls(
            state,
            valid,
            age,
            0 if last is None else last.tick + 1,
            tuple(range(len(state))),
            1 / (1 + variance / 0.0004),
            variance,
            velocity_valid,
        )

    def evidence(self):
        return [
            dict(
                position="measured" if seen else "predicted",
                velocity="estimated"
                if speed
                else "unknown"
                if not self.tick
                else "predicted",
                variance=float(v),
            )
            for seen, speed, v in zip(
                self.valid, self.velocity_valid, self.variance, strict=True
            )
        ]

    def status(self, extent):
        xy = self.state[:, :2]
        return tuple(
            "visible"
            if ok
            else "outside"
            if xy[i].abs().max() > extent
            else "lost"
            if self.age[i] > 4
            else "occluded"
            for i, ok in enumerate(self.valid)
        )


def result(distances, speed, contacts, mode):
    tail = max(distances[-3:])
    mean = sum(distances) / len(distances)
    acquired = next((i for i, v in enumerate(distances) if v <= 0.1), None)
    return dict(
        final_distance=distances[-1],
        mean_distance=mean,
        tail_max=tail,
        speed=speed,
        contacts=contacts,
        acquisition_step=0 if acquired is None else acquired + 1,
        after_acquisition=0.0
        if acquired is None
        else sum(distances[acquired:]) / (len(distances) - acquired),
        success=not contacts
        and distances[-1] <= 0.1
        and (mode != "hold" or (tail <= 0.1 and speed <= 0.05))
        and (mode != "track" or mean <= 0.3),
    )


def disk_step(p, u, radius=0.22):
    """Point motion for one tick with elastic impact and center recovery."""
    speed2 = u.square().sum(-1).clamp_min(1e-12)
    dist = p.norm(dim=1, keepdim=True)
    inside = dist[:, 0] < radius
    direction = torch.nn.functional.normalize(p, dim=1)
    direction[dist[:, 0] < 1e-9] = p.new_tensor([1.0, 0.0])
    start = torch.where(inside[:, None], direction * (radius + 1e-6), p)
    dot = (start * u).sum(-1)
    discr = dot.square() - speed2 * (start.square().sum(-1) - radius**2)
    t = (-dot - discr.clamp_min(0).sqrt()) / speed2
    hit = (dot < 0) & (discr >= 0) & (t >= -1e-6) & (t <= 1)
    t = t.clamp(0, 1)[:, None]
    contact = start + t * u
    normal = torch.nn.functional.normalize(contact, dim=1)
    bounce = u - 2 * (normal * u).sum(1, keepdim=True) * normal
    q = torch.where(hit[:, None], contact + (1 - t) * bounce, start + u)
    return q, torch.where(hit[:, None], bounce, u), hit | inside
