"""Synthetic orthographic camera with one intensity image and optional depth."""

import math
import numpy as np
from functools import lru_cache


@lru_cache(maxsize=1)
def grid():
    axis = torch.linspace(-3, 3, 129)
    return torch.meshgrid(axis, axis, indexing="ij")


from ywm_state import Belief
import torch


class Scene:
    def __init__(self, seed, d, regime="wind"):
        if d not in (2, 3) or regime not in ("normal", "wind", "local", "dynamic"):
            raise ValueError("unsupported scene")
        self.t = 0
        self.d = d
        self.regime = regime
        self.g = torch.Generator().manual_seed(seed)
        p = torch.rand(2, d, generator=self.g) - 0.5
        p[:, 0] = torch.tensor([-0.6, 0.6])
        self.x = torch.cat([p, torch.randn(2, d, generator=self.g) * 0.035], -1)

    def step(self, a):
        p, v = self.x.chunk(2, -1)
        r = p[None] - p[:, None]
        dv = 0.025 * (r * torch.exp(-8 * r.square().sum(-1, keepdim=True))).sum(1)
        if self.regime != "normal":
            wind = 0.018 * torch.tanh(9 * v.flip(-1))
            if self.regime == "dynamic":
                wind *= math.cos(0.6 * self.t)
            dv += wind * (p[:, :1] > 0) if self.regime == "local" else wind
        self.t += 1
        v = 0.98 * v + dv + a
        self.x = torch.cat([p + v, v], -1)

    def frame(self, hide=False, noise=0.004):
        y, x = grid()
        p = self.x[:, : self.d]
        # Separable Gaussian render keeps the same camera model and RNG.
        a = torch.exp(-((x[0] - p[:, 0, None]) ** 2) / 0.002)
        b = torch.exp(-((y[:, 0] - p[:, 1, None]) ** 2) / 0.002)
        blobs = a[:, None, :] * b[:, :, None]
        if hide:
            blobs[1] = 0
        image, index = blobs.max(0)
        image += torch.randn(image.shape, generator=self.g) * noise
        depth = p[index, 2] if self.d == 3 else None
        return image, depth


class Tracker:
    """Initialize left-to-right, associate by predicted positions, coast when hidden."""

    def __init__(self, expected=2):
        self.expected = expected
        self.belief = None
        self.state = None
        self.missed = 0

    def observe(self, image, depth=None, *, prior=None):
        # Only check neighborhoods of above-threshold pixels.
        candidates = (image > 0.35).nonzero()
        if len(candidates):
            i, j = candidates.T
            values = image[i, j]
            step = torch.arange(-1, 2)
            patch = image[
                (i[:, None, None] + step[:, None]).clamp(0, 128),
                (j[:, None, None] + step).clamp(0, 128),
            ]
            candidates = candidates[values == patch.amax((1, 2))]
        peaks = candidates[
            image[candidates[:, 0], candidates[:, 1]].argsort(descending=True)[
                : self.expected
            ]
        ]
        detections = []
        pixels = []
        for i, j in peaks.tolist():
            if min(i, j, 128 - i, 128 - j) < 1:
                continue
            patch = image[i - 1 : i + 2, j - 1 : j + 2].clamp_min(0.001).log()
            delta = (
                torch.stack([patch[1, 2] - patch[1, 0], patch[2, 1] - patch[0, 1]])
                * 0.002
                / (4 * 6 / 128)
            )
            p = (torch.tensor([j, i]) - 64) * (6 / 128) + delta
            if depth is not None:
                p = torch.cat([p, depth[i, j, None]])
            pixels.append(torch.tensor([j, i]) + delta * (128 / 6))
            detections.append(p)
        if self.state is None:
            if not detections or (
                self.expected is not None and len(detections) != self.expected
            ):
                raise ValueError("need visible objects to initialize")
            order = sorted(range(len(detections)), key=lambda j: detections[j][0])
            self.pixels = torch.stack([pixels[j] for j in order])
            p = torch.stack([detections[j] for j in order])
            self.state = torch.cat([p, torch.zeros_like(p)], 1)
            valid = torch.ones(len(p), dtype=torch.bool)
        else:
            p, v = self.state.chunk(2, -1)
            prediction = p + v if prior is None else prior.chunk(2, -1)[0]
            q = prediction.clone()
            valid = torch.zeros(len(p), dtype=torch.bool)
            if detections:
                z = torch.stack(detections)
                costs = torch.cdist(prediction, z)
                # Resolve two-body crossings jointly. For larger scenes use
                # one-to-one nearest pairs with a distance gate.
                if len(z) == len(p) == 2:
                    order = (
                        [1, 0]
                        if costs[0, 1] + costs[1, 0] < costs[0, 0] + costs[1, 1]
                        else [0, 1]
                    )
                    pairs = list(enumerate(order))
                else:
                    pairs = [
                        divmod(i, len(z)) for i in costs.flatten().argsort().tolist()
                    ]
                taken = set()
                overlap = (
                    torch.cdist(z[:, :2], z[:, :2]).fill_diagonal_(float("inf")).amin(1)
                )
                separation = (
                    torch.cdist(prediction[:, :2], prediction[:, :2])
                    .fill_diagonal_(float("inf"))
                    .amin(1)
                )
                for i, j in pairs:
                    if (
                        valid[i]
                        or j in taken
                        or costs[i, j] > 0.6 + 0.1 * min(5, int(self.belief.age[i]))
                    ):
                        continue
                    if prior is not None and (
                        overlap[j] <= 0.135
                        or (len(z) < len(p) and separation[i] <= 0.135)
                    ):
                        continue
                    q[i] = (
                        z[j]
                        if prior is None
                        else prediction[i] + 0.8 * (z[j] - prediction[i])
                    )
                    valid[i] = True
                    self.pixels[i] = pixels[j]
                    taken.add(j)
            self.missed += int((~valid).sum())
            self.state = torch.cat([q, q - p], 1)
        self.belief = Belief.update(self.belief, self.state, valid)
        return self.state


def command(text):
    tasks = {
        "跟踪右侧物体": "follow",
        "跟踪右侧物体的镜像": "mirror",
        "follow the right object": "follow",
        "mirror the right object": "mirror",
    }
    if text.strip().lower() not in tasks:
        raise ValueError("unsupported instruction")
    return tasks[text.strip().lower()]


def separate(image, depth, prior):
    """Fit the two max-composited Gaussians near the predicted centers.
    Only pixels assigned to a component may contribute evidence for it."""
    d = prior.shape[1] // 2
    centers = prior[:, :2].double().numpy().copy()
    y, x = np.nonzero(image.numpy() > 0.025)
    if len(x) < 6:
        return {}
    points = (np.stack((x, y), 1) - 64) * (6 / 128)
    z = image.numpy()[y, x]
    # If a new peak separates after an impulse, seed the target fit with the
    # strongest observation unexplained by the ego prediction.
    excess = z - np.exp(-((points - centers[0]) ** 2).sum(1) / 0.002)

    close = np.linalg.norm(centers[0] - centers[1]) < 0.02
    if close and excess.max() < 0.085:
        return {}
    if excess.max() > (0.085 if close else 0.45):
        centers[1] = points[excess.argmax()]
    for _ in range(4):
        delta = points[:, None] - centers
        pdf = np.exp(-(delta**2).sum(2) / 0.002)
        labels = pdf.argmax(1)
        result = {}
        for i in range(2):
            use = labels == i
            if use.sum() < 3:
                continue
            pred = pdf[use, i]
            jac = delta[use, i] * pred[:, None] * 1000
            A = jac.T @ jac
            if np.linalg.det(A) < 5:
                continue
            step = np.linalg.solve(A + np.eye(2) * 0.01, jac.T @ (z[use] - pred))
            centers[i] += np.clip(step, -0.025, 0.025)
            if np.max(np.abs(step)) > 0.005 or np.mean((z[use] - pred) ** 2) > 0.0006:
                continue
            point = centers[i].tolist()
            if depth is not None:
                point.append(float(np.median(depth.numpy()[y[use], x[use]])))
            measurement = prior.new_tensor(point)
            if (measurement - prior[i, :d]).norm() < 0.16:
                result[i] = measurement
    if len(result) == 2 and np.linalg.norm(centers[0] - centers[1]) < 0.012:
        return {}
    if 0 in result and (result[0] - prior[0, :d]).norm() > 0.015:
        del result[0]
    return result


class CameraTracker(Tracker):
    """Velocity-aware diagonal Kalman update with conditional overlap recovery."""

    def observe(self, image, depth=None, *, prior=None):
        if self.state is None or prior is None:
            return super().observe(image, depth, prior=prior)
        last = self.belief
        d = prior.size(-1) // 2
        # Normal association retains the original hard gates.
        obs = super().observe(image, depth, prior=prior)
        valid = self.belief.valid.clone()
        raw = prior[:, :d] + (obs[:, :d] - prior[:, :d]) / 0.8
        if not valid.any() and (prior[0, :2] - prior[1, :2]).norm() < 0.2:
            for i, z in separate(image, depth, prior).items():
                raw[i] = z
                self.pixels[i] = z[:2] * (128 / 6) + 64
                valid[i] = True
                self.missed -= 1
        variance = last.variance + (0.0025 + 0.001 * last.age.float()).square()
        if last.tick == 0:
            variance.fill_(0.04**2)
        innovation = raw - prior[:, :d]
        gain = variance / (variance + 0.0015**2)
        gain = torch.where(innovation.norm(dim=1) > 0.015, torch.ones_like(gain), gain)
        gain = gain * valid.float()
        p = prior[:, :d] + innovation * gain[:, None]
        # Spread a re-acquired position error over the unobserved interval.
        v = prior[:, d:] + innovation * gain[:, None] / (1 + last.age[:, None])
        self.state = torch.cat((p, v), 1)
        self.belief = Belief.update(
            last,
            self.state,
            valid,
            variance * (1 - gain).square() + 0.0015**2 * gain.square(),
        )
        return self.state
