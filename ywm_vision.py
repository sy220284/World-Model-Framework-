"""Synthetic orthographic camera with one intensity image and optional depth."""

import math
from ywm_state import Belief
import torch
import torch.nn.functional as F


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
        axis = torch.linspace(-3, 3, 129)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        p = self.x[:, : self.d]
        blobs = torch.exp(
            -((x - p[:, 0, None, None]) ** 2 + (y - p[:, 1, None, None]) ** 2) / 0.002
        )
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
        mask = (image == F.max_pool2d(image[None, None], 3, 1, 1)[0, 0]) & (
            image > 0.35
        )
        peaks = mask.nonzero()
        peaks = peaks[image[mask].argsort(descending=True)[: self.expected]]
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
