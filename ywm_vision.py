"""Synthetic orthographic camera with one intensity image and optional depth."""

import torch
import torch.nn.functional as F


class Scene:
    def __init__(self, seed, d, regime="wind"):
        if d not in (2, 3) or regime not in ("normal", "wind", "local"):
            raise ValueError("unsupported scene")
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
            dv += wind if self.regime == "wind" else wind * (p[:, :1] > 0)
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

    def __init__(self):
        self.state = None
        self.missed = 0

    def observe(self, image, depth=None, *, prior=None):
        mask = (image == F.max_pool2d(image[None, None], 3, 1, 1)[0, 0]) & (
            image > 0.35
        )
        peaks = mask.nonzero()
        peaks = peaks[image[mask].argsort(descending=True)[:2]]
        detections = []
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
            detections.append(p)
        if self.state is None:
            if len(detections) != 2:
                raise ValueError("need two visible objects to initialize")
            p = torch.stack(sorted(detections, key=lambda x: x[0]))
            self.state = torch.cat([p, torch.zeros_like(p)], 1)
        else:
            p, v = self.state.chunk(2, -1)
            prediction = p + v if prior is None else prior.chunk(2, -1)[0]
            q = prediction.clone()
            self.missed += 2 - len(detections)
            if len(detections) == 2:
                z = torch.stack(detections)
                if (z.flip(0) - prediction).norm() < (z - prediction).norm():
                    z = z.flip(0)
                # Nearby peaks corrupt the subpixel fit. Rely on dynamics there.
                if prior is None or (z[0, :2] - z[1, :2]).norm() > 0.135:
                    q = z if prior is None else prediction + 0.8 * (z - prediction)
            elif detections and (
                prior is None or (prediction[0, :2] - prediction[1, :2]).norm() > 0.135
            ):
                q[(prediction - detections[0]).norm(dim=1).argmin()] = detections[0]
            self.state = torch.cat([q, q - p], 1)
        return self.state


def command(text):
    tasks = {
        "跟踪右侧物体": "follow",
        "跟踪右侧物体的镜像": "mirror",
        "follow the right object": "follow",
        "mirror the right object": "mirror",
    }
    return tasks[text.strip().lower()]
