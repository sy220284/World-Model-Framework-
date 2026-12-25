"""CPU two-body engine. Model, candidate and coordinate axes are independent."""

import numpy as np
from functools import lru_cache
import torch


class PairEngine:
    def __init__(self, rules):
        self.radius = np.array([r.radius for r in rules], float)[:, None, None]
        self.scales = np.array([r.scale for r in rules])[:, None, None, None]
        self.freq = np.array([r.frequency for r in rules])
        self.local = np.array([r.local for r in rules])[:, None, None, None]
        self.w = np.array(
            [(*r.weights, *([0.0] * (6 - len(r.weights)))) for r in rules]
        ).T[:, :, None, None, None]
        self.warm = None

    def predict(self, x, actions, tick=0, all_models=True):
        """x [batch,2,2*d], actions [batch,h,2,d], paths [models,batch,h,2,2*d]."""
        n = len(self.freq) if all_models else 1
        w = self.w[:, :n]
        phase = self.freq[:n, None] * np.arange(tick, tick + actions.shape[1])
        wind = (
            w[4] * np.cos(phase)[:, :, None, None]
            + w[5] * np.sin(phase)[:, :, None, None]
        )
        p, v = np.split(x[None], 2, axis=-1)
        out = []
        for i in range(actions.shape[1]):
            delta = p[:, :, 1] - p[:, :, 0]
            f = delta * np.exp(
                -self.radius[:n] * (delta * delta).sum(-1, keepdims=True)
            )
            z = np.tanh(self.scales[:n] * v[..., ::-1])
            field = wind[:, i : i + 1] * np.where(
                self.local[:n] & (p[..., :1] <= 0), 0, z
            )
            v = (
                w[0] * v
                + w[1] * actions[None, :, i]
                + w[2] * np.stack((f, -f), 2)
                - w[3] * p
                + field
            )
            p = p + v
            out.append(np.concatenate((p, v), axis=-1))
        return np.stack(out, 2)

    @staticmethod
    @lru_cache(maxsize=8)
    def response(h):
        t = np.arange(h)
        H = np.maximum(0, t[:, None] - t + 1.0)
        return np.linalg.solve(H.T @ H + 0.04 * np.eye(h), H.T)

    def plan(self, x, target, tick, rng, uncertain, proposal):
        """Bounded interception, then feedback tracking. Retain the incumbent sequence."""
        h, d = target.shape
        state = x.numpy().astype(float)
        goal = target.numpy()
        pos, vel = np.split(state[0], 2)
        prev = state[1, :d]
        # Solve the discrete stopping envelope per axis at several braking margins.
        margins = np.array([0.085, 0.1, 0.115, 0.13, 0.15, 0.18])[:, None]
        chase = []
        k = np.arange(1, 9)[:, None, None]
        # A learned velocity proposes an alternative target track; still score
        # every action against the same physical forecast.
        alternative = (
            goal
            if proposal is None
            else state[0, :d] + np.arange(1, h + 1)[:, None] * proposal.numpy()
        )
        references = np.stack([goal, goal, goal, goal, goal, alternative], axis=1)
        margins[-1] = 0.1

        for point in references:
            gap = prev - pos
            stopping = np.min(abs(gap) / k + margins * (k - 1) / 2, axis=0)
            desired = point - prev + np.sign(gap) * stopping
            u = np.clip(desired - vel, -0.1, 0.1)
            chase.append(u)
            vel = vel + u
            pos = pos + vel
            prev = point
        chase = np.stack(chase, 1)
        # Refine the feed-forward plan by correcting errors over the entire
        # trajectory rather than correcting only its first point.
        count = 48 if uncertain else 32
        # Account for damping and drift in the stopping envelope.
        # Estimate the natural accelerations on a first pass, then solve
        # forward with those accelerations as feed-forward offsets.
        pilot = np.zeros((len(chase), h, 2, d))
        pilot[:, :, 0] = chase
        paths = self.predict(state[None], pilot, tick, False)[0]
        velocities = np.concatenate(
            (np.broadcast_to(state[0, d:], (len(chase), 1, d)), paths[:, :, 0, d:]), 1
        )
        forces = np.diff(velocities, axis=1) - chase
        refined = []
        p0, v0 = np.split(state[0], 2)
        limits = np.array([0.092, 0.096, 0.100, 0.104, 0.108, 0.112])[:, None]
        for j in range(h):
            future = goal[j:]
            natural = np.cumsum(np.cumsum(forces[:, j:], axis=1), axis=1)
            periods = np.arange(1, len(future) + 1)[None, :, None]
            slopes = (
                (future - p0[:, None, :] - natural) / periods
                if p0.ndim == 2
                else (future - p0 - natural) / periods
            )
            high = (slopes + limits[:, None, :] * (periods - 1) / 2).min(1)
            low = (slopes - limits[:, None, :] * (periods - 1) / 2).max(1)
            speed = np.clip(slopes[:, 0], low, high)
            u = np.clip(speed - v0, -0.1, 0.1)
            refined.append(u)
            v0 = v0 + u + forces[:, j]
            p0 = p0 + v0
        refined = np.stack(refined, axis=1)
        mean = refined[2]
        scale = 0.055
        best = mean
        best_error = None
        for i in range(2):
            a = np.zeros((count, h, 2, d))
            u = a[:, :, 0]
            u[:] = mean + scale * rng.standard_normal(u.shape)
            u[: len(chase)] = chase
            u[17:23] = refined
            u[6] = best
            if self.warm is not None:
                length = min(h, len(self.warm))
                u[7, :length] = self.warm[:length]
            if best_error is not None:
                # Lower-triangular acceleration response gives one projected
                # correction to the best trajectory per spatial coordinate.
                response = self.response(h)
                correction = -(response @ best_error)
                u[13:17] = (
                    best + np.array([0.25, 0.5, 0.85, 1.0])[:, None, None] * correction
                )
            if proposal is not None:
                u[8] = chase[-1]
                u[8, 0] = proposal.numpy() - state[0, d:]
                u[9:13] = 0.5 * (u[9:13] + chase[-1])
            np.clip(u, -0.1, 0.1, out=u)
            paths = self.predict(state[None], a, tick, uncertain)
            err = paths[:, :, :, 0, :d] - goal
            dist = np.linalg.norm(err, axis=-1)
            cost = dist.sum(2) + 0.45 * dist[:, :, -1] + 0.01 * (u * u).sum((1, 2))
            dv = paths[:, :, -1, 0, d:] - paths[:, :, -1, 1, d:]
            cost += 0.55 * (dv * dv).sum(-1)
            score = cost.mean(0) + 0.25 * cost.std(0) if uncertain else cost[0]
            if not np.isfinite(score).all():
                raise ValueError("invalid forecast")
            idx = score.argmin()
            best = u[idx].copy()
            best_error = err[0, idx]
            elite = u[np.argpartition(score, 5)[:5]]
            mean = elite.mean(0)
            scale = np.maximum(elite.std(0), 0.004)
        self.warm = best[1:].copy()
        action = x.new_zeros((2, d))
        action[0] = torch.as_tensor(best[0])
        return action
