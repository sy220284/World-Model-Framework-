"""Connect validated programs to camera observations and action selection."""

import torch
from ywm_kernel import PairEngine
import numpy as np
from ywm_program import execute
from ywm_state import result
from ywm_vision import Scene, CameraTracker


def reference(program, x, last, age, h):
    # V2 outputs a desired displacement. V1 needs target coordinates per tick.
    d = x.shape[-1] // 2
    obs = dict(
        position=last[:d].expand(h, d),
        velocity=last[d:].expand(h, d),
        ego=x[0, :d].expand(h, d),
        offset=x.new_zeros(h, d),
        age=x.new_full((h, 1), float(age)),
        horizon=torch.arange(1, h + 1, dtype=x.dtype).reshape(h, 1),
    )
    return obs["ego"] + execute(program, obs)[0]


@torch.no_grad()
def trial(
    rule,
    alternatives,
    regime,
    seed,
    d,
    program=None,
    steps=12,
    trace=False,
    scene=None,
    weight=1.0,
    modules=None,
):
    if d not in (2, 3) or steps < 1 or not 0 <= weight <= 1:
        raise ValueError("invalid trial")
    scene = scene or Scene(seed, d, regime)
    tracker = CameraTracker()
    engine = PairEngine((rule, *alternatives))
    rng = np.random.default_rng(seed)
    risk_steps = 0
    recovery = []
    lost_at = None
    distances = []
    actions = []
    frames = []
    prior = None
    last = None
    failures = torch.zeros(2, dtype=torch.long)
    phases = []
    sample = None
    proposals = 0
    noise_floor = 0.0025
    for t in range(steps):
        frame = scene.frame(hide=t == 3)
        x = tracker.observe(*frame, prior=prior)
        b = tracker.belief
        # Ignore inferred pixels for the drift check. First velocity is unobserved.
        residual = 0.0
        if t > 1 and b.valid.any():
            errors = (prior[b.valid, :d] - x[b.valid, :d]).norm(dim=1)
            residual = float(errors.max())
            # Update the innovation scale on observed coordinates only.
            noise_floor = 0.9 * noise_floor + 0.1 * min(
                0.04, float(errors.mean()) / d**0.5
            )
            # A missed detection cannot confirm or clear an earlier innovation.
            failures[b.valid] = (failures[b.valid] + 1) * (errors > 0.08)
        drift = bool((failures >= 2).any())
        if drift or b.age.max() > 8:
            return dict(
                status="abstain",
                reason="drift" if drift else "lost",
                steps=t,
                success=False,
            )
        if b.valid[1]:
            last = x[1].clone()
        if not b.valid[1] and lost_at is None:
            lost_at = t
        if b.valid[1] and lost_at is not None:
            recovery.append(t - lost_at)
            lost_at = None
        uncertain = bool(alternatives) and (
            t < 2 or residual > max(0.008, 3 * noise_floor) or not b.valid.all()
        )
        risk_steps += int(uncertain)
        window = min(7 if (x[0, :d] - x[1, :d]).norm() > 0.45 else 4, steps - t)
        paths = engine.predict(
            x.numpy()[None].astype(float), np.zeros((1, window, 2, d)), t, uncertain
        )[:, 0, :, :, :d]
        spread = np.sqrt(
            (
                paths.var(0)
                + b.variance.numpy()[None, :, None]
                + noise_floor**2 * np.arange(1, window + 1)[:, None, None]
            ).sum(-1)
        ).max(1)
        h = max(1, int(np.cumprod(spread < 0.08).sum()))
        target = x.new_tensor(paths[0, :h, 1])
        # Close distance first, then track. Both arms share the same controller.
        phase = "move" if (x[0, :d] - x[1, :d]).norm() > 0.45 else "track"
        if program is not None and phase == "move":
            target = torch.lerp(
                target, reference(program, x, last, b.age[1], h), weight
            )
            if not torch.isfinite(target).all():
                return dict(
                    status="abstain", reason="invalid program", steps=t, success=False
                )
        proposal = None
        pixel = None
        if (modules or trace) and b.valid[1]:
            # Use the raw matched peak and optional metric depth. Never read
            # simulator coordinates or synthesize measurements during occlusion.
            pixel = torch.cat([tracker.pixels[1], x[1, 2:d]])
            if modules and sample is not None and h >= 2:
                from ywm_modules import camera_velocity

                proposal = camera_velocity(modules, pixel, sample, x, t, h)
                proposals += 1
            sample = (pixel, t, x[1, d:].clone(), bool(b.velocity_valid[1]))
        phases.append(phase)
        # In the capture region the first-step acceleration enters linearly.
        # Restrict exact one-step interception to small gaps to limit braking demand.
        adjustment = target[0].numpy() - paths[0, 0, 0]
        if (
            phase == "track"
            and abs(rule.weights[1]) > 1e-6
            and np.max(abs(adjustment / rule.weights[1])) <= 0.1
            and np.max(abs(x[1, :d].numpy() - x[0, :d].numpy())) <= 0.075
        ):
            a = x.new_zeros(2, d)
            a[0] = x.new_tensor(adjustment / rule.weights[1])
            engine.warm = None
            if proposal is not None:
                proposals -= 1
                proposal = None
        else:
            a = engine.plan(x, target, t, rng, uncertain, proposal)
        prior = x.new_tensor(
            engine.predict(
                x.numpy()[None].astype(float), a.numpy()[None, None], t, False
            )[0, 0, 0]
        )
        scene.step(a)
        actions.append(a)
        # Ground truth is used only for external scoring.
        distances.append(float((scene.x[0, :d] - scene.x[1, :d]).norm()))
        if trace:
            frames.append(
                dict(
                    tick=t,
                    observed=b.valid.tolist(),
                    evidence=b.evidence(),
                    velocity_valid=b.velocity_valid.tolist(),
                    peak=pixel.tolist() if pixel is not None else None,
                    age=b.age.tolist(),
                    confidence=b.confidence.tolist(),
                    status=b.status(3.0),
                    state=x.tolist(),
                    horizon=h,
                    spread=float(spread.max()),
                    innovation=residual,
                    noise_floor=noise_floor,
                    phase=phase,
                    target=target[-1].tolist(),
                    action=a[0].tolist(),
                    proposal=None if proposal is None else proposal.tolist(),
                )
            )
    return dict(
        status="executed",
        misses=tracker.missed,
        recovery=recovery,
        risk_steps=risk_steps,
        proposals=proposals,
        frames=frames,
        energy=float(torch.stack(actions).square().sum()),
        pursuit_ticks=phases.count("move"),
        **result(distances, float(scene.x[0, d:].norm()), 0, "track"),
    )


def paired(
    rule,
    alternatives,
    regime,
    program,
    seeds,
    weight=1.0,
    incumbent=0.0,
    incumbent_modules=None,
):
    seeds = tuple(seeds)
    return {
        str(d): [
            [
                trial(
                    rule,
                    alternatives,
                    regime,
                    s,
                    d,
                    program if w else None,
                    weight=w,
                    modules=incumbent_modules if arm == 0 else None,
                )
                for arm, w in enumerate((incumbent, weight))
            ]
            for s in seeds
        ]
        for d in (2, 3)
    }


def gate(rows):
    # Never compensate for a failed task with improvements in another dimension.
    if not rows or set(rows) != {"2", "3"}:
        return False
    for pairs in rows.values():
        if (
            not pairs
            or any(len(pair) != 2 for pair in pairs)
            or any(r["status"] != "executed" for pair in pairs for r in pair)
        ):
            return False
        old, new = zip(*pairs)
        if any(a["success"] and not b["success"] for a, b in pairs):
            return False
        if not any(r["success"] for r in new):
            return False
        for k in ("mean_distance", "final_distance"):
            if not sum(r[k] for r in new) < sum(r[k] for r in old):
                return False
    return True
