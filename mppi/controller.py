"""MPPI (Model Predictive Path Integral) controller for a point-mass drone.

One call to `MPPI.step` does the whole loop for one control step:

    1. sample K noisy copies of the current plan
    2. fly each copy forward through the model for H steps and add up its cost
    3. weight each copy by exp(-cost / lambda), normalise
    4. move the plan by the weighted sum of the noise

The rollouts run on numpy (CPU) or cupy (NVIDIA GPU). The noise is always
drawn with numpy from the seed, so both backends see the same samples.
"""
from dataclasses import dataclass
import os
import numpy as np


def get_backend(name=None):
    """Return the array module: numpy, or cupy when MPPI_BACKEND=cupy."""
    name = name or os.environ.get("MPPI_BACKEND", "numpy")
    if name == "cupy":
        import cupy
        return cupy
    return np


def to_numpy(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


@dataclass
class Params:
    dt: float = 0.05            # control period, 20 Hz
    horizon: int = 40           # steps looked ahead (2.0 s)
    samples: int = 1000         # K, rollouts per control step
    sigma: float = 5.0          # std of the acceleration noise, m/s^2
    lam: float = 0.5            # temperature lambda
    a_max: float = 10.0         # acceleration limit, m/s^2
    drag: float = 0.6           # linear drag, 1/s
    w_progress: float = 1.0     # reward per metre closer to the goal point
    w_hit: float = 1000.0       # one-off cost when a rollout hits something
    w_near: float = 4.0         # cost for flying inside the safety margin
    margin: float = 0.6         # safety margin, m
    w_effort: float = 0.002     # cost on squared acceleration
    predict_pillars: bool = True  # False: rollouts assume pillars stay put


def clip_norm(a, a_max, xp=np):
    n = xp.sqrt((a * a).sum(axis=-1, keepdims=True))
    return a * xp.minimum(1.0, a_max / xp.maximum(n, 1e-9))


def dynamics(pos, vel, acc, p):
    """Point mass with linear drag, semi-implicit Euler."""
    vel = vel + (acc - p.drag * vel) * p.dt
    pos = pos + vel * p.dt
    return pos, vel


class MPPI:
    def __init__(self, scene, params, seed, xp=None):
        self.scene = scene
        self.p = params
        self.xp = xp if xp is not None else get_backend()
        self.rng = np.random.default_rng(seed)
        plan = np.zeros((params.horizon, 2))
        plan[:, 1] = 2.0  # start by gently pushing forward
        self.plan = self.xp.asarray(plan)

    def rollouts(self, pos, vel, t, controls):
        """Fly `controls` (K, H, 2) forward from one state.

        Returns cost (K,), paths (K, H+1, 2) and hit_step (K,), the horizon
        index at which each rollout hit something (H + 1 if it never did).
        """
        p, sc, xp = self.p, self.scene, self.xp
        K, H = controls.shape[0], controls.shape[1]
        ps = xp.tile(xp.asarray(pos, dtype=xp.float64), (K, 1))
        vs = xp.tile(xp.asarray(vel, dtype=xp.float64), (K, 1))
        cost = xp.zeros(K)
        alive = xp.ones(K, dtype=bool)
        hit_step = xp.full(K, H + 1)
        paths = xp.empty((K, H + 1, 2))
        paths[:, 0] = ps
        goal = xp.asarray(sc.goal)
        dist = xp.sqrt(((ps - goal) ** 2).sum(axis=1))
        for h in range(H):
            new_ps, new_vs = dynamics(ps, vs, controls[:, h], p)
            th = t + (h + 1) * p.dt
            clear = sc.clearance(new_ps, th, None if p.predict_pillars else t, xp)
            hit = alive & (clear < 0.0)
            cost += hit * p.w_hit
            hit_step = xp.where(hit, h + 1, hit_step)
            still = alive & ~hit
            new_dist = xp.sqrt(((new_ps - goal) ** 2).sum(axis=1))
            cost += still * (
                -p.w_progress * (dist - new_dist)
                + p.w_near * xp.maximum(0.0, p.margin - clear) ** 2
                + p.w_effort * (controls[:, h] ** 2).sum(axis=1) * p.dt
            )
            # a rollout that has hit something stays at the point of impact
            ps = xp.where(alive[:, None], new_ps, ps)
            vs = xp.where(alive[:, None], new_vs, vs)
            dist = xp.where(alive, new_dist, dist)
            alive = still
            paths[:, h + 1] = ps
        return cost, paths, hit_step

    def step(self, pos, vel, t, capture=0):
        """One MPPI update. Returns the acceleration to apply (numpy) and a
        dict of what happened inside the step. With capture=N the dict also
        holds the first N rollouts for drawing."""
        p, xp = self.p, self.xp
        noise = xp.asarray(self.rng.normal(0.0, p.sigma, size=(p.samples, p.horizon, 2)))
        controls = clip_norm(self.plan[None] + noise, p.a_max, xp)
        noise = controls - self.plan[None]          # the noise that survived the limit

        cost, paths, hit_step = self.rollouts(pos, vel, t, controls)

        weights = xp.exp(-(cost - cost.min()) / p.lam)   # exp(-cost / lambda)
        weights = weights / weights.sum()                # normalise
        self.plan = self.plan + (weights[:, None, None] * noise).sum(axis=0)  # weighted sum
        self.plan = clip_norm(self.plan, p.a_max, xp)

        action = to_numpy(self.plan[0]).copy()
        info = {"n_hit": int((hit_step <= p.horizon).sum())}
        if capture:
            # the plan as a path, for drawing: roll the updated plan out once
            _, plan_path, _ = self.rollouts(pos, vel, t, self.plan[None])
            info["paths"] = to_numpy(paths[:capture]).astype(np.float32)
            info["hit_step"] = to_numpy(hit_step[:capture]).astype(np.int16)
            info["weights"] = to_numpy(weights[:capture]).astype(np.float32)
            info["plan_path"] = to_numpy(plan_path[0]).astype(np.float32)
        # receding horizon: drop the step about to be executed, repeat the last
        self.plan = xp.concatenate([self.plan[1:], self.plan[-1:]], axis=0)
        return action, info
