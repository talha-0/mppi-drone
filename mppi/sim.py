"""Closed-loop simulation: the controller flies the drone until it passes the
gate, hits something, or runs out of time."""
import numpy as np
from .controller import MPPI, dynamics, clip_norm

T_MAX = 16.0  # give up after this many seconds (the gate is shut by 14)


def run_episode(scene, params, seed, xp=None, capture=0):
    """Fly one episode. Returns (summary dict, per-step dict of arrays).

    outcome is one of:
      "through"   the drone passed the gate line inside the opening
      "crashed"   the drone itself touched a pillar, a wall or a gate door
      "shut_out"  time ran out with the drone still short of the gate
    """
    ctrl = MPPI(scene, params, seed, xp)
    pos = np.array(scene.start, dtype=float)
    vel = np.zeros(2)
    t = 0.0
    log = {k: [] for k in ("t", "x", "y", "vx", "vy", "ax", "ay", "n_hit",
                           "gate_time_left", "gate_half_opening", "clearance")}
    frames = []
    outcome = "shut_out"
    while t < T_MAX - 1e-9:
        action, info = ctrl.step(pos, vel, t, capture)
        clear = float(scene.clearance(pos, t))
        for k, v in zip(log, (t, pos[0], pos[1], vel[0], vel[1], action[0], action[1],
                              info["n_hit"], max(0.0, scene.gate_close_time - t),
                              scene.gate_half_opening(t), clear)):
            log[k].append(v)
        if capture:
            frames.append(info)
        # the real drone follows the same model the controller plans with
        pos, vel = dynamics(pos, vel, clip_norm(action, params.a_max), params)
        t += params.dt
        if float(scene.clearance(pos, t)) < 0.0:
            outcome = "crashed"
            break
        if pos[1] > scene.gate_y + scene.gate_thickness / 2.0 + scene.drone_radius:
            outcome = "through"
            break
    steps = {k: np.array(v) for k, v in log.items()}
    acc = np.stack([steps["ax"], steps["ay"]], axis=1)
    xy = np.stack([np.append(steps["x"], pos[0]), np.append(steps["y"], pos[1])], axis=1)
    summary = {
        "seed": seed,
        "outcome": outcome,
        "end_time": round(t, 3),
        "end_x": float(pos[0]),
        "end_y": float(pos[1]),
        "min_clearance": float(steps["clearance"].min()),
        "path_length": float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()),
        "mean_hit_fraction": float(steps["n_hit"].mean() / params.samples),
        "mean_accel_change": float(np.linalg.norm(np.diff(acc, axis=0), axis=1).mean()),
        "steps": len(steps["t"]),
    }
    if capture:
        steps["capture"] = {
            "paths": np.stack([f["paths"] for f in frames]),
            "hit_step": np.stack([f["hit_step"] for f in frames]),
            "weights": np.stack([f["weights"] for f in frames]),
            "plan_path": np.stack([f["plan_path"] for f in frames]),
            "end_pos": pos.copy(),
        }
    return summary, steps
