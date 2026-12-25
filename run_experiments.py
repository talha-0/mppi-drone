"""Run every experiment and write the logs to results/.

    python run_experiments.py                 # numpy on the CPU
    python run_experiments.py --timing-only   # just time one control step here
    MPPI_BACKEND=cupy python run_experiments.py   # rollouts on an NVIDIA GPU

Outputs
    results/runs.csv            one row per run (condition, seed, outcome, ...)
    results/steps_<cond>.csv    one row per control step of every run
    results/summary.json        the aggregated numbers quoted in the README
    results/timing_<backend>_<machine>.json  measured time per control step for several K
    results/capture/*.npz       rollouts of the runs shown in the video
"""
import argparse
import csv
import json
import os
import platform
import time
from dataclasses import asdict

import numpy as np

from mppi import Scene, Params, MPPI, run_episode, get_backend

# name: (moving pillars, K, rollouts predict pillar motion, gate closes)
CONDITIONS = {
    "static_K1000": (False, 1000, True, True),
    "static_K20": (False, 20, True, True),
    "moving_K1000": (True, 1000, True, True),
    "moving_K20": (True, 20, True, True),
    "moving_K1000_frozen": (True, 1000, False, True),
    # same static course with the gate held open, to time the flight itself
    "static_K1000_open": (False, 1000, True, False),
    "static_K20_open": (False, 20, True, False),
}
NEVER = 1e9                # gate_close_time used for "gate held open"
SHOWCASE_SEED = 0          # the seed drawn in the video, fixed before any run
CAPTURE_ROLLOUTS = 250     # rollouts stored per step for drawing
STEP_COLS = ["t", "x", "y", "vx", "vy", "ax", "ay", "n_hit",
             "gate_time_left", "gate_half_opening", "clearance"]


def device_info(xp):
    info = {"backend": xp.__name__, "python": platform.python_version(),
            "machine": platform.machine(), "numpy": np.__version__,
            "cpu": platform.processor() or platform.machine(), "cores": os.cpu_count()}
    try:  # a readable CPU name on macOS
        import subprocess
        name = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                              capture_output=True, text=True).stdout.strip()
        if name:
            info["cpu"] = name
    except Exception:
        pass
    if xp.__name__ == "cupy":
        dev = xp.cuda.Device(0)
        info["cupy"] = xp.__version__
        try:
            import subprocess
            info["gpu"] = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True).stdout.strip()
        except Exception:
            info["gpu"] = "device %d" % dev.id
    return info


def summarise(rows):
    out = {"runs": len(rows)}
    for o in ("through", "crashed", "shut_out"):
        out[o] = sum(r["outcome"] == o for r in rows)
    made = [r for r in rows if r["outcome"] == "through"]
    out["time_to_gate_mean"] = float(np.mean([r["end_time"] for r in made])) if made else None
    out["time_to_gate_min"] = float(np.min([r["end_time"] for r in made])) if made else None
    out["time_to_gate_max"] = float(np.max([r["end_time"] for r in made])) if made else None
    out["path_length_mean_through"] = float(np.mean([r["path_length"] for r in made])) if made else None
    out["min_clearance_mean_through"] = float(np.mean([r["min_clearance"] for r in made])) if made else None
    out["min_clearance_worst_through"] = float(np.min([r["min_clearance"] for r in made])) if made else None
    out["mean_hit_fraction"] = float(np.mean([r["mean_hit_fraction"] for r in rows]))
    out["mean_accel_change"] = float(np.mean([r["mean_accel_change"] for r in rows]))
    return out


def time_steps(xp, ks, reps=30):
    """Median wall time of one MPPI step for each K, on this backend."""
    out = {}
    scene = Scene()
    for k in ks:
        ctrl = MPPI(scene, Params(samples=k), 0, xp)
        pos, vel = np.array(scene.start, dtype=float), np.zeros(2)
        ts = []
        for i in range(reps + 3):
            t0 = time.perf_counter()
            ctrl.step(pos, vel, 0.0)
            if xp.__name__ == "cupy":
                xp.cuda.Stream.null.synchronize()
            ts.append(time.perf_counter() - t0)
        out[str(k)] = float(np.median(ts[3:]) * 1000.0)  # ms, first 3 are warm-up
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--out", default="results")
    ap.add_argument("--timing-ks", default="20,1000,10000,100000")
    ap.add_argument("--timing-only", action="store_true",
                    help="only measure time per control step on this machine")
    args = ap.parse_args()

    xp = get_backend()
    os.makedirs(os.path.join(args.out, "capture"), exist_ok=True)
    info = device_info(xp)
    print("backend:", info)

    timing = {"device": info, "unit": "ms per control step, median",
              "ms_per_step": time_steps(xp, [int(k) for k in args.timing_ks.split(",")])}
    print("timing:", timing["ms_per_step"])
    with open(os.path.join(args.out, "timing_%s_%s.json" % (xp.__name__, info["machine"])), "w") as f:
        json.dump(timing, f, indent=2)
    if args.timing_only:
        return

    all_rows, summary = [], {}
    t_start = time.time()
    for name, (moving, k, predict, closes) in CONDITIONS.items():
        scene = Scene(moving=moving) if closes else Scene(moving=moving, gate_close_time=NEVER)
        params = Params(samples=k, predict_pillars=predict)
        rows = []
        with open(os.path.join(args.out, "steps_%s.csv" % name), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["seed"] + STEP_COLS)
            for seed in range(args.seeds):
                cap = CAPTURE_ROLLOUTS if seed == SHOWCASE_SEED else 0
                s, steps = run_episode(scene, params, seed, xp, capture=cap)
                s = dict(condition=name, **s)
                rows.append(s)
                for i in range(len(steps["t"])):
                    w.writerow([seed] + ["%.5g" % steps[c][i] if c != "n_hit" else int(steps[c][i])
                                         for c in STEP_COLS])
                if cap:
                    c = steps["capture"]
                    np.savez_compressed(
                        os.path.join(args.out, "capture", "%s_seed%d.npz" % (name, seed)),
                        **{col: steps[col] for col in STEP_COLS}, **c)
        all_rows += rows
        summary[name] = summarise(rows)
        summary[name]["K"] = k
        summary[name]["moving_pillars"] = moving
        summary[name]["predicts_pillar_motion"] = predict
        summary[name]["gate_closes"] = closes
        summary[name]["showcase"] = rows[SHOWCASE_SEED]
        s = summary[name]
        print("%-22s through %2d  crashed %2d  shut out %2d  mean time %s"
              % (name, s["through"], s["crashed"], s["shut_out"],
                 "%.2f s" % s["time_to_gate_mean"] if s["time_to_gate_mean"] else "-"))

    with open(os.path.join(args.out, "runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    meta = {"device": info, "seeds": args.seeds, "showcase_seed": SHOWCASE_SEED,
            "params": asdict(Params()),
            "scene": {k: v for k, v in asdict(Scene()).items() if k not in ("pillars", "_cache")},
            "wall_time_s": round(time.time() - t_start, 1)}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"meta": meta, "conditions": summary}, f, indent=2)
    print("wrote", args.out, "in %.0f s" % (time.time() - t_start))


if __name__ == "__main__":
    main()
