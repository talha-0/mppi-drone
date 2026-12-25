"""Turn results/summary.json into the Markdown tables used in the README.

    python summarize.py            # writes results/summary.md and prints it
"""
import glob
import json
import os
import sys

LABELS = [
    ("static_K1000", "Still pillars, K = 1000"),
    ("static_K20", "Still pillars, K = 20"),
    ("moving_K1000", "Moving pillars, K = 1000"),
    ("moving_K20", "Moving pillars, K = 20"),
    ("moving_K1000_frozen", "Moving pillars, K = 1000, rollouts assume pillars stand still"),
    ("static_K1000_open", "Still pillars, K = 1000, gate held open"),
    ("static_K20_open", "Still pillars, K = 20, gate held open"),
]


def f(v, fmt="%.2f"):
    return "n/a" if v is None else fmt % v


def main(results="results"):
    s = json.load(open(os.path.join(results, "summary.json")))
    c, m = s["conditions"], s["meta"]
    out = ["Backend: %s%s. %d seeds per condition (0 to %d). Total wall time %.0f s." % (
        m["device"]["backend"], " on " + m["device"]["gpu"] if m["device"].get("gpu") else "",
        m["seeds"], m["seeds"] - 1, m["wall_time_s"]), ""]
    out += ["| Condition | Through gate | Crashed | Shut out | Time to gate, mean (min to max) | "
            "Smallest clearance, worst run | Rollouts that hit, mean | Mean change in commanded accel per step |",
            "|---|---|---|---|---|---|---|---|"]
    for key, label in LABELS:
        r = c[key]
        tt = "n/a" if r["time_to_gate_mean"] is None else "%.2f s (%.2f to %.2f)" % (
            r["time_to_gate_mean"], r["time_to_gate_min"], r["time_to_gate_max"])
        out.append("| %s | %d / %d | %d | %d | %s | %s | %.1f %% | %.2f m/s^2 |" % (
            label, r["through"], r["runs"], r["crashed"], r["shut_out"], tt,
            f(r["min_clearance_worst_through"], "%.2f m"), 100 * r["mean_hit_fraction"],
            r["mean_accel_change"]))
    out += ["", "Smallest clearance is over runs that got through the gate; n/a means none did.", ""]
    timing = sorted(glob.glob(os.path.join(results, "timing_*.json")))
    if timing:
        ts = [json.load(open(p)) for p in timing]
        ks = list(ts[0]["ms_per_step"].keys())
        out += ["| Time per control step (median) | " + " | ".join("K = %s" % k for k in ks) + " |",
                "|---|" + "---|" * len(ks)]
        for t in ts:
            d = t["device"]
            name = "%s, %s" % (d["backend"], d.get("gpu") or "%s CPU, %d cores" % (d.get("cpu", d["machine"]), d.get("cores", 0)))
            out.append("| %s | " % name + " | ".join(
                "%.1f ms" % t["ms_per_step"][k] if k in t["ms_per_step"] else "n/a" for k in ks) + " |")
    text = "\n".join(out) + "\n"
    open(os.path.join(results, "summary.md"), "w").write(text)
    print(text)


if __name__ == "__main__":
    main(*sys.argv[1:])
