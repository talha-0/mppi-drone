"""Build the GitHub Pages site in docs/ from the run logs.

    python build_site.py            # writes docs/index.html, copies the video and thumbnail

Every number on the page is read from results/summary.json and results/timing_*.json.
"""
import glob
import json
import os
import shutil

from mppi.scene import PILLARS
from mppi.sim import T_MAX

REPO = "https://github.com/talha-0/mppi-drone"
SITE = "https://talha-0.github.io/mppi-drone/"


def link_preview(src="media/thumbnail.png", dst="docs/preview.png"):
    """1200x630 picture for link previews: the scene from the thumbnail on the
    right, the title on the left."""
    from PIL import Image, ImageDraw
    from render_video import font, SS, PAPER, INK, CLEAR, HIT
    w, h = 1200 * SS, 630 * SS
    img = Image.new("RGB", (w, h), PAPER)
    scene = Image.open(src).convert("RGB").crop((0, 262, 1080, 1462))   # the course, without header and card
    sw = int(h * scene.width / scene.height)
    img.paste(scene.resize((sw, h), Image.LANCZOS), (w - sw, 0))
    d = ImageDraw.Draw(img)
    x = 64 * SS
    for i, line in enumerate(("A drone", "that plans", "by sampling")):
        d.text((x, (120 + i * 84) * SS), line, font=font("heavy", 76), fill=INK)
    d.text((x, 400 * SS), "MPPI controller in Python", font=font("demi", 34), fill=INK)
    d.text((x, 452 * SS), "orange rollouts hit a pillar", font=font("regular", 30), fill=HIT)
    d.text((x, 494 * SS), "teal rollouts stay clear", font=font("regular", 30), fill=CLEAR)
    img.resize((1200, 630), Image.LANCZOS).save(dst)

ROWS = [("Still pillars", "static_K1000"), ("Still pillars", "static_K20"),
        ("Moving pillars", "moving_K1000"), ("Moving pillars", "moving_K20"),
        ("Moving pillars", "moving_K1000_frozen"),
        ("Still pillars, gate held open", "static_K1000_open"),
        ("Still pillars, gate held open", "static_K20_open")]


def favicon():
    """The tab icon: a small top-down drone. SVG for browsers that take it,
    PNG copies drawn to match for the rest."""
    from PIL import Image, ImageDraw
    shutil.copy("site/favicon.svg", "docs/favicon.svg")
    paper, ink, teal = (244, 239, 230), (24, 34, 42), (10, 140, 132)
    n = 720                                   # draw large, then shrink
    k = n / 64.0
    img = Image.new("RGB", (n, n), paper)
    d = ImageDraw.Draw(img)
    for x, y in ((15, 15), (49, 15), (15, 49), (49, 49)):
        d.line([32 * k, 32 * k, x * k, y * k], fill=ink, width=int(5 * k))
    for x, y in ((15, 15), (49, 15), (15, 49), (49, 49)):
        d.ellipse([(x - 8) * k, (y - 8) * k, (x + 8) * k, (y + 8) * k], fill=paper, outline=ink, width=int(4 * k))
    d.ellipse([24 * k, 24 * k, 40 * k, 40 * k], fill=teal)
    img.resize((64, 64), Image.LANCZOS).save("docs/favicon.png")
    img.resize((180, 180), Image.LANCZOS).save("docs/favicon-180.png")


def main():
    s = json.load(open("results/summary.json"))
    c, m = s["conditions"], s["meta"]
    p, sc = m["params"], m["scene"]
    n = m["seeds"]

    rows = []
    for course, key in ROWS:
        r = c[key]
        k = "{:,}".format(r["K"]) + ("" if r["predicts_pillar_motion"] else ", no prediction")
        ok = ' class="n ok"' if r["through"] == r["runs"] else ' class="n"'
        bad = ' class="n bad"' if r["crashed"] else ' class="n"'
        tt = "%.1f s" % r["time_to_gate_mean"] if r["time_to_gate_mean"] is not None else "none"
        rows.append("    <tr><td>%s</td><td>%s</td><td%s><b>%d / %d</b></td><td%s><b>%d</b></td>"
                    "<td class=\"n\">%d</td><td class=\"n\">%s</td></tr>"
                    % (course, k, ok, r["through"], r["runs"], bad, r["crashed"], r["shut_out"], tt))

    a, b = c["static_K1000"], c["static_K20"]
    ao, bo = c["static_K1000_open"], c["static_K20_open"]
    mv, mv20, fr = c["moving_K1000"], c["moving_K20"], c["moving_K1000_frozen"]
    findings = [
        "<p><b>1,000 rollouts against 20.</b> On the still course, 1,000 rollouts got the drone through the "
        "gate in %d of %d runs. With 20 rollouts it got through in %d of %d and crashed in %d. "
        "With the gate held open, so that only flight time is measured, 20 rollouts reached the gate in "
        "%d of %d runs and took %.1f s on average against %.1f s for 1,000. The plan was also less steady: "
        "the commanded acceleration changed by %.1f m/s² per step on average with 20 rollouts and "
        "%.1f m/s² with 1,000.</p>"
        % (a["through"], n, b["through"], n, b["crashed"], bo["through"], n,
           bo["time_to_gate_mean"], ao["time_to_gate_mean"], b["mean_accel_change"], a["mean_accel_change"]),
        "<p><b>Moving pillars.</b> With every rollout predicting the pillar positions, 1,000 rollouts got "
        "through in %d of %d runs and 20 rollouts in %d of %d. When the same 1,000 rollouts assumed the "
        "pillars would stay where they are right now, the drone crashed in %d of %d runs.</p>"
        % (mv["through"], n, mv20["through"], n, fr["crashed"], n),
        "<p class=\"note\">The gate timing was set from the 1,000-rollout case: the doors close fully at "
        "%.0f s, the shortest of the round values I tried (12, 14, 16, 18 s) that the 1,000-rollout drone "
        "beat on every test seed. It was not chosen by looking at the 20-rollout results, but a different "
        "deadline would change how many 20-rollout runs make it, which is why the gate-held-open rows are "
        "there.</p>" % sc["gate_close_time"],
    ]

    timings = [json.load(open(f)) for f in sorted(glob.glob("results/timing_*.json"))]
    ks = list(timings[0]["ms_per_step"].keys())
    trows = ["    <tr><th>One control step, median</th>" +
             "".join('<th class="n">K = {:,}</th>'.format(int(k)) for k in ks) + "</tr>"]
    for t in timings:
        d = t["device"]
        name = "%s on %s" % (d["backend"], d["gpu"] + " GPU (Colab)" if d.get("gpu") else "%s CPU, %d cores%s" % (d.get("cpu", d["machine"]), d.get("cores", 0), " (Colab)" if d["machine"] == "x86_64" else ""))
        trows.append("    <tr><td>%s</td>" % name + "".join(
            '<td class="n">%.1f ms</td>' % t["ms_per_step"][k] for k in ks) + "</tr>")
    tnote = ("<p>The controller has to finish a step inside its %d ms control period to run in real time. "
             "The GPU version pays a fixed overhead on every step, so it only pulls ahead when K is large. "
             "For the K = 1,000 used here a laptop CPU is enough.</p>" % round(p["dt"] * 1000))

    dev = m["device"]
    fill = {
        "REPO": REPO,
        "SITE": SITE,
        "HZ": "%d" % round(1 / p["dt"]),
        "LOOK": "%.1f" % (p["horizon"] * p["dt"]),
        "W_HIT": "{:,}".format(int(p["w_hit"])),
        "SEEDS": str(n),
        "DEVICE": "a %s GPU on Google Colab" % dev["gpu"] if dev.get("gpu") else "a CPU with numpy",
        "ROWS": "\n".join(rows),
        "FINDINGS": "\n".join("  " + f for f in findings),
        "TIMING": "\n".join(trows),
        "TIMING_NOTE": "  " + tnote,
        "PARAMS_JSON": json.dumps({k: p[k] for k in (
            "dt", "horizon", "sigma", "lam", "a_max", "drag", "w_progress", "w_hit", "w_near",
            "margin", "w_effort")}),
        "SCENE_JSON": json.dumps({k: sc[k] for k in (
            "half_width", "gate_y", "gate_thickness", "gate_half_open", "gate_close_time", "drone_radius")}),
        "PILLARS_JSON": json.dumps([list(q) for q in PILLARS]),
        "TMAX": str(T_MAX),
    }
    html = open("site/template.html").read()
    for k, v in fill.items():
        html = html.replace("{{%s}}" % k, v)
    assert "{{" not in html, "unfilled placeholder"
    os.makedirs("docs", exist_ok=True)
    open("docs/index.html", "w").write(html)
    open("docs/.nojekyll", "w").write("")
    for f in ("mppi_drone.mp4", "thumbnail.png"):
        if os.path.exists(os.path.join("media", f)):
            shutil.copy(os.path.join("media", f), os.path.join("docs", f))
    if os.path.exists("media/thumbnail.png"):
        link_preview()
    favicon()
    print("wrote docs/index.html")


if __name__ == "__main__":
    main()
