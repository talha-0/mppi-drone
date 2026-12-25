"""Render the vertical video and the thumbnail from the logged runs.

    python render_video.py            # writes media/mppi_drone.mp4 and media/thumbnail.png

Everything drawn or written on screen is read from results/summary.json and
results/capture/*.npz, which run_experiments.py produces. Needs ffmpeg on PATH.
"""
import argparse
import json
import os
import subprocess
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mppi import Scene

W, H, SS, FPS = 1080, 1920, 2, 30
PX = 86.0            # pixels per metre
DRONE_Y = 1170       # screen row the drone sits on
FRAMES_PER_STEP = 1.5

PAPER = (244, 239, 230)
FLOOR = (251, 248, 242)
GRID = (230, 223, 211)
INK = (24, 34, 42)
MUTED = (120, 124, 122)
PILLAR = (40, 54, 62)
PILLAR_RIM = (92, 108, 116)
HIT = (226, 84, 44)       # rollouts that hit something
CLEAR = (10, 140, 132)    # rollouts that stay clear
GATE = (214, 158, 20)
CARD = (255, 255, 255)

FONT_DIRS = ["/System/Library/Fonts", "/Library/Fonts", "/usr/share/fonts/truetype/dejavu"]
_fonts = {}


def font(kind, size):
    """kind: 'heavy', 'demi', 'regular' or 'mono'."""
    key = (kind, size)
    if key not in _fonts:
        choices = {
            "heavy": [("Avenir Next.ttc", 8), ("DejaVuSans-Bold.ttf", 0)],
            "demi": [("Avenir Next.ttc", 2), ("DejaVuSans-Bold.ttf", 0)],
            "regular": [("Avenir Next.ttc", 5), ("DejaVuSans.ttf", 0)],
            "mono": [("Menlo.ttc", 0), ("DejaVuSansMono.ttf", 0)],
        }[kind]
        for name, idx in choices:
            for d in FONT_DIRS:
                p = os.path.join(d, name)
                if os.path.exists(p):
                    _fonts[key] = ImageFont.truetype(p, size * SS, index=idx)
                    break
            if key in _fonts:
                break
        else:
            raise SystemExit("no usable font found for %s" % kind)
    return _fonts[key]


# ---------------------------------------------------------------- data

DATA, SUMMARY = {}, {}


def load(results):
    global SUMMARY
    SUMMARY = json.load(open(os.path.join(results, "summary.json")))
    seed = SUMMARY["meta"]["showcase_seed"]
    for cond in ("static_K1000", "static_K20", "moving_K1000"):
        z = np.load(os.path.join(results, "capture", "%s_seed%d.npz" % (cond, seed)))
        d = {k: z[k] for k in z.files}
        d["xy"] = np.vstack([np.stack([d["x"], d["y"]], axis=1), d["end_pos"][None]])
        d["scene"] = Scene(moving=SUMMARY["conditions"][cond]["moving_pillars"],
                           gate_close_time=SUMMARY["meta"]["scene"]["gate_close_time"])
        d["K"] = SUMMARY["conditions"][cond]["K"]
        d["row"] = SUMMARY["conditions"][cond]["showcase"]
        DATA[cond] = d


def outcome_text(cond):
    d = DATA[cond]
    row, sc = d["row"], d["scene"]
    if row["outcome"] == "through":
        return "Through the gate at %.1f s, %.1f s before it shuts" % (
            row["end_time"], sc.gate_close_time - row["end_time"])
    if row["outcome"] == "crashed":
        return "Crashed at %.1f s" % row["end_time"]
    return "No crash, but the gate shut with %.1f m to go" % (sc.gate_y - row["end_y"])


# ---------------------------------------------------------------- drawing

def S(v):
    return int(round(v * SS))


class Canvas:
    def __init__(self, cam_y):
        self.img = Image.new("RGB", (W * SS, H * SS), PAPER)
        self.d = ImageDraw.Draw(self.img, "RGBA")
        self.cam_y = cam_y

    def pt(self, x, y):
        return (S(W / 2 + x * PX), S(DRONE_Y - (y - self.cam_y) * PX))

    def text(self, xy, s, kind, size, fill, anchor="la"):
        self.d.text((S(xy[0]), S(xy[1])), s, font=font(kind, size), fill=fill, anchor=anchor)


def draw_course(c, scene, t):
    d, hw = c.d, scene.half_width
    y_top = c.cam_y + DRONE_Y / PX + 1
    y_bot = c.cam_y - (H - DRONE_Y) / PX - 1
    x0, _ = c.pt(-hw, 0)
    x1, _ = c.pt(hw, 0)
    d.rectangle([x0, 0, x1, H * SS], fill=FLOOR)
    for gy in range(int(np.floor(y_bot / 2)) * 2, int(y_top) + 2, 2):
        _, sy = c.pt(0, gy)
        d.line([x0, sy, x1, sy], fill=GRID, width=S(1.5))
        if gy % 10 == 0 and gy >= 0:
            c.text((W / 2 - hw * PX - 14, sy / SS), "%d m" % gy, "regular", 22, MUTED, "rm")
    for gx in range(-4, 5, 2):
        sx, _ = c.pt(gx, 0)
        d.line([sx, 0, sx, H * SS], fill=GRID, width=S(1.5))
    for x in (x0, x1):
        d.line([x, 0, x, H * SS], fill=INK, width=S(7))
    # gate: two doors sliding in from the walls
    half = scene.gate_half_opening(t)
    gx0, gy0 = c.pt(-hw, scene.gate_y + scene.gate_thickness / 2)
    gx1, gy1 = c.pt(hw, scene.gate_y - scene.gate_thickness / 2)
    pad = S(7)
    for a, b in ((gx0, c.pt(-half, 0)[0]), (c.pt(half, 0)[0], gx1)):
        if b > a:
            d.rounded_rectangle([a, gy0 - pad, b, gy1 + pad], radius=S(6), fill=GATE)
    c.text((W / 2, gy0 / SS - 34), "GATE", "demi", 24, GATE, "mm")
    # pillars
    centres = scene.pillar_centers(t)
    for (px, py), p in zip(centres, scene.pillars):
        if scene.moving:  # the track this pillar slides along
            lim = hw - p[2]
            a = c.pt(max(-lim, p[0] - p[3]), py)
            b = c.pt(min(lim, p[0] + p[3]), py)
            d.line([a, b], fill=(40, 54, 62, 60), width=S(3))
        cx, cy = c.pt(px, py)
        r = S(p[2] * PX)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=PILLAR)
        r2 = int(r * 0.62)
        d.ellipse([cx - r2, cy - r2, cx + r2, cy + r2], outline=PILLAR_RIM, width=S(2))


def draw_rollouts(c, d, step, mode, reveal=1.0):
    """mode: 'grey' (before scoring), 'colour', 'weighted' (opacity by weight)."""
    paths, hit_step, weights = d["paths"][step], d["hit_step"][step], d["weights"][step]
    n, hor = paths.shape[0], paths.shape[1] - 1
    few = d["K"] <= 50
    width = S(3.0 if few else 1.6)
    base = 190 if few else 70
    wmax = float(weights.max()) if weights.max() > 0 else 1.0
    last = max(1, int(round(reveal * hor)))
    for hits in (True, False):          # colliding ones first, clear ones on top
        for k in range(n):
            is_hit = hit_step[k] <= hor
            if is_hit != hits:
                continue
            end = min(last, int(hit_step[k])) if (is_hit and mode != "grey") else last
            pts = [c.pt(x, y) for x, y in paths[k, :end + 1]]
            if mode == "grey":
                col = (96, 104, 106, int(base * 0.8))
            else:
                alpha = base
                if mode == "weighted":
                    alpha = 0 if is_hit else int(30 + 225 * min(1.0, weights[k] / wmax) ** 0.5)
                col = (HIT if is_hit else CLEAR) + (alpha,)
            if col[3] > 0 and len(pts) > 1:
                c.d.line(pts, fill=col, width=width)
            if is_hit and mode == "colour" and end == hit_step[k]:
                x, y = pts[-1]
                r = S(4.5 if few else 3)
                c.d.ellipse([x - r, y - r, x + r, y + r], fill=HIT + (230,))


def draw_plan(c, d, step):
    pts = [c.pt(x, y) for x, y in d["plan_path"][step]]
    c.d.line(pts, fill=PAPER, width=S(11), joint="curve")
    c.d.line(pts, fill=INK, width=S(5), joint="curve")


def draw_trail(c, d, idx):
    i = int(idx)
    pts = [c.pt(x, y) for x, y in d["xy"][:i + 1]] + [c.pt(*drone_pos(d, idx))]
    if len(pts) > 1:
        c.d.line(pts, fill=INK + (150,), width=S(4), joint="curve")


def drone_pos(d, idx):
    i = min(int(idx), len(d["xy"]) - 2)
    f = min(1.0, idx - i)
    return d["xy"][i] * (1 - f) + d["xy"][i + 1] * f


def draw_drone(c, pos, ghost=False):
    cx, cy = c.pt(*pos)
    arm = S(21)
    col = INK if not ghost else CLEAR
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        c.d.line([cx, cy, cx + dx * arm, cy + dy * arm], fill=col, width=S(5))
        r = S(11)
        c.d.ellipse([cx + dx * arm - r, cy + dy * arm - r, cx + dx * arm + r, cy + dy * arm + r],
                    fill=PAPER, outline=col, width=S(3))
    r = S(10)
    c.d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)


def draw_minimap(c, d, idx, t, ref=None):
    """Thin course strip on the right: where the drone is along the corridor."""
    sc = d["scene"]
    x, top, bot = 1036, 420, 1400
    c.d.line([S(x), S(top), S(x), S(bot)], fill=(24, 34, 42, 70), width=S(3))
    c.d.line([S(x - 12), S(top), S(x + 12), S(top)], fill=GATE, width=S(5))

    def row(y):
        return bot - (bot - top) * min(1.0, max(0.0, y / sc.gate_y))
    if ref is not None:
        ry = row(ref)
        c.d.ellipse([S(x - 9), S(ry - 9), S(x + 9), S(ry + 9)], outline=CLEAR, width=S(3))
    dy = row(drone_pos(d, idx)[1])
    c.d.ellipse([S(x - 8), S(dy - 8), S(x + 8), S(dy + 8)], fill=INK)


FORMULA = ["cost_k = fly(plan + noise_k)",
           "w_k    = exp(−cost_k / λ) / Σ exp(−cost_j / λ)",
           "plan   ← plan + Σ w_k · noise_k"]


def draw_header(c, title, sub, tag=None):
    c.d.rectangle([0, 0, W * SS, S(250)], fill=PAPER + (238,))
    for i in range(60):
        c.d.rectangle([0, S(250 + i), W * SS, S(251 + i)], fill=PAPER + (int(238 * (1 - i / 60)),))
    c.text((54, 78), title, "heavy", 62, INK)
    f = font("regular", 34)
    words, lines, cur = sub.split(), [], ""
    for w in words:                      # wrap the subtitle to the frame
        trial = (cur + " " + w).strip()
        if f.getlength(trial) > (W - 108) * SS and cur:
            lines.append(cur)
            cur = w
        else:
            cur = trial
    lines.append(cur)
    for i, line in enumerate(lines[:2]):
        c.text((56, 160 + i * 44), line, "regular", 34, (60, 70, 76))
    if tag:
        tw = font("demi", 24).getlength(tag) / SS
        c.d.rounded_rectangle([S(W - 54 - tw - 28), S(34), S(W - 54), S(72)], radius=S(19), fill=INK)
        c.text((W - 54 - 14, 53), tag, "demi", 24, PAPER, "rm")


def draw_card(c, d, step, t, formula_line=None, counter=True, drawn_note=True):
    sc, K = d["scene"], d["K"]
    x0, x1, y0, y1 = 40, W - 40, 1462, 1884
    c.d.rounded_rectangle([S(x0), S(y0), S(x1), S(y1)], radius=S(26), fill=CARD + (244,),
                          outline=(24, 34, 42, 40), width=S(2))
    L, R = x0 + 34, x1 - 34
    c.text((L, y0 + 24), "ROLLOUTS THIS STEP", "demi", 22, MUTED)
    note = "K = {:,}".format(K)
    if drawn_note and K > d["paths"].shape[1]:
        note += "   ({:,} drawn)".format(d["paths"].shape[1])
    c.text((R, y0 + 24), note, "demi", 22, MUTED, "ra")
    n_hit = int(d["n_hit"][step]) if counter else 0
    by0, by1 = y0 + 62, y0 + 90
    split = L + (R - L) * n_hit / K
    c.d.rounded_rectangle([S(L), S(by0), S(R), S(by1)], radius=S(14),
                          fill=CLEAR if counter else (200, 200, 198))
    if counter and n_hit:
        c.d.rounded_rectangle([S(L), S(by0), S(max(split, L + 28)), S(by1)], radius=S(14), fill=HIT)
    if counter:
        c.text((L, y0 + 100), "{:,}".format(n_hit), "heavy", 50, HIT)
        nw = font("heavy", 50).getlength("{:,}".format(n_hit)) / SS
        c.text((L + nw + 14, y0 + 124), "hit something", "regular", 28, (60, 70, 76))
        c.text((R, y0 + 100), "{:,}".format(K - n_hit), "heavy", 50, CLEAR, "ra")
        cw = font("heavy", 50).getlength("{:,}".format(K - n_hit)) / SS
        c.text((R - cw - 14, y0 + 124), "stay clear", "regular", 28, (60, 70, 76), "ra")
    else:
        c.text((L, y0 + 112), "not scored yet", "regular", 30, MUTED)
    # gate countdown
    gy = y0 + 190
    left = max(0.0, sc.gate_close_time - t)
    c.text((L, gy), "GATE SHUTS IN", "demi", 22, MUTED)
    c.text((L + 196, gy - 13), "%.1f s" % left, "heavy", 36, GATE if left > 0 else HIT)
    bx0 = L + 350
    c.d.rounded_rectangle([S(bx0), S(gy + 4), S(R), S(gy + 18)], radius=S(7), fill=(236, 231, 222))
    frac = left / sc.gate_close_time
    if frac > 0:
        c.d.rounded_rectangle([S(bx0), S(gy + 4), S(bx0 + max(14, (R - bx0) * frac)), S(gy + 18)],
                              radius=S(7), fill=GATE)
    c.d.line([S(L), S(y0 + 246), S(R), S(y0 + 246)], fill=(24, 34, 42, 30), width=S(2))
    # the three-line weight update
    for i, line in enumerate(FORMULA):
        yy = y0 + 270 + i * 48
        on = formula_line is None or formula_line == i
        if formula_line == i:
            c.d.rounded_rectangle([S(L - 14), S(yy - 6), S(R + 14), S(yy + 38)], radius=S(8),
                                  fill=(10, 140, 132, 34))
        c.text((L, yy), line, "mono", 27, INK if on else (176, 178, 176))


def render(spec):
    d = DATA[spec["cond"]]
    idx = spec["idx"]
    step = min(int(idx), len(d["t"]) - 1)
    dt = SUMMARY["meta"]["params"]["dt"]
    t = idx * dt
    pos = drone_pos(d, idx)
    c = Canvas(cam_y=pos[1])
    draw_course(c, d["scene"], t)
    draw_trail(c, d, idx)
    mode = spec.get("mode", "colour")
    if mode != "none":
        draw_rollouts(c, d, step, mode, spec.get("reveal", 1.0))
    if spec.get("plan", True):
        draw_plan(c, d, step)
    draw_drone(c, pos)
    draw_minimap(c, d, idx, t, spec.get("ref"))
    draw_header(c, spec["title"], spec["sub"], spec.get("tag"))
    draw_card(c, d, step, t, spec.get("formula"), counter=(mode != "grey"))
    if spec.get("table"):
        draw_table(c, spec.get("fade", 1.0))
    return c.img.resize((W, H), Image.LANCZOS).tobytes()


def draw_table(c, fade):
    c.d.rectangle([0, 0, W * SS, H * SS], fill=PAPER + (int(236 * fade),))
    if fade < 0.6:
        return
    n = SUMMARY["meta"]["seeds"]
    cond = SUMMARY["conditions"]
    c.text((54, 250), "What the runs showed", "heavy", 62, INK)
    c.text((56, 334), "%d runs per row, each with a different random seed" % n, "regular", 32, (60, 70, 76))
    rows = [("Still pillars", "1,000 rollouts", "static_K1000"),
            ("Still pillars", "20 rollouts", "static_K20"),
            ("Moving pillars", "1,000 rollouts", "moving_K1000"),
            ("Moving pillars", "20 rollouts", "moving_K20"),
            ("Moving pillars", "1,000, no prediction", "moving_K1000_frozen")]
    y = 440
    c.text((56, y), "COURSE / ROLLOUTS", "demi", 22, MUTED)
    c.text((580, y), "THROUGH", "demi", 22, MUTED, "ma")
    c.text((750, y), "CRASHED", "demi", 22, MUTED, "ma")
    c.text((W - 56, y), "TIME TO GATE", "demi", 22, MUTED, "ra")
    y += 50
    for a, b, key in rows:
        s = cond[key]
        c.d.line([S(56), S(y - 8), S(W - 56), S(y - 8)], fill=(24, 34, 42, 40), width=S(2))
        c.text((56, y + 4), a, "regular", 26, MUTED)
        c.text((56, y + 40), b, "demi", 36, INK)
        c.text((580, y + 30), "%d / %d" % (s["through"], s["runs"]), "heavy", 40,
               CLEAR if s["through"] == s["runs"] else INK, "ma")
        c.text((750, y + 30), "%d" % s["crashed"], "heavy", 40, HIT if s["crashed"] else MUTED, "ma")
        tt = "%.1f s" % s["time_to_gate_mean"] if s["time_to_gate_mean"] else "none"
        c.text((W - 56, y + 30), tt, "heavy", 40, INK if s["time_to_gate_mean"] else MUTED, "ra")
        y += 118
    c.d.line([S(56), S(y - 8), S(W - 56), S(y - 8)], fill=(24, 34, 42, 40), width=S(2))
    o1, o20 = cond["static_K1000_open"], cond["static_K20_open"]
    lines = ["Time to gate is the mean over runs that got through.",
             "With the gate held open, the same course took %.1f s with" % o1["time_to_gate_mean"],
             "1,000 rollouts and %.1f s with 20." % o20["time_to_gate_mean"],
             "",
             "Simulation only: a point-mass drone that follows",
             "its own model exactly. Code and logs are in the repo."]
    for i, line in enumerate(lines):
        c.text((56, y + 26 + i * 44), line, "regular", 31, (60, 70, 76))


# ---------------------------------------------------------------- timeline

def pick_explainer_step(d):
    """First step after 1.5 s where 30-60 % of all rollouts hit something."""
    K = d["K"]
    for i in range(len(d["t"])):
        if d["t"][i] >= 1.5 and 0.30 <= d["n_hit"][i] / K <= 0.60:
            return i
    return int(np.argmax(d["n_hit"]))


def timeline():
    p = SUMMARY["meta"]["params"]
    hz, look = round(1 / p["dt"]), p["horizon"] * p["dt"]
    frames = []

    def play(cond, a, b, title, sub, fps_per_step=FRAMES_PER_STEP, **kw):
        n = max(1, int(round((b - a) * fps_per_step)))
        for i in range(n):
            frames.append(dict(cond=cond, idx=a + (b - a) * i / n, title=title, sub=sub, **kw))

    def hold(cond, idx, n, title, sub, **kw):
        for i in range(n):
            frames.append(dict(cond=cond, idx=idx, title=title, sub=sub, **kw))

    # 1. static course, K = 1000, with the step-by-step explanation in the middle
    c1 = "static_K1000"
    d1 = DATA[c1]
    K1 = "{:,}".format(d1["K"])
    n1 = len(d1["t"])
    f = pick_explainer_step(d1)
    t1 = "%s rollouts per step" % K1
    hold(c1, 0, 54, "MPPI: plan by sampling",
         "A drone, a corridor of pillars, and a gate that is sliding shut")
    play(c1, 0, f, t1, "It replans %d times a second, looking %.1f s ahead each time" % (hz, look))
    for i in range(66):
        frames.append(dict(cond=c1, idx=f, mode="grey", reveal=min(1.0, (i + 1) / 40), plan=False,
                           title="1. Sample", formula=0,
                           sub="Copy the current plan %s times and add random noise to each copy" % K1))
    hold(c1, f, 72, "2. Roll out", "Fly every copy %.1f s ahead in the model. %s of them hit something"
         % (look, "{:,}".format(int(d1["n_hit"][f]))), plan=False, formula=0)
    hold(c1, f, 72, "3. Weight", "Weight = exp(−cost / λ). A hit costs %d, so those weights are about zero"
         % p["w_hit"], mode="weighted", plan=False, formula=1)
    hold(c1, f, 60, "4. Update", "The new plan is the old plan plus the weighted sum of the noise",
         mode="weighted", formula=2)
    play(c1, f, n1, t1, "Then it flies one step of that plan and does it all again")
    hold(c1, n1, 40, t1, outcome_text(c1), mode="none", plan=False)

    # 2. same course, K = 20, with the K = 1000 run marked on the side strip
    c2 = "static_K20"
    d2 = DATA[c2]
    n2 = len(d2["t"])
    t2 = "Same course, %d rollouts" % d2["K"]
    cut = min(n1, n2)

    def ref(idx):
        return float(drone_pos(d1, min(idx, n1))[1])
    n = int(round(cut * FRAMES_PER_STEP))
    for i in range(n):
        idx = cut * i / n
        frames.append(dict(cond=c2, idx=idx, title=t2, ref=ref(idx),
                           sub="Same drone, same cost, same seed. The ring on the right is the %s-rollout run" % K1))
    if n2 > cut:
        n = max(1, int(round((n2 - cut) * 0.3)))
        for i in range(n):
            idx = cut + (n2 - cut) * i / n
            frames.append(dict(cond=c2, idx=idx, title=t2, ref=ref(idx), tag="5x speed",
                               sub="The %s-rollout run is already through" % K1))
    hold(c2, n2, 54, t2, outcome_text(c2), mode="none", plan=False, ref=ref(n2))

    # 3. moving pillars, K = 1000
    c3 = "moving_K1000"
    d3 = DATA[c3]
    n3 = len(d3["t"])
    t3 = "Now the pillars move"
    play(c3, 0, n3, t3, "Each rollout predicts where every pillar will be over the next %.1f s" % look)
    hold(c3, n3, 40, t3, outcome_text(c3), mode="none", plan=False)

    # 4. results table over the last frame
    for i in range(190):
        frames.append(dict(cond=c3, idx=n3, title=t3, sub=outcome_text(c3), mode="none", plan=False,
                           table=True, fade=min(1.0, (i + 1) / 12)))
    thumb = dict(cond=c1, idx=f, title="%s rollouts per step" % K1, formula=None,
                 sub="Orange rollouts hit something. Teal ones stay clear.")
    return frames, thumb


def _init(results):
    load(results)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="media")
    ap.add_argument("--preview", default="", help="comma list of frame numbers to save as PNG instead")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    load(args.results)
    frames, thumb = timeline()
    print("%d frames, %.1f s" % (len(frames), len(frames) / FPS))

    Image.frombytes("RGB", (W, H), render(thumb)).save(os.path.join(args.out, "thumbnail.png"))
    if args.preview:
        os.makedirs(os.path.join(args.out, "frames"), exist_ok=True)
        for n in args.preview.split(","):
            n = int(n) if int(n) >= 0 else len(frames) + int(n)
            Image.frombytes("RGB", (W, H), render(frames[n])).save(
                os.path.join(args.out, "frames", "frame_%05d.png" % n))
        return

    out = os.path.join(args.out, "mppi_drone.mp4")
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "%dx%d" % (W, H), "-r", str(FPS), "-i", "-",
         "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    with Pool(args.workers, initializer=_init, initargs=(args.results,)) as pool:
        for i, buf in enumerate(pool.imap(render, frames, chunksize=4)):
            ff.stdin.write(buf)
            if i % 150 == 0:
                print("frame", i, flush=True)
    ff.stdin.close()
    ff.wait()
    print("wrote", out)


if __name__ == "__main__":
    main()
