import gzip
import io
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches
import matplotlib.ticker
import numpy as np
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageOps
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform

import phase_2_xgboost as p2
import phase_3 as p3
import prepare_pairwise as pp

BLUE, AQUA, ORANGE = "#257de0", "#00b894", "#f47230"
INK, INK_2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
ORDINAL = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
ROUTE_COLOURS = plt.get_cmap("tab20").colors
OVERLAY_WIDTH = 1600
STAGE_SCALE = 0.5
STAGE_DPI = 100
EDGE_HOLD_UNITS = 4.0
VOLUME_CATEGORY_ID = 1
CLASS_COLOURS = {"jug": "#2a78d6", "crimp": "#eb6834", "sloper": "#1baf7a", "pinch": "#eda100",
                 "edge": "#e87ba4", "pocket": "#8f5fd8", "foot": "#00b5c8"}

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 200,
})


def save(fig, out, name):
    fig.savefig(os.path.join(out, name), bbox_inches="tight")
    plt.close(fig)


def bar_label(ax, x, y, text, dy=0.02):
    ax.text(x, y + dy, text, ha="center", va="bottom", fontsize=9, color=INK)


def ci_err(v, ci):
    return [[max(v - ci[0], 0)], [max(ci[1] - v, 0)]]


def fig_stage_summary(out, s):
    s1, s2, s3 = s["stage_1"], s["stage_2"], s["stage_3"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), gridspec_kw={"width_ratios": [4, 2.3, 3.3]})
    for ax in axes:
        ax.set_ylim(0, 1.08)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))

    ax = axes[0]
    vals = [s1["localization"]["precision"], s1["localization"]["recall"],
            s1["type_accuracy_on_matched"], s1["class_aware"]["f1"]]
    labels = ["Precision", "Recall", "Type accuracy\n(found holds)", "F1, location\n+ type"]
    ax.bar(range(4), vals, width=0.6, color=ORANGE)
    for i, v in enumerate(vals):
        bar_label(ax, i, v, f"{v:.0%}")
    ax.set_xticks(range(4), labels)
    ax.set_title(f"1 · Hold detection\n{s1['n_gt']} labelled holds", loc="left")

    ax = axes[1]
    rows = [("Labelled\nholds", s2["gt_holds"], BLUE), ("Detected\nholds", s2["pipeline"], ORANGE)]
    for i, (lab, r, c) in enumerate(rows):
        ax.bar(i, r["micro"], width=0.6, color=c, yerr=ci_err(r["micro"], r["micro_ci"]),
               error_kw={"ecolor": INK_2, "capsize": 3, "lw": 1})
        bar_label(ax, i, r["micro_ci"][1], f"{r['micro']:.0%}\n{r['n_recovered']}/{r['n_routes']}")
    ax.set_xticks(range(2), [r[0] for r in rows])
    ax.set_title(f"2 · Routes recovered\nIoU ≥ {s['route_iou']}", loc="left")

    ax = axes[2]
    rows = [("Labelled\nroutes", s3["gt_routes"]["all"], BLUE),
            ("Phase 2 routes,\nlabelled holds", s3["phase_2_on_gt_holds"]["matched"], AQUA),
            ("Full\npipeline", s3["pipeline"]["matched"], ORANGE)]
    for i, (lab, g, c) in enumerate(rows):
        ax.bar(i, g["within_1"], width=0.6, color=c, yerr=ci_err(g["within_1"], g["within_1_ci"]),
               error_kw={"ecolor": INK_2, "capsize": 3, "lw": 1})
        bar_label(ax, i, g["within_1_ci"][1], f"{g['within_1']:.0%}\nn={g['n']}")
    base = s3["baseline_median"]["within_1"]
    ax.axhline(base, color=INK_2, ls="--", lw=1)
    ax.text(-0.45, base + 0.015, f"always guess median grade: {base:.0%}", ha="left", va="bottom", fontsize=8.5,
            color=INK_2, bbox={"fc": "white", "ec": "none", "pad": 1})
    ax.set_xticks(range(3), [r[0] for r in rows])
    ax.set_title("3 · Grade within ±1 V\nroutes recovered at IoU ≥ 0.8", loc="left")

    fig.text(0.0, -0.04, "Blue: stage fed human labels.  Orange: fed the previous stage's output.  "
             "Error bars: 95% wall-bootstrap interval.", fontsize=9, color=INK_2)
    fig.tight_layout()
    save(fig, out, "stage_summary.png")


def fig_pipeline_falloff(out, s):
    s1, s2, s3 = s["stage_1"], s["stage_2"], s["stage_3"]
    stages = [
        ("1 · Hold detection", "F1, IoU ≥ 0.5", None, s1["localization"]["f1"], f"n={s1['n_gt']} holds"),
        ("2 · Route segmentation", f"routes recovered, IoU ≥ {s['route_iou']}", s2["gt_holds"]["micro"],
         s2["pipeline"]["micro"], f"n={s2['pipeline']['n_routes']} routes"),
        ("3 · Grade prediction", "grade within ±1 V", s3["gt_routes"]["all"]["within_1"],
         s3["pipeline"]["matched"]["within_1"], f"n={s3['pipeline']['matched']['n']} recovered routes"),
    ]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    w = 0.34
    for i, (name, metric, ideal, real, n) in enumerate(stages):
        xr = i + (w / 2 if ideal is not None else 0)
        if ideal is not None:
            xi = i - w / 2
            ax.bar(xi, ideal, width=w - 0.02, color=BLUE, alpha=0.35)
            ax.text(xi, ideal + 0.02, f"{ideal:.0%}", ha="center", va="bottom", fontsize=10, color=INK_2)
            d = (real - ideal) * 100
            top = max(ideal, real) + 0.1
            ax.plot([xi, xi, xr, xr], [ideal + 0.085, top, top, real + 0.085], color=INK_2, lw=0.9)
            ax.text(i, top + 0.012, f"{d:+.1f} pts".replace("-", "−"), ha="center", va="bottom", fontsize=10,
                    fontweight="bold", color=INK)
        ax.bar(xr, real, width=w - 0.02, color=ORANGE)
        ax.text(xr, real + 0.02, f"{real:.0%}", ha="center", va="bottom", fontsize=11, fontweight="bold")
        ax.text(i, -0.05, name, ha="center", va="top", fontsize=11, fontweight="bold")
        ax.text(i, -0.12, f"{metric}\n{n}", ha="center", va="top", fontsize=9, color=INK_2, linespacing=1.4)
    ax.set_ylim(0, 1.2)
    ax.set_xlim(-0.6, len(stages) - 0.4)
    ax.set_xticks([])
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.legend(handles=[matplotlib.patches.Patch(color=BLUE, alpha=0.35, label="fed human labels"),
                       matplotlib.patches.Patch(color=ORANGE, label="fed previous stage's output")],
              loc="upper right", bbox_to_anchor=(1, 1.08), ncol=2, fontsize=9.5)
    ax.set_title("Accuracy through the pipeline, 7 held-out walls", pad=22)
    fig.tight_layout()
    save(fig, out, "pipeline_falloff.png")


def fig_funnel(out, funnel):
    fig, ax = plt.subplots(figsize=(9, 3.4))
    n0 = funnel[0]["n"]
    y = np.arange(len(funnel))[::-1]
    for yi, f, c in zip(y, funnel, ORDINAL):
        ax.barh(yi, f["n"], height=0.62, color=c)
        ax.text(f["n"] + n0 * 0.01, yi, f"{f['n']}  ({f['n'] / n0:.0%})", va="center", fontsize=10)
    ax.set_yticks(y, [f["stage"] for f in funnel])
    ax.set_xlim(0, n0 * 1.18)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("routes")
    ax.set_title("Where gradeable routes are lost, full pipeline")
    fig.tight_layout()
    save(fig, out, "route_funnel.png")


def fig_hold_confusion(out, s1):
    names = s1["confusion"]["classes"]
    cm = np.array(s1["confusion"]["matrix"], dtype=float)
    share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    ax.imshow(share, cmap=SEQ, vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=9,
                        color="white" if share[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(names) + 1), names + ["missed"], rotation=40, ha="right")
    ax.set_yticks(range(len(names) + 1), names + ["spurious"])
    ax.set_xlabel("predicted type")
    ax.set_ylabel("labelled type")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Hold type confusion (counts; shade = share of row)")
    fig.tight_layout()
    save(fig, out, "hold_confusion.png")


def fig_per_wall(out, s2, n_routes):
    walls = sorted(s2["gt_holds"]["per_wall"])
    x = np.arange(len(walls))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for off, key, c, lab in ((-0.19, "gt_holds", BLUE, "labelled holds"), (0.19, "pipeline", ORANGE, "detected holds")):
        v = [s2[key]["per_wall"][w] for w in walls]
        ax.bar(x + off, v, width=0.36, color=c, label=lab)
    ax.set_xticks(x, [f"{w.split('.')[0]}\n{n_routes[w]} routes" for w in walls])
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_xlabel("wall")
    ax.set_title(f"Routes recovered per wall (IoU ≥ {p2.IOU_MATCH})")
    fig.tight_layout()
    save(fig, out, "per_wall_recovery.png")


def fig_iou_curve(out, rec_gt, rec_pred):
    t = np.linspace(0, 1, 201)
    fig, ax = plt.subplots(figsize=(7, 4))
    for rows, c, lab in ((rec_gt, BLUE, "labelled holds"), (rec_pred, ORANGE, "detected holds")):
        iou = np.array([r["iou"] for r in rows])
        y = [(iou >= v).mean() for v in t]
        ax.plot(t, y, color=c, lw=2, label=lab)
        v08 = (iou >= p2.IOU_MATCH).mean()
        ax.plot([p2.IOU_MATCH], [v08], "o", ms=8, color=c, mec="white", mew=2)
        ax.text(p2.IOU_MATCH - 0.02, v08, f"{v08:.0%}", ha="right", va="center", fontsize=9)
    ax.axvline(p2.IOU_MATCH, color=MUTED, ls="--", lw=1)
    ax.set_xlabel("required overlap with the labelled route (IoU)")
    ax.set_ylabel("routes recovered")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, 1.03)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left")
    ax.set_title("Route recovery vs. strictness of the match")
    fig.tight_layout()
    save(fig, out, "route_iou_curve.png")


def grade_matrix(table):
    keep = table["y"].notna() & (table["iou"] >= p2.IOU_MATCH)
    y = table.loc[keep, "y"].astype(int).to_numpy()
    yp = p3.to_grade(table.loc[keep, "pred_raw"].to_numpy())
    cm = np.zeros((len(p3.GRADES),) * 2, dtype=int)
    np.add.at(cm, (y, yp), 1)
    return cm


def fig_grade_confusion(out, tables):
    panels = [("Labelled routes", tables["gt_routes"]), ("Full pipeline (IoU ≥ 0.8)", tables["pipeline"])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    k = len(p3.GRADES)
    vmax = max(max(grade_matrix(t).max() for _, t in panels), 1)
    for ax, (title, table) in zip(axes, panels):
        cm = grade_matrix(table)
        ax.imshow(cm, cmap=SEQ, vmin=0, vmax=vmax, origin="lower")
        for i in range(k):
            for j in range(k):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                            color="white" if cm[i, j] > 0.55 * vmax else INK)
        ax.plot([-0.5, k - 1.5], [0.5, k - 0.5], color=MUTED, lw=1, ls="--")
        ax.plot([0.5, k - 0.5], [-0.5, k - 1.5], color=MUTED, lw=1, ls="--")
        ax.set_xticks(range(k), p3.GRADES, rotation=40)
        ax.set_yticks(range(k), p3.GRADES)
        ax.set_xlabel("predicted grade")
        ax.set_ylabel("labelled grade")
        for sp in ax.spines.values():
            sp.set_visible(False)
        n = cm.sum()
        w1 = sum(cm[i, j] for i in range(k) for j in range(k) if abs(i - j) <= 1)
        ax.set_title(f"{title}\nn={n}, within ±1 (between dashed lines): {w1 / max(n, 1):.0%}")
    fig.tight_layout()
    save(fig, out, "grade_confusion.png")


def image_bytes(path):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    with gzip.open(path + ".gz") as f:
        return f.read()


def load_small(path):
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes(path)))).convert("RGB")
    s = OVERLAY_WIDTH / im.width
    return np.asarray(im.resize((OVERLAY_WIDTH, round(im.height * s)))), s


def polys(ann, s):
    return [np.array(seg).reshape(-1, 2) * s for seg in ann["segmentation"]]


def draw_routes(ax, groups, s, volumes=(), undetected=()):
    for anns, colour, label in groups:
        ps = [p for a in anns for p in polys(a, s)]
        ax.add_collection(PolyCollection(ps, facecolors=[(*colour[:3], 0.5)], edgecolors=[colour], linewidths=1.0))
        if label and anns:
            top = min(anns, key=lambda a: a["bbox"][1])
            ax.text((top["bbox"][0] + top["bbox"][2] / 2) * s, top["bbox"][1] * s - 6, label,
                    ha="center", va="bottom", fontsize=7, fontweight="bold", color=INK,
                    bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": colour, "lw": 1})
    if volumes:
        ax.add_collection(PolyCollection([p for a in volumes for p in polys(a, s)], facecolors="none",
                                         edgecolors="white", linewidths=0.8, linestyles=":"))
    if undetected:
        ax.add_collection(PolyCollection([p for a in undetected for p in polys(a, s)], facecolors="none",
                                         edgecolors="#ec4647", linewidths=1.2, linestyles="--"))


def fig_wall(out, img_path, wall, gt_routes_anns, gt_vols, pred_anns, routes, translate, pipe_table, matched_gt_ids, recovered):
    img, s = load_small(img_path)
    gt_keys = sorted(gt_routes_anns, key=lambda r: min(a["bbox"][0] for a in gt_routes_anns[r]))
    colour = {r: ROUTE_COLOURS[(2 * i) % 20 if i < 10 else (2 * i + 1) % 20] for i, r in enumerate(gt_keys)}
    gt_sets = {r: {a["id"] for a in gt_routes_anns[r]} for r in gt_keys}
    translated = [{translate[h] for h in r} - {None} for r in routes]
    match = {m["pred_ind"]: m for m in p2.match_routes(gt_sets, translated) if m["iou"] >= 0.5}
    by_id = {a["id"]: a for a in pred_anns}
    grade = {}
    if not pipe_table.empty:
        rows = pipe_table[pipe_table["wall"] == wall]
        grade = {r: p3.GRADES[int(p3.to_grade(np.array([v]))[0])] for r, v in zip(rows["route"], rows["pred_raw"])}

    fig, axes = plt.subplots(1, 2, figsize=(16, 16 * img.shape[0] / img.shape[1] / 2 + 0.9))
    gt_groups = [(gt_routes_anns[r], colour[r], gt_routes_anns[r][0].get("attributes", {}).get("route_grade", "")) for r in gt_keys]
    pred_groups = []
    for k, r in enumerate(routes):
        m = match.get(k)
        c = colour[m["gt_route"]] if m else (0.25, 0.25, 0.25)
        tag = grade.get(str(k), "")
        if m and m["iou"] >= p2.IOU_MATCH:
            tag = f"{tag} ✓".strip()
        pred_groups.append(([by_id[h] for h in r], c, tag))
    undetected = [a for r in gt_keys for a in gt_routes_anns[r] if a["id"] not in matched_gt_ids]
    pred_vols = [a for a in pred_anns if a["id"] not in {h for r in routes for h in r}]

    for ax, groups, vols, und, title in (
        (axes[0], gt_groups, gt_vols, (), f"Labelled · {len(gt_keys)} routes"),
        (axes[1], pred_groups, pred_vols, undetected,
         f"Pipeline · {len(routes)} predicted routes, {recovered}/{len(gt_keys)} recovered (✓)"),
    ):
        ax.imshow(img)
        draw_routes(ax, groups, s, vols, und)
        ax.set_axis_off()
        ax.set_title(title, fontsize=12)
    fig.text(0.5, 0.0, "Colour = labelled route (pipeline routes take the colour of the labelled route they overlap most; "
             "dark grey = no match). Red dashed = labelled hold phase 1 missed. Text = grade.",
             ha="center", fontsize=9, color=INK_2)
    fig.tight_layout()
    save(fig, out, f"{os.path.splitext(wall)[0]}.png")


def predict_overlay(out, img_path, anns, routes, grades, wall):
    img, s = load_small(img_path)
    by_id = {a["id"]: a for a in anns}
    order = sorted(range(len(routes)), key=lambda k: min(by_id[h]["bbox"][0] for h in routes[k]))
    groups = [([by_id[h] for h in routes[k]], ROUTE_COLOURS[(2 * i) % 20 if i < 10 else (2 * i + 1) % 20],
               grades.get((wall, str(k)), "")) for i, k in enumerate(order)]
    in_route = {h for r in routes for h in r}
    fig, ax = plt.subplots(figsize=(12, 12 * img.shape[0] / img.shape[1] + 0.4))
    ax.imshow(img)
    draw_routes(ax, groups, s, [a for a in anns if a["id"] not in in_route])
    ax.set_axis_off()
    ax.set_title(f"{wall} · {len(anns)} holds, {len(routes)} routes")
    fig.tight_layout()
    save(fig, out, f"{os.path.splitext(wall)[0]}_routes.png")


def stage_canvas(img):
    h, w = img.shape[:2]
    fig = plt.figure(figsize=(w / STAGE_DPI, h / STAGE_DPI), dpi=STAGE_DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_axis_off()
    return fig, ax


def stage_save(fig, out, name):
    fig.savefig(os.path.join(out, name), dpi=STAGE_DPI)
    plt.close(fig)


def fig_stages(out, img_path, wall, anns, routes, grade, cat_names):
    raw = image_bytes(img_path)
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    s = STAGE_SCALE
    photo = np.asarray(im.resize((round(im.width * s), round(im.height * s))))
    stem = os.path.splitext(wall)[0]
    by_id = {a["id"]: a for a in anns}
    stroke = [pe.withStroke(linewidth=2.5, foreground="white")]

    fig, _ = stage_canvas(photo)
    stage_save(fig, out, f"{stem}_0_input.png")

    holds = [a for a in anns if a["category_id"] != VOLUME_CATEGORY_ID]
    fig, ax = stage_canvas(photo)
    for a in holds:
        c = CLASS_COLOURS[cat_names[a["category_id"]]]
        ax.add_collection(PolyCollection(polys(a, s), facecolors=[(*matplotlib.colors.to_rgb(c), 0.6)],
                                         edgecolors=[c], linewidths=1.2))
    for a in holds:
        x, y, w, h = a["bbox"]
        ax.text((x + w / 2) * s, (y + h / 2) * s, cat_names[a["category_id"]], ha="center", va="center",
                fontsize=8, fontweight="bold", color=INK, path_effects=stroke)
    stage_save(fig, out, f"{stem}_1_holds.png")

    lab = cv2.cvtColor(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2Lab)
    stats = {}
    for k, r in enumerate(routes):
        rows = [pp.extract_clab_from_ann(by_id[h], lab) for h in r]
        rows = [x for x in rows if x is not None]
        stats[k] = tuple(np.median([[x["med_L"], x["med_a"], x["med_b"]] for x in rows], axis=0))
    colour = pp.display_colours(stats)
    edge = {k: "white" if np.mean(c) < 0.3 else tuple(0.45 * v for v in c) for k, c in colour.items()}

    fig, ax = stage_canvas(photo)
    for k, r in enumerate(routes):
        ax.add_collection(PolyCollection([p for h in r for p in polys(by_id[h], s)],
                                         facecolors=[(*colour[k], 0.85)], edgecolors=[edge[k]], linewidths=1.4))
    stage_save(fig, out, f"{stem}_2_routes.png")

    unit = np.median([np.sqrt(a["area"]) for a in anns if a["category_id"] != VOLUME_CATEGORY_ID])
    fig, ax = stage_canvas(photo)
    for k, r in enumerate(routes):
        hs = sorted(r)
        xy = np.array([[(by_id[h]["bbox"][0] + by_id[h]["bbox"][2] / 2), (by_id[h]["bbox"][1] + by_id[h]["bbox"][3] / 2)]
                       for h in hs])
        segs = set()
        if len(hs) > 1:
            d = squareform(pdist(xy))
            tree = minimum_spanning_tree(d).tocoo()
            segs |= {tuple(sorted((int(i), int(j)))) for i, j in zip(tree.row, tree.col)}
            ii, jj = np.nonzero(np.triu(d <= EDGE_HOLD_UNITS * unit, 1))
            segs |= set(zip(ii.tolist(), jj.tolist()))
        lines = [[xy[i] * s, xy[j] * s] for i, j in segs]
        ax.add_collection(LineCollection(lines, colors=[edge[k]], linewidths=5.0, zorder=3))
        ax.add_collection(LineCollection(lines, colors=[colour[k]], linewidths=3.0, zorder=4))
        ax.scatter(xy[:, 0] * s, xy[:, 1] * s, s=70, c=[colour[k]], edgecolors=[edge[k]], linewidths=1.5, zorder=5)
        g = grade.get(str(k))
        if g:
            top = xy[np.argmin(xy[:, 1])] * s
            ax.text(np.clip(top[0], 30, photo.shape[1] - 30), max(top[1] - 16, 40), g, ha="center", va="bottom", fontsize=13, fontweight="bold", color=INK,
                    zorder=6, bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": colour[k], "lw": 2.5})
    stage_save(fig, out, f"{stem}_3_grades.png")


def render_all(out, summary, rec_gt, rec_pred, tables, gt_coco, pred_coco, gt_routes_anns,
               routes_on_pred, translate, hold_matches, val_walls, img_dir):
    os.makedirs(os.path.join(out, "walls"), exist_ok=True)
    fig_stage_summary(out, summary)
    fig_pipeline_falloff(out, summary)
    fig_funnel(out, summary["funnel"])
    fig_hold_confusion(out, summary["stage_1"])
    fig_per_wall(out, summary["stage_2"], {w: len(gt_routes_anns[w]) for w in val_walls})
    fig_iou_curve(out, rec_gt, rec_pred)
    fig_grade_confusion(out, tables)
    name_to_id = {im["file_name"]: im["id"] for im in gt_coco.raw["images"]}
    for w in val_walls:
        gt_vols = [a for a in gt_coco.img_id_to_anns[name_to_id[w]] if gt_coco.cat_id_to_name[a["category_id"]] == "volume"]
        recovered = sum(1 for r in rec_pred if r["wall"] == w and r["iou"] >= p2.IOU_MATCH)
        fig_wall(os.path.join(out, "walls"), os.path.join(img_dir, w), w, gt_routes_anns[w], gt_vols,
                 pred_coco.img_id_to_anns[name_to_id[w]], routes_on_pred[w], translate, tables["pipeline"],
                 {g for g, _, _ in hold_matches[w]}, recovered)
    os.makedirs(os.path.join(out, "stages"), exist_ok=True)
    pipe = tables["pipeline"]
    for w in val_walls:
        rows = pipe[pipe["wall"] == w]
        grade = {r: p3.GRADES[int(p3.to_grade(np.array([v]))[0])] for r, v in zip(rows["route"], rows["pred_raw"])}
        fig_stages(os.path.join(out, "stages"), os.path.join(img_dir, w), w,
                   pred_coco.img_id_to_anns[name_to_id[w]], routes_on_pred[w], grade, pred_coco.cat_id_to_name)
