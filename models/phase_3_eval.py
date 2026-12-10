"""
Phase 3 evaluation: leave-one-wall-out grade prediction over all 34 walls.

Grades the labelled routes and the phase 2 routes (models/figures/phase_2/predicted_routes.json,
which are themselves leave-one-wall-out). Writes metrics, per-route CSV and figures to
models/figures/phase_3/eval/.

    python models/phase_3_eval.py
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (REPO, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import phase_3 as p3
from pipeline_figures import (AQUA, BLUE, GRID, INK, INK_2, MUTED, ORANGE, SEQ, load_small, plt, polys,
                              save, matplotlib)

p3.PREDICTED_ROUTES = os.path.join(REPO, "models/figures/phase_2/predicted_routes.json")
OUT_DIR = os.path.join(REPO, "models/figures/phase_3/eval")
IMAGE_DIR = "/home/public/rwiddop/images"
BEST = "xgboost"
N_BOOT = 2000
N_WALL_FIGS = 3
TOP_FEATURES = 15
RED = "#ec4647"
MID = "#d9d9d9"
MODEL_COLOUR = {"baseline (median)": MUTED, "ridge": BLUE, "xgboost": BLUE}
DIVERGING = matplotlib.colors.LinearSegmentedColormap.from_list("div", [BLUE, MID, RED])


def scores(y, raw):
    y = np.asarray(y, dtype=int)
    if len(y) == 0:
        return {"n": 0, "exact": np.nan, "within_1": np.nan, "mae": np.nan, "qwk": np.nan, "spearman": np.nan}
    s = p3.score(y, raw)
    s["spearman"] = float(spearmanr(y, raw)[0]) if len(set(y)) > 1 and np.std(raw) > 0 else np.nan
    return s


def wall_bootstrap(df, stat, seed=0):
    walls = df["wall"].unique()
    groups = {w: df[df["wall"] == w] for w in walls}
    rng = np.random.default_rng(seed)
    vals = [stat(pd.concat([groups[w] for w in rng.choice(walls, len(walls))])) for _ in range(N_BOOT)]
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def summarise(table, col, keep=None):
    keep = table["y"].notna() & table[col].notna() if keep is None else keep & table["y"].notna() & table[col].notna()
    df = pd.DataFrame({"wall": table.loc[keep, "wall"], "y": table.loc[keep, "y"].astype(int), "raw": table.loc[keep, col]})
    s = scores(df["y"], df["raw"])
    for m in ("exact", "within_1", "mae"):
        s[f"{m}_ci"] = wall_bootstrap(df, lambda d, m=m: scores(d["y"], d["raw"])[m])
    return s


def build():
    coco, gt, pred = p3.load_routes()
    lookup = p3.build_owner_lookup(gt)
    gt_table = p3.build_table(coco, gt)
    p3.add_labels(gt_table, *lookup)
    gt_table = gt_table[gt_table["y"].notna()].reset_index(drop=True)
    gt_table["y"] = gt_table["y"].astype(int)
    pred_table = p3.build_table(coco, pred)
    p3.add_labels(pred_table, *lookup)
    features = p3.feature_columns(gt_table)

    for name, make_model in p3.MODELS.items():
        gt_raw, pred_raw = p3.leave_one_wall_out(make_model, gt_table, features, pred_table)
        gt_table[f"raw_{name}"] = gt_raw
        pred_table[f"raw_{name}"] = pred_raw

    final = p3.MODELS[BEST]().fit(gt_table[features], gt_table["y"])
    gain = pd.Series(final.get_booster().get_score(importance_type="gain")).reindex(features).fillna(0.0)
    importance = (gain / gain.sum()).sort_values(ascending=False)
    return coco, gt, gt_table, pred_table, features, importance


def metrics(gt_table, pred_table, importance):
    col = f"raw_{BEST}"
    m = {"grades": p3.GRADES, "best": BEST, "n_routes": int(len(gt_table)),
         "n_walls": int(gt_table["wall"].nunique()), "models": {}, "phase_2_routes": {}}
    for name in p3.MODELS:
        m["models"][name] = summarise(gt_table, f"raw_{name}")
    m["phase_2_routes"]["all"] = summarise(pred_table, col)
    m["phase_2_routes"]["matched"] = summarise(pred_table, col, pred_table["iou"] >= p3.IOU_MATCH)

    y, yp = gt_table["y"].to_numpy(), p3.to_grade(gt_table[col].to_numpy())
    cm = np.zeros((len(p3.GRADES),) * 2, dtype=int)
    np.add.at(cm, (y, yp), 1)
    m["confusion"] = cm.tolist()
    m["per_grade"] = {
        g: {"n": int((y == k).sum()),
            "mean_pred": float(gt_table.loc[y == k, col].mean()) if (y == k).any() else None,
            "mae": float(np.abs(yp[y == k] - k).mean()) if (y == k).any() else None,
            "bias": float((yp[y == k] - k).mean()) if (y == k).any() else None}
        for k, g in enumerate(p3.GRADES)}
    m["per_wall"] = {w: scores(d["y"], d[col]) for w, d in gt_table.groupby("wall")}
    m["importance"] = importance.to_dict()
    return m


def ci_err(v, ci):
    return [[max(v - ci[0], 0)], [max(ci[1] - v, 0)]]


def pct_axis(ax, top=1.08):
    ax.set_ylim(0, top)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)


def fig_models(m, out):
    names = list(p3.MODELS)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, key, title, pct in ((axes[0], "exact", "Exact grade", True), (axes[1], "within_1", "Within ±1 V", True),
                                (axes[2], "mae", "Mean absolute error (V grades)", False)):
        for i, n in enumerate(names):
            s = m["models"][n]
            ax.bar(i, s[key], width=0.6, color=MODEL_COLOUR[n], yerr=ci_err(s[key], s[f"{key}_ci"]),
                   error_kw={"ecolor": INK_2, "capsize": 3, "lw": 1})
            ax.text(i, s[f"{key}_ci"][1] + (0.02 if pct else 0.05), f"{s[key]:.0%}" if pct else f"{s[key]:.2f}",
                    ha="center", va="bottom", fontsize=9)
        if pct:
            pct_axis(ax)
        else:
            ax.yaxis.grid(True)
            ax.set_axisbelow(True)
            ax.set_ylim(0, max(m["models"][n]["mae_ci"][1] for n in names) * 1.2)
        ax.set_xticks(range(len(names)), [n.replace(" (median)", "\n(always median)") for n in names])
        ax.set_title(title)
    fig.suptitle(f"Phase 3 grade prediction · leave-one-wall-out, {m['n_routes']} labelled routes, {m['n_walls']} walls",
                 x=0.01, ha="left", fontweight="bold")
    fig.text(0.01, -0.03, "Error bars: 95% wall-bootstrap interval. Lower MAE is better.", fontsize=9, color=INK_2)
    fig.tight_layout()
    save(fig, out, "a1_model_comparison.png")


def fig_confusion(m, out):
    cm = np.array(m["confusion"])
    k = len(p3.GRADES)
    fig, ax = plt.subplots(figsize=(6.4, 5.8))
    ax.imshow(cm, cmap=SEQ, vmin=0, vmax=cm.max(), origin="lower")
    for i in range(k):
        for j in range(k):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                        color="white" if cm[i, j] > 0.55 * cm.max() else INK)
    ax.plot([-0.5, k - 1.5], [0.5, k - 0.5], color=MUTED, lw=1, ls="--")
    ax.plot([0.5, k - 0.5], [-0.5, k - 1.5], color=MUTED, lw=1, ls="--")
    ax.set_xticks(range(k), p3.GRADES, rotation=40)
    ax.set_yticks(range(k), p3.GRADES)
    ax.set_xlabel("predicted grade")
    ax.set_ylabel("labelled grade")
    for sp in ax.spines.values():
        sp.set_visible(False)
    s = m["models"][BEST]
    ax.set_title(f"{BEST}: n={s['n']}, exact {s['exact']:.0%}, within ±1 (dashed band) {s['within_1']:.0%}")
    fig.tight_layout()
    save(fig, out, "a2_confusion.png")


def fig_pred_vs_true(gt_table, m, out):
    col = f"raw_{BEST}"
    rng = np.random.default_rng(0)
    k = len(p3.GRADES)
    fig, ax = plt.subplots(figsize=(8, 5.4))
    ax.fill_between([-0.5, k - 0.5], [-1.5, k - 1.5], [0.5, k + 0.5], color=GRID, alpha=0.6, lw=0, label="within ±1")
    ax.plot([-0.5, k - 0.5], [-0.5, k - 0.5], color=MUTED, lw=1, ls="--", label="perfect")
    ax.scatter(gt_table["y"] + rng.uniform(-0.18, 0.18, len(gt_table)), gt_table[col],
               s=22, color=BLUE, alpha=0.55, edgecolor="white", lw=0.5, label="route")
    means = [(kk, v["mean_pred"]) for kk, v in enumerate(m["per_grade"].values()) if v["mean_pred"] is not None]
    ax.plot(*zip(*means), "o-", color=ORANGE, ms=8, mec="white", mew=1.5, lw=2, label="mean prediction")
    ax.set_xticks(range(k), p3.GRADES)
    ax.set_yticks(range(k), p3.GRADES)
    ax.set_xlim(-0.5, k - 0.5)
    ax.set_ylim(-0.8, k - 0.2)
    ax.set_xlabel("labelled grade")
    ax.set_ylabel("predicted grade (raw regression output)")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title(f"Predictions pull toward the middle grades · Spearman ρ {m['models'][BEST]['spearman']:.2f}")
    fig.tight_layout()
    save(fig, out, "a3_pred_vs_true.png")


def fig_bias_by_grade(m, out):
    rows = [(g, v) for g, v in m["per_grade"].items() if v["n"]]
    fig, ax = plt.subplots(figsize=(8, 4))
    bias = [v["bias"] for _, v in rows]
    ax.bar(range(len(rows)), bias, width=0.6, color=[RED if b > 0 else BLUE for b in bias])
    for i, (g, v) in enumerate(rows):
        ax.text(i, v["bias"] + (0.06 if v["bias"] >= 0 else -0.06), f"{v['bias']:+.1f}\nn={v['n']}",
                ha="center", va="bottom" if v["bias"] >= 0 else "top", fontsize=8.5)
    ax.axhline(0, color=INK_2, lw=1)
    ax.set_xticks(range(len(rows)), [g for g, _ in rows])
    lim = max(abs(b) for b in bias) * 1.5
    ax.set_ylim(-lim, lim)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_xlabel("labelled grade")
    ax.set_ylabel("mean (predicted − labelled), V grades")
    ax.set_title("Bias by grade · red = over-graded, blue = under-graded")
    fig.tight_layout()
    save(fig, out, "a4_bias_by_grade.png")


def fig_per_wall(m, out):
    walls = sorted(m["per_wall"], key=lambda w: -m["per_wall"][w]["within_1"])
    v = [m["per_wall"][w]["within_1"] for w in walls]
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.bar(range(len(walls)), v, width=0.7, color=BLUE)
    for i, w in enumerate(walls):
        ax.text(i, v[i] + 0.02, m["per_wall"][w]["n"], ha="center", va="bottom", fontsize=7.5, color=INK_2)
    overall = m["models"][BEST]["within_1"]
    ax.axhline(overall, color=INK_2, ls="--", lw=1)
    ax.text(len(walls) - 0.5, overall + 0.02, f"all routes: {overall:.0%}", ha="right", va="bottom", fontsize=9,
            color=INK_2, bbox={"fc": "white", "ec": "none", "pad": 1})
    ax.set_xticks(range(len(walls)), [w.split(".")[0] for w in walls], fontsize=9)
    pct_axis(ax, 1.12)
    ax.set_xlabel("wall (number above bar = graded routes)")
    ax.set_title("Grade within ±1 per wall")
    fig.tight_layout()
    save(fig, out, "a5_per_wall.png")


def fig_importance(importance, out):
    top = importance.head(TOP_FEATURES)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.barh(range(len(top)), top.values, height=0.65, color=BLUE)
    for i, v in enumerate(top.values):
        ax.text(v + top.max() * 0.01, i, f"{v:.1%}", va="center", fontsize=8.5)
    ax.set_yticks(range(len(top)), top.index, fontsize=9)
    ax.set_xlim(0, top.max() * 1.18)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("share of total gain")
    ax.set_title(f"Top {TOP_FEATURES} features ({BEST} fit on all walls, interpretation only)")
    fig.tight_layout()
    save(fig, out, "a6_feature_importance.png")


def fig_phase_2_routes(m, out):
    rows = [("Labelled routes", m["models"][BEST], BLUE),
            (f"Phase 2 routes,\nIoU ≥ {p3.IOU_MATCH}", m["phase_2_routes"]["matched"], AQUA),
            ("Phase 2 routes,\nany overlap", m["phase_2_routes"]["all"], ORANGE)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, title, pct in ((axes[0], "within_1", "Within ±1 V", True), (axes[1], "mae", "MAE (V grades)", False)):
        for i, (lab, s, c) in enumerate(rows):
            ax.bar(i, s[key], width=0.6, color=c, yerr=ci_err(s[key], s[f"{key}_ci"]),
                   error_kw={"ecolor": INK_2, "capsize": 3, "lw": 1})
            ax.text(i, s[f"{key}_ci"][1] + (0.02 if pct else 0.05),
                    (f"{s[key]:.0%}" if pct else f"{s[key]:.2f}") + f"\nn={s['n']}", ha="center", va="bottom", fontsize=9)
        if pct:
            pct_axis(ax, 1.15)
        else:
            ax.yaxis.grid(True)
            ax.set_axisbelow(True)
            ax.set_ylim(0, max(s["mae_ci"][1] for _, s, _ in rows) * 1.3)
        ax.set_xticks(range(3), [r[0] for r in rows])
        ax.set_title(title)
    fig.suptitle("Grading labelled routes vs. routes segmented by phase 2 (labelled holds)", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    save(fig, out, "a7_phase_2_routes.png")


def fig_error_vs_iou(pred_table, out):
    col = f"raw_{BEST}"
    d = pred_table[pred_table["y"].notna() & pred_table[col].notna()]
    err = np.abs(p3.to_grade(d[col].to_numpy()) - d["y"].astype(int).to_numpy())
    bins = [0, 0.5, 0.8, 0.95, 1.0001]
    labels = ["< 0.5", "0.5–0.8", "0.8–0.95", "≥ 0.95"]
    idx = np.digitize(d["iou"].to_numpy(), bins) - 1
    fig, ax = plt.subplots(figsize=(7, 4))
    for b in range(len(labels)):
        e = err[idx == b]
        if len(e):
            ax.bar(b, (e <= 1).mean(), width=0.6, color=BLUE)
            ax.text(b, (e <= 1).mean() + 0.02, f"{(e <= 1).mean():.0%}\nn={len(e)}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(labels)), labels)
    pct_axis(ax, 1.15)
    ax.set_xlabel("overlap of the phase 2 route with its labelled route (IoU)")
    ax.set_ylabel("grade within ±1")
    ax.set_title("Grade accuracy vs. segmentation quality")
    fig.tight_layout()
    save(fig, out, "a8_error_vs_iou.png")


def pick_walls(m):
    eligible = sorted((w for w, s in m["per_wall"].items() if s["n"] >= 4), key=lambda w: m["per_wall"][w]["mae"])
    if len(eligible) <= N_WALL_FIGS:
        return eligible
    return [eligible[0], eligible[len(eligible) // 2], eligible[-1]]


def fig_wall(coco, gt, gt_table, wall, m, out):
    col = f"raw_{BEST}"
    img, s = load_small(os.path.join(IMAGE_DIR, wall))
    grey = img.mean(axis=2, keepdims=True).repeat(3, axis=2)
    img = (0.5 * grey + 0.5 * 255).astype(np.uint8)
    rows = gt_table[gt_table["wall"] == wall]
    err = {r: int(p3.to_grade(np.array([v]))[0]) - y for r, v, y in zip(rows["route"], rows[col], rows["y"])}
    pred = {r: p3.GRADES[int(p3.to_grade(np.array([v]))[0])] for r, v in zip(rows["route"], rows[col])}
    norm = matplotlib.colors.Normalize(-3, 3)
    fig, ax = plt.subplots(figsize=(12, 12 * img.shape[0] / img.shape[1] + 0.8))
    ax.imshow(img)
    for route, anns in gt[wall].items():
        ps = [p for a in anns for p in polys(a, s)]
        top = min(anns, key=lambda a: a["bbox"][1])
        x, y = (top["bbox"][0] + top["bbox"][2] / 2) * s, top["bbox"][1] * s - 6
        true = anns[0].get("attributes", {}).get("route_grade", "INC")
        if str(route) in err:
            c = DIVERGING(norm(np.clip(err[str(route)], -3, 3)))
            ax.add_collection(PolyCollection(ps, facecolors=[(*c[:3], 0.9)], edgecolors=[INK], linewidths=0.5))
            ax.text(x, y, f"{true}→{pred[str(route)]}", ha="center", va="bottom", fontsize=7.5, fontweight="bold",
                    bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": c, "lw": 1.2})
        else:
            ax.add_collection(PolyCollection(ps, facecolors="none", edgecolors=INK_2, linewidths=0.8, linestyles=":"))
            ax.text(x, y, true if true == "INC" else "not graded", ha="center", va="bottom", fontsize=7, color=INK_2,
                    bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.8})
    ax.set_axis_off()
    w = m["per_wall"][wall]
    ax.set_title(f"{wall} · {w['n']} graded routes, within ±1 {w['within_1']:.0%}, MAE {w['mae']:.2f}   "
                 "(labelled → predicted)")
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=DIVERGING)
    cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.03, pad=0.02, aspect=50)
    cb.set_label("predicted − labelled grade   (blue = under-graded, red = over-graded, grey = exact; dotted = INC)")
    save(fig, out, f"w1_errors_{wall.split('.')[0]}.png")


def write_markdown(m, out):
    L = [f"# Phase 3 evaluation — leave-one-wall-out, {m['n_routes']} labelled routes, {m['n_walls']} walls", "",
         f"Brackets are 95% wall-bootstrap intervals ({N_BOOT} resamples).", "",
         "| model | exact | within ±1 | MAE | QWK | Spearman |", "|---|---|---|---|---|---|"]
    fmt = lambda s, k, pct: (f"{s[k]:.1%} [{s[k + '_ci'][0]:.0%}–{s[k + '_ci'][1]:.0%}]" if pct
                             else f"{s[k]:.2f} [{s[k + '_ci'][0]:.2f}–{s[k + '_ci'][1]:.2f}]")
    for n, s in m["models"].items():
        L.append(f"| {n} | {fmt(s, 'exact', True)} | {fmt(s, 'within_1', True)} | {fmt(s, 'mae', False)} | "
                 f"{s['qwk']:.3f} | {s['spearman']:.3f} |")
    L += ["", f"## {BEST} on phase 2 routes", "", "| routes | n | within ±1 | MAE |", "|---|---|---|---|",
          f"| labelled | {m['models'][BEST]['n']} | {fmt(m['models'][BEST], 'within_1', True)} | {fmt(m['models'][BEST], 'mae', False)} |"]
    for k, lab in (("matched", f"phase 2, IoU ≥ {p3.IOU_MATCH}"), ("all", "phase 2, any overlap")):
        s = m["phase_2_routes"][k]
        L.append(f"| {lab} | {s['n']} | {fmt(s, 'within_1', True)} | {fmt(s, 'mae', False)} |")
    L += ["", "## Per grade", "", "| grade | n | mean prediction | MAE | bias |", "|---|---|---|---|---|"]
    for g, v in m["per_grade"].items():
        if v["n"]:
            L.append(f"| {g} | {v['n']} | {p3.GRADES[int(p3.to_grade(np.array([v['mean_pred']]))[0])]} "
                     f"({v['mean_pred']:.2f}) | {v['mae']:.2f} | {v['bias']:+.2f} |")
    L += ["", "## Top features", ""] + [f"- {f}: {v:.1%}" for f, v in list(m["importance"].items())[:10]]
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("\n".join(L) + "\n")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    coco, gt, gt_table, pred_table, features, importance = build()
    m = metrics(gt_table, pred_table, importance)

    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
        json.dump(m, f, indent=1, default=float)
    gt_table.drop(columns=features).to_csv(os.path.join(OUT_DIR, "gt_route_grades.csv"), index=False)
    pred_table.drop(columns=features).to_csv(os.path.join(OUT_DIR, "phase_2_route_grades.csv"), index=False)
    write_markdown(m, OUT_DIR)

    fig_models(m, OUT_DIR)
    fig_confusion(m, OUT_DIR)
    fig_pred_vs_true(gt_table, m, OUT_DIR)
    fig_bias_by_grade(m, OUT_DIR)
    fig_per_wall(m, OUT_DIR)
    fig_importance(importance, OUT_DIR)
    fig_phase_2_routes(m, OUT_DIR)
    fig_error_vs_iou(pred_table, OUT_DIR)
    for wall in pick_walls(m):
        fig_wall(coco, gt, gt_table, wall, m, OUT_DIR)
    print(open(os.path.join(OUT_DIR, "summary.md")).read())


if __name__ == "__main__":
    main()
