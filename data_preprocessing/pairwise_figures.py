import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "models"))
import phase_2_figures as p2f
from phase_2_figures import (SURFACE, INK, INK_2, MUTED, GRID, SLOT, SEQ_CMAP, grid_on)

PAIRS_PATH = "/home/public/rwiddop/pairwise/all_pairs.csv"
ANNOTATIONS_PATH = os.path.join(ROOT, "annotations.json")
p2f.FIG_DIR = os.path.join(ROOT, "data_preprocessing/figures/pairwise")
save = p2f.save

POS, NEG = SLOT[1], SLOT[0]
FEATURES = ["dx", "dy", "distance", "L_diff", "a_diff", "b_diff", "distance_ab",
            "c75_diff", "c95_diff", "chroma_max", "chroma_min", "hue_emd",
            "hue_conf_diff", "hue_conf_max", "hue_conf_min", "area_ratio", "absolute_area"]
LOG_X = {"absolute_area"}
DIVERGING = LinearSegmentedColormap.from_list(
    "div", ["#104281", "#5598e7", "#cde2fb", "#f1f0ec", "#fbd3c0", "#eb6834", "#8f3510"])


def load():
    path = PAIRS_PATH if os.path.exists(PAIRS_PATH) else PAIRS_PATH + ".gz"
    return pd.read_csv(path)


def caption(fig, text, y=-0.01):
    fig.text(0.0, y, text, ha="left", va="top", fontsize=8.5, color=INK_2)


def oriented_auc(y, x):
    auc = roc_auc_score(y, x)
    return max(auc, 1 - auc), auc < 0.5


def fig_class_balance(df):
    g = df.groupby("image_file")["same_route"].agg(["size", "sum"]).sort_values("size")
    neg = g["size"] - g["sum"]
    y = np.arange(len(g))

    fig, ax = plt.subplots(figsize=(7.4, 0.2 * len(g) + 1.6))
    ax.barh(y, neg, height=0.72, color=NEG, label="different route", zorder=3)
    ax.barh(y, g["sum"], left=neg, height=0.72, color=POS, label="same route", zorder=3,
            edgecolor=SURFACE, linewidth=0.8)
    for i, (n, p) in enumerate(zip(g["size"], g["sum"])):
        ax.text(n + g["size"].max() * 0.01, i, f"{p / n:.0%}", va="center", fontsize=7.5, color=INK_2)
    ax.set_yticks(y, [w.removesuffix(".jpg") for w in g.index], fontsize=7.5)
    ax.set_xlim(0, g["size"].max() * 1.08)
    ax.set_ylim(-0.6, len(g) - 0.4)
    ax.set_xlabel("within-wall hold pairs")
    grid_on(ax, axis="x")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Pairs per wall, and the share that are same-route", loc="left")
    caption(fig, f"{len(df):,} pairs over {len(g)} walls, {df['same_route'].mean():.1%} positive overall. "
                 "Pair count grows quadratically with holds,\nso the densest walls dominate any pooled pair "
                 "metric — the reason phase 2 selects on per-wall route recovery.")
    save(fig, "p1_class_balance")


def fig_distributions(df):
    y = df["same_route"].values
    cols = 4
    rows = int(np.ceil(len(FEATURES) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 2.15 * rows))
    for ax, f in zip(axes.flat, FEATURES):
        x = df[f].values
        if f in LOG_X:
            x = np.log10(x + 1)
        bins = np.linspace(np.percentile(x, 0.5), np.percentile(x, 99.5), 45)
        ax.hist(x[y == 0], bins=bins, density=True, color=NEG, alpha=0.55, zorder=3)
        ax.hist(x[y == 1], bins=bins, density=True, histtype="step", color=POS, linewidth=1.8, zorder=4)
        auc, flipped = oriented_auc(y, df[f].values)
        ax.set_title(f, loc="left", fontsize=9.5)
        if f in LOG_X:
            ax.set_xlabel("log10", fontsize=7.5)
        ax.set_title(f"AUC {auc:.3f}{' (low=same)' if flipped else ''}", loc="right", fontsize=7.5,
                     color=INK_2, fontweight="normal")
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.tick_params(labelsize=7.5)
    for ax in axes.flat[len(FEATURES):]:
        ax.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=NEG, alpha=0.55),
               plt.Line2D([], [], color=POS, linewidth=1.8)]
    fig.legend(handles, ["different route", "same route"], loc="upper right", ncol=2, fontsize=8.5,
               bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("Feature distributions by label", x=0.0, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    caption(fig, "Each panel is density-normalized per class, clipped to the 0.5-99.5 percentile range. "
                 "AUC is the single-feature pooled ROC AUC, oriented so 0.5 is chance.")
    save(fig, "p2_feature_distributions")


def fig_single_auc(df):
    y = df["same_route"].values
    pooled = {f: oriented_auc(y, df[f].values)[0] for f in FEATURES + ["same_cat", "cat_min", "cat_max"]}
    order = sorted(pooled, key=pooled.get)
    per_wall = {f: [] for f in order}
    for _, w in df.groupby("image_file"):
        if w["same_route"].nunique() < 2:
            continue
        for f in order:
            sign = 1 if roc_auc_score(y, df[f].values) >= 0.5 else -1
            per_wall[f].append(roc_auc_score(w["same_route"], sign * w[f].values))

    fig, ax = plt.subplots(figsize=(7.4, 0.3 * len(order) + 1.6))
    rng = np.random.default_rng(0)
    for i, f in enumerate(order):
        vals = np.array(per_wall[f])
        ax.scatter(vals, i + rng.uniform(-0.18, 0.18, len(vals)), s=9, color=MUTED, alpha=0.55,
                   linewidths=0, zorder=3)
        ax.plot([pooled[f]], [i], marker="|", markersize=15, mew=2.4, color=SLOT[0], zorder=4)
        ax.text(1.005, i, f"{pooled[f]:.3f}", va="center", fontsize=7.5, color=INK_2,
                transform=ax.get_yaxis_transform())
    ax.axvline(0.5, color=MUTED, linewidth=0.8, linestyle="--", zorder=2)
    ax.set_yticks(range(len(order)), order, fontsize=8.5)
    ax.set_xlim(0.2, 1.0)
    ax.set_xlabel("ROC AUC for same-route (pooled orientation)")
    grid_on(ax, axis="x")
    ax.set_title("How much each feature separates same-route pairs on its own", loc="left")
    caption(fig, "Blue tick: pooled AUC over all pairs (value at right). Grey dots: the same feature scored "
                 "within each wall, keeping the pooled\norientation. A wide grey spread means the feature's "
                 "usefulness is wall-dependent; dots below 0.5 mean it points the wrong way there.")
    save(fig, "p3_single_feature_auc")


def rate_grid(ax, x, y, target, bins, min_count=30, vmax=1.0):
    tot, xe, ye = np.histogram2d(x, y, bins=bins)
    pos, _, _ = np.histogram2d(x, y, bins=[xe, ye], weights=target)
    rate = np.where(tot >= min_count, pos / np.maximum(tot, 1), np.nan)
    m = ax.pcolormesh(xe, ye, rate.T, cmap=SEQ_CMAP, vmin=0, vmax=vmax or np.nanmax(rate), shading="flat",
                      edgecolors=SURFACE, linewidth=0.3)
    ax.set_facecolor("#f1f0ec")
    return m


def fig_dx_dy(df):
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    xe = np.linspace(0, 1500, 31)
    ye = np.linspace(0, 1500, 31)
    m = rate_grid(ax, df["dx"].values, df["dy"].values, df["same_route"].values, [xe, ye], vmax=None)
    ax.set_xlabel("dx  (px, horizontal separation)")
    ax.set_ylabel("dy  (px, vertical separation)")
    ax.set_aspect("equal")
    cb = fig.colorbar(m, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("P(same route)", color=INK_2)
    cb.outline.set_visible(False)
    ax.set_title("Same-route rate over horizontal vs vertical separation", loc="left")
    caption(fig, "Cells with fewer than 30 pairs left blank. The dark band hugs the dy axis: holds stacked "
                 "vertically are often on one route,\nholds offset sideways rarely are — routes run up the "
                 "wall and are separated across it.")
    save(fig, "p4_dx_dy_rate")


def fig_colour_space(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    m = rate_grid(axes[0], df["distance_ab"].values, df["distance"].values, df["same_route"].values,
                  [np.linspace(0, 80, 33), np.linspace(0, 2500, 33)])
    axes[0].set_xlabel("distance_ab  (a*b* colour gap)")
    axes[0].set_ylabel("distance  (px)")
    axes[0].set_title("Colour gap vs spatial distance", loc="left")
    rate_grid(axes[1], df["distance_ab"].values, df["hue_emd"].values, df["same_route"].values,
              [np.linspace(0, 80, 33), np.linspace(0, 7, 29)])
    axes[1].set_xlabel("distance_ab")
    axes[1].set_ylabel("hue_emd")
    axes[1].set_title("Two colour measures against each other", loc="left")
    cb = fig.colorbar(m, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("P(same route)", color=INK_2)
    cb.outline.set_visible(False)
    caption(fig, "Left: same-route pairs need both a small colour gap and moderate distance; a close "
                 "same-colour pair is not enough on its own once\ndistance grows. Right: the column at distance_ab < 5, hue_emd 2.5-4 is pairs where one "
                 "hold fell back to the flat\nhue histogram (hue_conf_min = 0); there hue_emd says "
                 "'different' while the a*b* gap says 'same', and about half are same-route.", y=-0.02)
    save(fig, "p5_colour_vs_space")


def fig_correlation(df):
    corr = df[FEATURES + ["same_cat", "same_route"]].corr(method="spearman")
    n = len(corr)
    fig, ax = plt.subplots(figsize=(8.6, 7.6))
    m = ax.imshow(corr.values, cmap=DIVERGING, vmin=-1, vmax=1)
    for i in range(n):
        for j in range(n):
            v = corr.values[i, j]
            if i != j and abs(v) >= 0.3:
                ax.text(j, i, f"{v:.1f}".replace("0.", "."), ha="center", va="center", fontsize=6.5,
                        color="white" if abs(v) > 0.7 else INK)
    ax.set_xticks(range(n), corr.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(n), corr.columns, fontsize=8)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(m, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Spearman ρ", color=INK_2)
    cb.outline.set_visible(False)
    ax.set_title("Feature redundancy (Spearman, all pairs)", loc="left")
    caption(fig, "|ρ| ≥ 0.3 printed. The last row is the label: it is the per-feature monotone association "
                 "with same-route.")
    save(fig, "p6_feature_correlation")


def fig_hold_types(df):
    cats = {c["id"]: c["name"] for c in json.load(open(ANNOTATIONS_PATH))["categories"]}
    ids = sorted(set(df["cat_min"]) | set(df["cat_max"]))
    idx = {c: k for k, c in enumerate(ids)}
    n = len(ids)
    rate = np.full((n, n), np.nan)
    count = np.zeros((n, n), dtype=int)
    for (a, b), g in df.groupby(["cat_min", "cat_max"]):
        for i, j in {(idx[a], idx[b]), (idx[b], idx[a])}:
            rate[i, j] = g["same_route"].mean()
            count[i, j] = len(g)

    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    m = ax.imshow(rate, cmap=SEQ_CMAP, vmin=0, vmax=np.nanmax(rate))
    for i in range(n):
        for j in range(n):
            if count[i, j]:
                ax.text(j, i, f"{rate[i, j]:.0%}\n{count[i, j]:,}", ha="center", va="center", fontsize=6.8,
                        color="white" if rate[i, j] > 0.6 * np.nanmax(rate) else INK)
    names = [cats[c] for c in ids]
    ax.set_xticks(range(n), names, rotation=40, ha="right")
    ax.set_yticks(range(n), names)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(m, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label("P(same route)", color=INK_2)
    cb.outline.set_visible(False)
    ax.set_title("Same-route rate by hold-type pair", loc="left")
    caption(fig, f"Each cell: same-route rate, then pair count. Overall base rate {df['same_route'].mean():.1%}. "
                 "Volumes are excluded from pairs.")
    save(fig, "p7_hold_type_pairs")


def fig_hue_gate(df):
    y = df["same_route"].values
    edges = [0, 1e-9, 0.25, 0.5, 0.75, 0.9, 1.0001]
    labels = ["0", "0-.25", ".25-.5", ".5-.75", ".75-.9", ".9-1"]
    b = np.digitize(df["hue_conf_min"].values, edges[1:-1], right=False)
    rows = []
    for k in range(len(labels)):
        s = b == k
        rows.append((s.sum(), roc_auc_score(y[s], -df["hue_emd"].values[s]),
                     roc_auc_score(y[s], -df["distance_ab"].values[s])))
    rows = np.array(rows)
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    ax.plot(x, rows[:, 1], marker="o", markersize=7, linewidth=2, color=SLOT[0], label="hue_emd", zorder=4)
    ax.plot(x, rows[:, 2], marker="o", markersize=7, linewidth=2, color=SLOT[2], label="distance_ab", zorder=4)
    for i, n in enumerate(rows[:, 0]):
        ax.text(i, 0.505, f"n={int(n):,}", ha="center", va="bottom", fontsize=7, color=MUTED)
    ax.set_xticks(x, labels)
    ax.set_ylim(0.5, 1.0)
    ax.set_xlabel("hue_conf_min  (lower = at least one hold is achromatic)")
    ax.set_ylabel("ROC AUC for same-route")
    grid_on(ax)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.1), fontsize=8.5)
    ax.set_title("hue_emd falls behind distance_ab when a hold is achromatic", loc="left")
    caption(fig, "Pairs binned by the less-confident hold's hue confidence. hue_conf_min = 0 means fewer than "
                 "16 pixels cleared the chroma floor,\nso the hold carries a flat fallback histogram — the "
                 "case hue_conf exists to let the scorer discount.")
    save(fig, "p8_hue_confidence_gate")


def main():
    df = load()
    print(f"{len(df):,} pairs, {df['image_file'].nunique()} walls")
    fig_class_balance(df)
    fig_distributions(df)
    fig_single_auc(df)
    fig_dx_dy(df)
    fig_colour_space(df)
    fig_correlation(df)
    fig_hold_types(df)
    fig_hue_gate(df)


if __name__ == "__main__":
    main()
