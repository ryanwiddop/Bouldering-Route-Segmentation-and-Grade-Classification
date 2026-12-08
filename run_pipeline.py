"""
End-to-end runner: wall photo -> holds (phase 1) -> routes (phase 2) -> grades (phase 3).

    python run_pipeline.py evaluate [--out DIR]
    python run_pipeline.py predict IMG [IMG ...] [--out DIR]
"""

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from itertools import combinations

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
import xgboost as xgb
from PIL import Image, ImageOps
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import cohen_kappa_score

REPO = os.path.dirname(os.path.abspath(__file__))
for p in (REPO, os.path.join(REPO, "models"), os.path.join(REPO, "data_preprocessing")):
    if p not in sys.path:
        sys.path.insert(0, p)

import phase_1_cnn as p1
import phase_2_xgboost as p2
import phase_3 as p3
import ignore_regions as ir
import prepare_pairwise as pp
from prepare_tabular import CocoData
from prepare_tiles import split_walls

ANNOTATIONS_PATH = "/home/public/rwiddop/annotations.json"
IMG_DIR = "/home/public/rwiddop/images/"
PHASE_1_CKPT = os.path.join(REPO, "models/checkpoints/phase_1.pt")
OUT_DIR = os.path.join(REPO, "models/figures/pipeline")
DETECT = {"score_threshold": 0.6, "tile_size": 1600, "tile_overlap": 0.66,
          "tile_score_threshold": 0.05, "nms_iou": 0.5, "max_detections": 500}
HOLD_IOU = 0.5
ROUTE_IOU = p2.IOU_MATCH
GRADE_MODEL = "xgboost"
N_BOOT = 2000

BLUE, AQUA, ORANGE = "#257de0", "#00b894", "#f47230"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def pick_device():
    if not torch.cuda.is_available():
        return torch.device("cpu")
    free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
    return torch.device(f"cuda:{int(np.argmax(free))}")


def load_gt():
    with open(ANNOTATIONS_PATH) as f:
        return json.load(f)


def make_coco(images, annotations, categories):
    by_img = defaultdict(list)
    for a in annotations:
        by_img[a["image_id"]].append(a)
    return CocoData(
        raw={"images": images, "annotations": annotations, "categories": categories},
        cat_id_to_name={c["id"]: c["name"] for c in categories},
        img_id_to_anns=by_img,
        img_by_id={im["id"]: im for im in images},
    )


def mask_to_ann(x0, y0, local, ann_id, image_id, category_id, score):
    contours, _ = cv2.findContours(local.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if len(c) >= 3 and cv2.contourArea(c) > 0]
    if not contours:
        return None
    area = float(sum(cv2.contourArea(c) for c in contours))
    polys = [(c.reshape(-1, 2) + (x0, y0)).astype(float) for c in contours]
    pts = np.vstack(polys)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    return {
        "id": ann_id, "image_id": image_id, "category_id": category_id,
        "segmentation": [p.ravel().tolist() for p in polys], "area": area,
        "bbox": [lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1]], "iscrowd": 0, "score": score,
        "attributes": {"route_id": "", "route_grade": ""},
    }


def detect(model, hold_type_to_idx, name_to_cat, image_path, image_id, device):
    image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    pred = p1.tiled_predict(
        model, TF.to_tensor(image), device,
        tile_size=DETECT["tile_size"], overlap=DETECT["tile_overlap"],
        score_threshold=DETECT["tile_score_threshold"], nms_iou=DETECT["nms_iou"],
        volume_label=hold_type_to_idx.get("volume"),
    )
    idx_to_name = {v: k for k, v in hold_type_to_idx.items()}
    anns = []
    for score, label, (x0, y0, local) in zip(pred["scores"], pred["labels"], pred["masks"]):
        if score < DETECT["score_threshold"]:
            continue
        ann = mask_to_ann(x0, y0, local, image_id * 10000 + len(anns) + 1, image_id,
                          name_to_cat[idx_to_name[int(label)]], float(score))
        if ann is not None:
            anns.append(ann)
    W, H = image.size
    return {"id": image_id, "file_name": os.path.basename(image_path), "width": W, "height": H}, anns


def detect_all(paths, image_ids, categories, cache_dir, redetect):
    os.makedirs(cache_dir, exist_ok=True)
    name_to_cat = {c["name"]: c["id"] for c in categories}
    model = device = hold_type_to_idx = None
    images, anns = [], []
    for path, image_id in zip(paths, image_ids):
        cache = os.path.join(cache_dir, os.path.splitext(os.path.basename(path))[0] + ".json")
        if not redetect and os.path.exists(cache):
            with open(cache) as f:
                cached = json.load(f)
            if cached["params"] == DETECT and cached["image"]["id"] == image_id:
                images.append(cached["image"])
                anns.extend(cached["annotations"])
                print(f"{cached['image']['file_name']}\t| {len(cached['annotations'])} holds (cached)")
                continue
        if model is None:
            device = pick_device()
            model, hold_type_to_idx, _ = p1.load_model(PHASE_1_CKPT, device, DETECT["max_detections"])
        image, wall_anns = detect(model, hold_type_to_idx, name_to_cat, path, image_id, device)
        with open(cache, "w") as f:
            json.dump({"params": DETECT, "image": image, "annotations": wall_anns}, f)
        images.append(image)
        anns.extend(wall_anns)
        print(f"{image['file_name']}\t| {len(wall_anns)} holds detected")
    return images, anns


def wall_pairs(anns, image_path, file_name):
    lab = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2Lab)
    holds = []
    for ann in anns:
        if ann["category_id"] == pp.VOLUME_CATEGORY_ID:
            continue
        h = pp.extract_clab_from_ann(ann, lab)
        if h is not None:
            h["image_file"] = file_name
            holds.append(h)
    pairs = pd.DataFrame([pp.create_pair(a, b) for a, b in combinations(holds, 2)])
    return pairs, [h["id"] for h in holds]


def segment(model, meta, pairs, hold_ids):
    if len(hold_ids) < 2:
        return [set(hold_ids)] if hold_ids else []
    return p2.predict_routes_per_wall(model, meta, pairs)


def fit_phase_2(all_pairs, walls):
    pairs = all_pairs[all_pairs["image_file"].isin(walls)]
    _, meta = p2.load_model()
    dtrain = xgb.DMatrix(pairs[meta["feature_order"]], label=pairs["same_route"].astype(int))
    return xgb.train(p2.PARAMS, dtrain, num_boost_round=p2.NUM_BOOST_ROUND), meta


def gt_route_anns(coco):
    routes = defaultdict(dict)
    for ann in coco.raw["annotations"]:
        if ann["category_id"] == pp.VOLUME_CATEGORY_ID:
            continue
        route_id = str(ann.get("attributes", {}).get("route_id", "")).strip()
        if not route_id:
            continue
        wall = coco.img_by_id[ann["image_id"]]["file_name"]
        routes[wall].setdefault(route_id, []).append(ann)
    return routes


def grade_table(coco, routes_by_wall, lookup, translate=None):
    table = p3.build_table(coco, routes_by_wall)
    if table.empty:
        return table
    if translate is not None:
        table["pred_hold_ids"] = table["hold_ids"]
        table["hold_ids"] = [[translate[h] for h in ids if translate[h] is not None] for ids in table["hold_ids"]]
    p3.add_labels(table, *lookup)
    return table


def fit_phase_3(gt_table, features):
    model = p3.MODELS[GRADE_MODEL]().fit(gt_table[features], gt_table["y"])
    baseline = p3.MODELS["baseline (median)"]().fit(gt_table[features], gt_table["y"])
    return model, baseline


def raster(ann):
    x0, y0 = int(np.floor(ann["bbox"][0])), int(np.floor(ann["bbox"][1]))
    w, h = int(np.ceil(ann["bbox"][2])) + 2, int(np.ceil(ann["bbox"][3])) + 2
    m = np.zeros((h, w), dtype=np.uint8)
    for seg in ann["segmentation"]:
        cv2.fillPoly(m, [np.round(np.array(seg).reshape(-1, 2) - (x0, y0)).astype(np.int32)], 1)
    return x0, y0, m.astype(bool)


def ignored_predictions(regions, images, pred_by_wall, gt_by_wall):
    size = {im["file_name"]: (im["width"], im["height"]) for im in images}
    ignored = {}
    for w, polys in regions.items():
        if w not in pred_by_wall:
            continue
        mask = ir.region_mask(polys, *size[w])
        ignored[w] = {a["id"] for a in pred_by_wall[w] if ir.is_ignored(mask, *raster(a))}
        inside = [a["id"] for a in gt_by_wall[w] if ir.is_ignored(mask, *raster(a))]
        if inside:
            print(f"WARNING {w}: GT holds {inside} lie inside an ignore region")
    return ignored


def mask_iou(a, b):
    (ax, ay, am), (bx, by, bm) = a, b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + am.shape[1], bx + bm.shape[1]), min(ay + am.shape[0], by + bm.shape[0])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (am[y0 - ay:y1 - ay, x0 - ax:x1 - ax] & bm[y0 - by:y1 - by, x0 - bx:x1 - bx]).sum()
    union = am.sum() + bm.sum() - inter
    return float(inter / union) if union else 0.0


def match_holds(gt_anns, pred_anns):
    if not gt_anns or not pred_anns:
        return []
    gr, pr = [raster(a) for a in gt_anns], [raster(a) for a in pred_anns]
    gb = np.array([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in gt_anns])
    pb = np.array([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in pred_anns])
    iou = np.zeros((len(gt_anns), len(pred_anns)))
    overlap = ((gb[:, None, 0] < pb[None, :, 2]) & (pb[None, :, 0] < gb[:, None, 2])
               & (gb[:, None, 1] < pb[None, :, 3]) & (pb[None, :, 1] < gb[:, None, 3]))
    for i, j in zip(*np.nonzero(overlap)):
        iou[i, j] = mask_iou(gr[i], pr[j])
    rows, cols = linear_sum_assignment(-iou)
    return [(gt_anns[i]["id"], pred_anns[j]["id"], iou[i, j]) for i, j in zip(rows, cols) if iou[i, j] >= HOLD_IOU]


def route_outcomes(gt_routes, pred_routes):
    matches = {m["gt_route"]: m["iou"] for m in p2.match_routes(gt_routes, pred_routes)}
    cluster_of = defaultdict(set)
    for k, route in enumerate(pred_routes):
        for h in route:
            cluster_of[h].add(k)
    owner = {h: r for r, holds in gt_routes.items() for h in holds}
    out = []
    for r, holds in gt_routes.items():
        clusters = set().union(*(cluster_of[h] for h in holds)) if holds else set()
        others = {owner[h] for k in clusters for h in pred_routes[k] if h in owner} - {r}
        out.append({"gt_route": r, "iou": matches.get(r, 0.0), "split": len(clusters) > 1,
                    "merged": bool(others), "n_holds": len(holds)})
    return out


def grade_scores(y_true, raw):
    if len(y_true) == 0:
        return {"n": 0, "exact": np.nan, "within_1": np.nan, "mae": np.nan, "qwk": np.nan}
    y_true = np.asarray(y_true, dtype=int)
    y_pred = p3.to_grade(np.asarray(raw))
    qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic", labels=list(range(len(p3.GRADES)))) \
        if len(set(y_true) | set(y_pred)) > 1 else np.nan
    return {"n": int(len(y_true)), "exact": float(np.mean(y_pred == y_true)),
            "within_1": float(np.mean(np.abs(y_pred - y_true) <= 1)),
            "mae": float(np.mean(np.abs(y_pred - y_true))), "qwk": float(qwk)}


def wall_bootstrap(df, stat, seed=0):
    walls = df["wall"].unique()
    if len(walls) == 0:
        return [np.nan, np.nan]
    groups = {w: df[df["wall"] == w] for w in walls}
    rng = np.random.default_rng(seed)
    vals = [stat(pd.concat([groups[w] for w in rng.choice(walls, len(walls))])) for _ in range(N_BOOT)]
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def hold_stage(gt_by_wall, pred_by_wall, matches_by_wall, cat_names):
    names = list(cat_names.values())
    pos = {n: k for k, n in enumerate(names)}
    cm = np.zeros((len(names) + 1, len(names) + 1), dtype=int)
    per_wall = {}
    tot = Counter()
    for wall, gt_anns in gt_by_wall.items():
        pred_anns = pred_by_wall.get(wall, [])
        gt_cat = {a["id"]: cat_names[a["category_id"]] for a in gt_anns}
        pr_cat = {a["id"]: cat_names[a["category_id"]] for a in pred_anns}
        matched_g = {g for g, _, _ in matches_by_wall[wall]}
        matched_p = {p for _, p, _ in matches_by_wall[wall]}
        same = 0
        for g, p, _ in matches_by_wall[wall]:
            cm[pos[gt_cat[g]], pos[pr_cat[p]]] += 1
            same += gt_cat[g] == pr_cat[p]
        for g in set(gt_cat) - matched_g:
            cm[pos[gt_cat[g]], -1] += 1
        for p in set(pr_cat) - matched_p:
            cm[-1, pos[pr_cat[p]]] += 1
        c = Counter(gt=len(gt_cat), pred=len(pr_cat), tp=len(matched_g), type_ok=same)
        per_wall[wall] = dict(c)
        tot.update(c)
    prf = lambda tp, pred, gt: (tp / pred, tp / gt, 2 * tp / (pred + gt))
    p, r, f = prf(tot["tp"], tot["pred"], tot["gt"])
    pc, rc, fc = prf(tot["type_ok"], tot["pred"], tot["gt"])
    ious = [iou for ms in matches_by_wall.values() for _, _, iou in ms]
    return {
        "n_gt": tot["gt"], "n_pred": tot["pred"], "n_matched": tot["tp"],
        "localization": {"precision": p, "recall": r, "f1": f},
        "class_aware": {"precision": pc, "recall": rc, "f1": fc},
        "type_accuracy_on_matched": tot["type_ok"] / tot["tp"],
        "median_mask_iou": float(np.median(ious)),
        "confusion": {"classes": names, "matrix": cm.tolist()},
        "per_wall": per_wall,
    }


def recovery_summary(rows):
    df = pd.DataFrame(rows)
    hit = df["iou"] >= ROUTE_IOU
    macro = df.assign(hit=hit).groupby("wall")["hit"].mean()
    stat_macro = lambda d: (d["iou"] >= ROUTE_IOU).groupby(d["wall"]).mean().mean()
    stat_micro = lambda d: (d["iou"] >= ROUTE_IOU).mean()
    return {
        "n_routes": int(len(df)), "n_recovered": int(hit.sum()),
        "macro": float(macro.mean()), "macro_ci": wall_bootstrap(df, stat_macro),
        "micro": float(hit.mean()), "micro_ci": wall_bootstrap(df, stat_micro),
        "median_iou": float(df["iou"].median()), "iou_ge_0.5": float((df["iou"] >= 0.5).mean()),
        "n_split": int(df["split"].sum()), "n_merged": int(df["merged"].sum()),
        "per_wall": {w: float(v) for w, v in macro.items()},
    }


def grade_summary(table, raw, matched_only):
    keep = table["y"].notna() & raw.notna()
    if matched_only:
        keep &= table["iou"] >= ROUTE_IOU
    df = pd.DataFrame({"wall": table.loc[keep, "wall"], "y": table.loc[keep, "y"].astype(int), "raw": raw[keep]})
    s = grade_scores(df["y"], df["raw"])
    s["within_1_ci"] = wall_bootstrap(df, lambda d: grade_scores(d["y"], d["raw"])["within_1"])
    s["mae_ci"] = wall_bootstrap(df, lambda d: grade_scores(d["y"], d["raw"])["mae"])
    return s


def lowo_reference(gt_table_all, features):
    raw, _ = p3.leave_one_wall_out(p3.MODELS[GRADE_MODEL], gt_table_all, features, gt_table_all.iloc[:0])
    return grade_scores(gt_table_all["y"], raw)


def evaluate(args):
    gt = load_gt()
    categories = gt["categories"]
    cat_names = {c["id"]: c["name"] for c in categories}
    gt_coco = make_coco(gt["images"], gt["annotations"], categories)
    train_walls, val_walls = split_walls([im["file_name"] for im in gt["images"]], 0.2, 42)
    val_walls = sorted(val_walls)
    print(f"train walls {len(train_walls)}  eval walls {len(val_walls)}: {' '.join(val_walls)}")

    name_to_img = {im["file_name"]: im for im in gt["images"]}
    images, pred_anns = detect_all([os.path.join(IMG_DIR, w) for w in val_walls],
                                   [name_to_img[w]["id"] for w in val_walls],
                                   categories, os.path.join(args.out, "detections"), args.redetect)
    pred_coco = make_coco(images, pred_anns, categories)

    gt_by_wall = {w: gt_coco.img_id_to_anns[name_to_img[w]["id"]] for w in val_walls}
    pred_by_wall = {w: pred_coco.img_id_to_anns[name_to_img[w]["id"]] for w in val_walls}
    ignored = ignored_predictions(ir.load(args.ignore_regions), images, pred_by_wall, gt_by_wall)
    scored_by_wall = {w: [a for a in pred_by_wall[w] if a["id"] not in ignored.get(w, ())] for w in val_walls}
    for w, ids in ignored.items():
        print(f"{w}\t| {len(ids)} detections inside ignore regions, not scored")
    hold_matches = {w: match_holds(gt_by_wall[w], scored_by_wall[w]) for w in val_walls}
    stage_1 = hold_stage(gt_by_wall, scored_by_wall, hold_matches, cat_names)

    all_pairs = pd.read_csv(p2.PAIRWISE_DATASET)
    model_2, meta = fit_phase_2(all_pairs, train_walls)
    gt_routes_anns = gt_route_anns(gt_coco)
    gt_routes = {w: {r: {a["id"] for a in anns} for r, anns in gt_routes_anns[w].items()} for w in val_walls}

    routes_on_gt, routes_on_pred, translate = {}, {}, {}
    rec_gt, rec_pred = [], []
    for w in val_walls:
        gpairs = all_pairs[all_pairs["image_file"] == w]
        gids = sorted(set(gpairs["i_id"]) | set(gpairs["j_id"]))
        routes_on_gt[w] = segment(model_2, meta, gpairs, gids)

        ppairs, pids = wall_pairs(pred_by_wall[w], os.path.join(IMG_DIR, w), w)
        routes_on_pred[w] = segment(model_2, meta, ppairs, pids)

        tr = {p: g for g, p, _ in hold_matches[w]}
        for a in pred_by_wall[w]:
            translate[a["id"]] = None if a["id"] in ignored.get(w, ()) else tr.get(a["id"], -a["id"])
        translated = [{translate[h] for h in route} - {None} for route in routes_on_pred[w]]

        rec_gt += [{"wall": w, **o} for o in route_outcomes(gt_routes[w], routes_on_gt[w])]
        rec_pred += [{"wall": w, **o} for o in route_outcomes(gt_routes[w], translated)]
        print(f"{w}\t| gt routes {len(gt_routes[w])}  pred on gt holds {len(routes_on_gt[w])}  "
              f"pred on detected holds {len(routes_on_pred[w])}")
    stage_2 = {"gt_holds": recovery_summary(rec_gt), "pipeline": recovery_summary(rec_pred),
               "route_threshold": meta["route_threshold"], "linkage": meta["linkage"]}

    lookup = p3.build_owner_lookup(gt_routes_anns)
    gt_table_all = grade_table(gt_coco, gt_routes_anns, lookup)
    gt_table_all = gt_table_all[gt_table_all["y"].notna()].reset_index(drop=True)
    gt_table_all["y"] = gt_table_all["y"].astype(int)
    features = p3.feature_columns(gt_table_all)
    train_table = gt_table_all[gt_table_all["wall"].isin(train_walls)]
    model_3, baseline_3 = fit_phase_3(train_table, features)

    ann_by_id = {a["id"]: a for a in gt["annotations"]}
    pred_ann_by_id = {a["id"]: a for a in pred_anns}
    tables = {
        "gt_routes": grade_table(gt_coco, {w: gt_routes_anns[w] for w in val_walls}, lookup),
        "phase_2_on_gt_holds": grade_table(gt_coco, {w: {str(k): [ann_by_id[h] for h in r] for k, r in enumerate(routes_on_gt[w])} for w in val_walls}, lookup),
        "pipeline": grade_table(pred_coco, {w: {str(k): [pred_ann_by_id[h] for h in r] for k, r in enumerate(routes_on_pred[w])} for w in val_walls}, lookup, translate),
    }
    stage_3 = {}
    for name, table in tables.items():
        raw = pd.Series(model_3.predict(table[features]), index=table.index)
        table["pred_raw"] = raw
        stage_3[name] = {"all": grade_summary(table, raw, False), "matched": grade_summary(table, raw, True)}
        if name == "gt_routes":
            base = pd.Series(baseline_3.predict(table[features]), index=table.index)
            stage_3["baseline_median"] = grade_summary(table, base, False)
    stage_3["n_train_routes"] = int(len(train_table))
    stage_3["lowo_34_walls_gt_routes"] = lowo_reference(gt_table_all, features)

    funnel = route_funnel(gt_routes, rec_pred, tables["pipeline"], tables["gt_routes"], hold_matches)
    ref_path = os.path.join(REPO, p2.OUT_DIR, "metrics.json")
    reference = {}
    if os.path.exists(ref_path):
        with open(ref_path) as f:
            pw = json.load(f)["per_wall_recovery"]
        reference["phase_2_lowo_34_walls_macro"] = float(np.mean(list(pw.values())))

    summary = {"eval_walls": val_walls, "train_walls": sorted(train_walls), "detect": DETECT,
               "ignore_regions": {"path": args.ignore_regions,
                                  "ignored_detections": {w: len(ids) for w, ids in ignored.items()}},
               "hold_iou": HOLD_IOU, "route_iou": ROUTE_IOU, "grade_model": GRADE_MODEL,
               "stage_1": stage_1, "stage_2": stage_2, "stage_3": stage_3,
               "funnel": funnel, "reference": reference}
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=float)
    pd.DataFrame(rec_pred).to_csv(os.path.join(args.out, "route_outcomes_pipeline.csv"), index=False)
    pd.DataFrame(rec_gt).to_csv(os.path.join(args.out, "route_outcomes_gt_holds.csv"), index=False)
    for name, table in tables.items():
        table.drop(columns=features).to_csv(os.path.join(args.out, f"grades_{name}.csv"), index=False)

    write_coco(args.out, images, pred_anns, categories, routes_on_pred, tables["pipeline"])
    write_markdown(args.out, summary)

    import pipeline_figures as figs
    figs.render_all(args.out, summary, rec_gt, rec_pred, tables, gt_coco, pred_coco, gt_routes_anns,
                    routes_on_pred, translate, hold_matches, val_walls, IMG_DIR)
    print(open(os.path.join(args.out, "summary.md")).read())


def route_funnel(gt_routes, rec_pred, pipe_table, gt_table, hold_matches):
    detected = {g for ms in hold_matches.values() for g, _, _ in ms}
    gradeable = set(zip(gt_table.loc[gt_table["y"].notna(), "wall"], gt_table.loc[gt_table["y"].notna(), "route"]))
    holds = [gt_routes[w][r] for w, r in gradeable]
    full = sum(1 for h in holds if len(h & detected) >= 0.8 * len(h))
    recovered = sum(1 for r in rec_pred if (r["wall"], r["gt_route"]) in gradeable and r["iou"] >= ROUTE_IOU)
    graded = pipe_table[(pipe_table["iou"] >= ROUTE_IOU) & pipe_table["y"].notna()]
    within = int((np.abs(p3.to_grade(graded["pred_raw"].to_numpy()) - graded["y"].astype(int)) <= 1).sum())
    return [
        {"stage": "Gradeable labelled routes", "n": len(gradeable)},
        {"stage": "≥80% of holds detected", "n": full},
        {"stage": "Recovered as a route (IoU ≥ 0.8)", "n": recovered},
        {"stage": "Grade within ±1", "n": within},
    ]


def write_coco(out, images, anns, categories, routes_by_wall, pipe_table=None, grades=None):
    by_id = {a["id"]: a for a in anns}
    name_of = {im["id"]: im["file_name"] for im in images}
    if grades is None:
        grades = {}
        if pipe_table is not None and not pipe_table.empty:
            for wall, route, raw in zip(pipe_table["wall"], pipe_table["route"], pipe_table["pred_raw"]):
                grades[(wall, route)] = p3.GRADES[int(p3.to_grade(np.array([raw]))[0])]
    for w, routes in routes_by_wall.items():
        for k, route in enumerate(routes):
            for h in route:
                by_id[h]["attributes"] = {"route_id": str(k + 1), "route_grade": grades.get((w, str(k)), "")}
    with open(os.path.join(out, "pred_coco.json"), "w") as f:
        json.dump({"images": images, "annotations": anns, "categories": categories}, f)


def fmt_ci(v, ci, pct=True):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if pct:
        return f"{v:.1%} [{ci[0]:.0%}–{ci[1]:.0%}]"
    return f"{v:.2f} [{ci[0]:.2f}–{ci[1]:.2f}]"


def write_markdown(out, s):
    s1, s2, s3 = s["stage_1"], s["stage_2"], s["stage_3"]
    L = [f"# Pipeline evaluation — {len(s['eval_walls'])} held-out walls ({', '.join(s['eval_walls'])})", "",
         f"All three stages trained on the other {len(s['train_walls'])} walls only. "
         f"Brackets are 95% wall-bootstrap intervals ({N_BOOT} resamples).", "",
         *([f"Detections inside ignore regions (unannotated top-rope, background walls, natural rock) are "
            f"not scored and do not count against routes: "
            + ", ".join(f"{w} {n}" for w, n in s["ignore_regions"]["ignored_detections"].items()) + ".", ""]
           if s["ignore_regions"]["ignored_detections"] else []),
         "## Stage 1 — hold detection", "",
         "| | precision | recall | F1 |", "|---|---|---|---|",
         f"| localization (mask IoU ≥ {s['hold_iou']}) | {s1['localization']['precision']:.1%} | {s1['localization']['recall']:.1%} | {s1['localization']['f1']:.1%} |",
         f"| + correct hold type | {s1['class_aware']['precision']:.1%} | {s1['class_aware']['recall']:.1%} | {s1['class_aware']['f1']:.1%} |",
         "", f"{s1['n_gt']} labelled holds, {s1['n_pred']} detected, {s1['n_matched']} matched; "
         f"type accuracy on matched {s1['type_accuracy_on_matched']:.1%}; median mask IoU {s1['median_mask_iou']:.3f}.", "",
         f"## Stage 2 — route segmentation (recovery @ IoU ≥ {s['route_iou']})", "",
         "| input holds | macro | micro | recovered | median IoU | split | merged |", "|---|---|---|---|---|---|---|"]
    for key, label in (("gt_holds", "human-labelled"), ("pipeline", "detected (phase 1)")):
        r = s2[key]
        L.append(f"| {label} | {fmt_ci(r['macro'], r['macro_ci'])} | {fmt_ci(r['micro'], r['micro_ci'])} | "
                 f"{r['n_recovered']}/{r['n_routes']} | {r['median_iou']:.3f} | {r['n_split']} | {r['n_merged']} |")
    if "phase_2_lowo_34_walls_macro" in s["reference"]:
        L += ["", f"Reference: phase 2 alone, leave-one-wall-out over all 34 walls: macro {s['reference']['phase_2_lowo_34_walls_macro']:.1%}."]
    L += ["", f"## Stage 3 — grade ({s['grade_model']}, {s3['n_train_routes']} training routes)", "",
          "| routes graded | n | exact | within ±1 | MAE | QWK |", "|---|---|---|---|---|---|"]
    rows = [("median-grade baseline, labelled routes", s3["baseline_median"]),
            ("labelled routes", s3["gt_routes"]["all"]),
            ("phase 2 routes on labelled holds, IoU ≥ 0.8", s3["phase_2_on_gt_holds"]["matched"]),
            ("full pipeline, IoU ≥ 0.8", s3["pipeline"]["matched"]),
            ("full pipeline, any overlap", s3["pipeline"]["all"])]
    for label, g in rows:
        L.append(f"| {label} | {g['n']} | {g['exact']:.1%} | {fmt_ci(g['within_1'], g['within_1_ci'])} | "
                 f"{fmt_ci(g['mae'], g['mae_ci'], False)} | {g['qwk']:.3f} |")
    ref = s3["lowo_34_walls_gt_routes"]
    L += ["", f"Reference: phase 3 alone, leave-one-wall-out over all 34 walls, labelled routes (n={ref['n']}): "
          f"exact {ref['exact']:.1%}, within ±1 {ref['within_1']:.1%}, MAE {ref['mae']:.2f}, QWK {ref['qwk']:.3f}.",
          "", "## Route funnel (full pipeline)", "", "| stage | routes |", "|---|---|"]
    L += [f"| {f['stage']} | {f['n']} |" for f in s["funnel"]]
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("\n".join(L) + "\n")


def predict(args):
    gt = load_gt()
    categories = gt["categories"]
    paths = [os.path.abspath(p) for p in args.images]
    images, anns = detect_all(paths, list(range(1, len(paths) + 1)), categories,
                              os.path.join(args.out, "detections"), args.redetect)
    coco = make_coco(images, anns, categories)
    model_2, meta = p2.load_model()

    gt_coco = make_coco(gt["images"], gt["annotations"], categories)
    gt_routes_anns = gt_route_anns(gt_coco)
    gt_table = grade_table(gt_coco, gt_routes_anns, p3.build_owner_lookup(gt_routes_anns))
    gt_table = gt_table[gt_table["y"].notna()].reset_index(drop=True)
    features = p3.feature_columns(gt_table)
    model_3, _ = fit_phase_3(gt_table, features)

    by_id = {a["id"]: a for a in anns}
    routes_by_wall, grades = {}, {}
    for path, im in zip(paths, images):
        w = im["file_name"]
        pairs, ids = wall_pairs(coco.img_id_to_anns[im["id"]], path, w)
        routes_by_wall[w] = segment(model_2, meta, pairs, ids)
        table = p3.build_table(coco, {w: {str(k): [by_id[h] for h in r] for k, r in enumerate(routes_by_wall[w])}})
        if not table.empty:
            for route, raw in zip(table["route"], model_3.predict(table[features])):
                grades[(w, route)] = p3.GRADES[int(p3.to_grade(np.array([raw]))[0])]
        print(f"{w}\t| {len(ids)} holds  {len(routes_by_wall[w])} routes  "
              f"{sum(1 for k in grades if k[0] == w)} graded")
    os.makedirs(args.out, exist_ok=True)
    write_coco(args.out, images, anns, categories, routes_by_wall, grades=grades)

    import pipeline_figures as figs
    for path, im in zip(paths, images):
        figs.predict_overlay(args.out, path, coco.img_id_to_anns[im["id"]], routes_by_wall[im["file_name"]], grades, im["file_name"])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--out", default=OUT_DIR)
    e.add_argument("--redetect", action="store_true")
    e.add_argument("--ignore-regions", default=ir.IGNORE_REGIONS_PATH)
    p = sub.add_parser("predict")
    p.add_argument("images", nargs="+")
    p.add_argument("--out", default=os.path.join(OUT_DIR, "predict"))
    p.add_argument("--redetect", action="store_true")
    args = ap.parse_args()
    evaluate(args) if args.mode == "evaluate" else predict(args)


if __name__ == "__main__":
    main()
