"""
Per-wall regions outside the annotation scope (unlabelled top-rope sections, background
walls, natural-rock holds). A prediction with at least MIN_INSIDE of its mask inside a
region is neither a true nor a false positive.

File format, coordinates in the annotation frame (EXIF-applied):
    {"rule": "...", "walls": {"06.jpg": [{"reason": "...", "polygon": [x0, y0, x1, y1, ...]}]}}
"""

import json
import os

import cv2
import numpy as np

IGNORE_REGIONS_PATH = "/home/public/rwiddop/ignore_regions.json"
MIN_INSIDE = 0.5


def load(path=IGNORE_REGIONS_PATH):
    if not path or not os.path.exists(path):
        return {}
    with open(path) as f:
        walls = json.load(f)["walls"]
    return {w: [np.asarray(r["polygon"], dtype=float).reshape(-1, 2) for r in regions]
            for w, regions in walls.items() if regions}


def region_mask(polygons, width, height):
    m = np.zeros((height, width), dtype=np.uint8)
    for p in polygons:
        cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
    return m.astype(bool)


def inside_fraction(mask, x0, y0, local):
    total = int(local.sum())
    if total == 0:
        return 0.0
    H, W = mask.shape
    h, w = local.shape
    ax0, ay0, ax1, ay1 = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
    if ax1 <= ax0 or ay1 <= ay0:
        return 0.0
    inter = (mask[ay0:ay1, ax0:ax1] & local[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0]).sum()
    return float(inter) / total


def polygon_local(points):
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    x0, y0 = np.floor(pts.min(axis=0)).astype(int)
    x1, y1 = np.ceil(pts.max(axis=0)).astype(int)
    local = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
    cv2.fillPoly(local, [np.round(pts - (x0, y0)).astype(np.int32)], 1)
    return int(x0), int(y0), local.astype(bool)


def is_ignored(mask, x0, y0, local):
    return mask is not None and inside_fraction(mask, x0, y0, local) >= MIN_INSIDE
