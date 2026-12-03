# Indoor Climbing Route Segmentation and Grade Classification

## Objective

This is an honors thesis project at the University of Massachusetts Lowell. The goal is to build a dataset of photographs of indoor bouldering walls, then train models that take a photo of a wall, find every hold, group the holds into individual routes, and predict each route's V-grade.

## Pipeline

The problem is split into three stages, each trained and evaluated on its own:

1. **Hold detection and typing.** A Mask R-CNN segments every hold on the wall and classifies its type (jug, crimp, sloper, ...).
2. **Route segmentation.** An XGBoost classifier scores every pair of holds on a wall for the probability that they belong to the same route, and agglomerative clustering turns those scores into routes.
3. **Grade prediction.** An XGBoost regressor predicts a V-grade from features of each route's holds (types, sizes, spacing, extent).

```mermaid
flowchart TD
    A[Bouldering Wall Images] -->|CVAT| B(Raw COCO Annotations)
    B -->|ann_preprocessor.py| C(Cleaned COCO Annotations)
    C & A -->|prepare_tiles.py| D[(Tiled Image Dataset)]
    D -->|phase_1_cnn.py| E((Phase 1 Model))
    E -.->|phase_1_eval.py| I[Hold Masks & Types]
    A & C -->|prepare_pairwise.py| G[(Pairwise Hold Dataset)]
    G -->|phase_2_xgboost.py| H((Phase 2 Model))
    H -.-> J[Segmented Routes]
    C & J -->|phase_3.py| L((Phase 3 Model))
    L -.-> M[Route Grades]
    I -. not yet connected .-> G
```

Each stage is currently trained on ground-truth inputs: phase 2 uses the annotated hold masks rather than phase 1's predictions, and phase 3 grades routes built from those annotated masks. Connecting phase 1's output to phase 2 is the remaining integration step (see [Overall Pipeline Metrics](#overall-pipeline-metrics)).

## Dataset

The dataset was created for this project. Every image is a photograph of a bouldering wall at an indoor climbing gym, shot head-on so the wall fills the frame (4000x2252 px). Images were annotated in the [Computer Vision Annotation Tool (CVAT)](https://app.cvat.ai/) by drawing a polygon around each hold in the foreground. Each polygon's class is the hold type, and its attributes are `route_id` and `route_grade`.

| Stat | Value |
|---|---|
| Wall images | 34 |
| Annotated holds (incl. volumes) | 3858 |
| Holds assigned to a route | 3652 |
| Volumes (no route) | 206 |
| Routes | 331 |
| Graded routes (non-`INC`) | 181 |
| Routes per wall | median 9, range 4-20 |
| Holds per route | median 11, range 1-28 |
| Grade range | V0- to V8+ |

**Hold types:** foot 1019, jug 991, crimp 555, sloper 485, pinch 302, edge 241, volume 206, pocket 59.

**Grades:** INC 150, V5 26, V8+ 25, V3 22, V4 21, V2 20, V0- 17, V6 17, V1 17, V7 16.

Annotation conventions:

- **Routes are defined by colour.** All holds on one route share a colour. Where two adjacent routes share a colour, the annotator separated them using the physical start/finish tags on the wall. Those tags are not annotated, so the models never see them.
- **`route_id` is unique only within one image.** The global key is `(image, route_id)`.
- **`INC` means incomplete, not a difficulty.** The route is cut off at the edge of the frame, so its grade can't be confirmed. Its visible holds are still fully annotated.
- **Volumes have no route.** Volumes are large shared features that any nearby route may use, so they are excluded from route grouping.

`ann_preprocessor.py` cleans the raw CVAT export. It drops empty images and unused categories, validates grades, reports conflicting grades within a route, and merges the sparse ends of the grade scale (`VB`/`V0` become `V0-`; `V8`-`V12` become `V8+`). Category ids are non-contiguous after pruning (`volume 1, jug 3, crimp 4, pocket 5, sloper 6, pinch 7, edge 8, foot 9`), so every consumer remaps them to contiguous labels.

### Train/validation split

Phase 1 uses a **wall-level** split (seed 42, 20% validation), so all tiles from one wall land on the same side and no wall is seen in both. The validation walls are `06, 13, 16, 20, 21, 27, 32`. Phases 2 and 3 have too few independent walls for a single held-out split, so they use **leave-one-wall-out** cross-validation over all 34 walls.

## Phase 1: Hold Segmentation and Classification

### Model

Phase 1 is a Mask R-CNN instance segmentation model (`maskrcnn_resnet50_fpn_v2`, ResNet-50 FPN backbone, torchvision's COCO-pretrained weights). The box and mask predictor heads are replaced with heads sized for 8 hold types plus background. For each hold it outputs a bounding box, a segmentation mask, a type label, and a confidence score.

| Setting | Value |
|---|---|
| Optimizer | AdamW, lr 4e-4, weight decay 1e-5 |
| Schedule | MultiStepLR, x0.1 at epochs 45 and 60 |
| Epochs | 70 |
| Batch size | 16 per GPU, 2 GPUs (DDP) |
| Precision | FP16 mixed precision (`GradScaler`) |
| Input scale | 800 px tiles resized to a random shorter side in {1000, 1200, 1400, 1600}, max 1600 |
| Checkpoint selection | Best validation mAP@[.5:.95], computed every epoch |

The multi-scale resize upsamples tiles, which gives the backbone more pixels on small holds. Feet and small crimps can be only ~20 px across in the original photo.

#### Evaluation (Whole-Wall Inference)

The model is trained on tiles but has to run on full walls. `phase_1_eval.py` slides a 1600 px window with 66% overlap across the full 4000x2252 image and runs the model on each window. It then maps the detections back to wall coordinates and merges the duplicates from overlapping windows:

- **Greedy NMS** (IoU >= 0.5) removes ordinary duplicates, processed in score order.
- **Seam-fragment suppression** handles holds that straddle a window edge. A detection touching an interior window edge is a candidate fragment, and it is dropped if 80% or more of it lies inside a higher-ranked detection.
- **Volumes never absorb holds.** Holds are bolted onto volumes and sit inside a volume's box legitimately, so a volume can only suppress other volumes.

The per-window detection cap is raised to 500 so dense walls are not capped on recall.

Matching is **class-aware**: a detection is a true positive only if its box IoU with a ground-truth hold is at least 0.5 *and* its predicted type is correct. Metrics are reported at a score threshold of 0.6. A **class-agnostic** matching pass is reported alongside, which separates "did it find the hold" from "did it type the hold correctly". mAP is COCO-style, averaged over IoU 0.50:0.95 and over classes.

**Ignore regions.** Two validation walls contain real holds that were deliberately left unannotated: on `06.jpg` only the bouldering half was labelled (the top-rope section was not), and `27.jpg` has natural-rock holds, which have no hold type, plus a second wall visible in the background. Scoring these as false positives would penalize the model for finding real holds. `ignore_regions.json` marks those areas, drawn from the photos by annotation scope rather than around the model's errors, and a detection with at least half its mask inside one is neither a true nor a false positive. Raw numbers are saved alongside; `--ignore-regions ""` turns this off.

### Dataset

Full-resolution walls are too large to train a detector on directly, so `prepare_tiles.py` cuts each wall into 800x800 tiles with a sliding window at 66% overlap. A hold is included in a tile if at least 35% of its bounding box falls inside the tile. Its polygon is clipped and translated into tile coordinates. Tiles with no qualifying holds are kept as negatives, so the model also trains on background (bare wall, mats, people, other walls).

| Stat | Value |
|---|---|
| Tile size | 800 px |
| Tile overlap | 66% |
| Minimum hold overlap | 35% of bbox |
| Training tiles | 2457 (27 walls) |
| Validation tiles | 637 (7 walls) |
| Positive tiles | 2613 |
| Negative tiles | 481 |
| Total tiles | 3094 |
| Hold instances | 31953 (26135 train / 5818 val) |

The heavy overlap means each hold appears in many tiles at different positions, which acts as translation augmentation. On top of that, `TiledWallDataset` applies the following to training tiles only:

- colour jitter with p = 0.5 (brightness, contrast and saturation +/-0.2, hue +/-0.1)
- Gaussian blur with p = 0.5 (kernel 3, 5 or 7)
- horizontal flip with p = 0.5

Vertical flips are deliberately disabled, because walls have a consistent up direction. Validation tiles are not augmented.

### Results

Whole-wall evaluation on the 7 held-out walls (729 ground-truth objects), score threshold 0.6, IoU 0.5, with ignore regions (50 detections not scored: 38 on `06.jpg`, 12 on `27.jpg`):

| Metric | Class-aware | Class-agnostic (localization only) |
|---|---|---|
| Precision | 0.819 | 0.973 |
| Recall | 0.793 | 0.942 |
| F1 | 0.806 | 0.958 |

| Metric | Value |
|---|---|
| mAP@0.50 | 0.719 |
| mAP@0.75 | 0.705 |
| mAP@[.5:.95] | 0.672 |
| Type accuracy on found holds | 84.1% |
| Mean matched box IoU | 0.945 |
| Mean matched mask IoU | 0.931 |

| Class | Val GT | AP@[.5:.95] |
|---|---|---|
| pocket | 18 | 0.857 |
| foot | 228 | 0.764 |
| volume | 39 | 0.732 |
| jug | 163 | 0.723 |
| pinch | 58 | 0.611 |
| crimp | 109 | 0.599 |
| sloper | 78 | 0.570 |
| edge | 36 | 0.521 |

Without ignore regions, localization precision is 0.909 (F1 0.925), class-aware precision 0.765 (F1 0.778), and mAP@[.5:.95] 0.665. Recall is the same either way.

**Finding holds is mostly solved; typing them is the harder part.** Class-agnostic, the model finds 94% of holds with 97% precision, and the masks it produces are tight (0.93 mean mask IoU). Most of the drop from 0.958 to 0.806 F1 comes from type errors on holds it did find. The largest confusions are sloper predicted as jug (22), crimp predicted as foot (17), and foot/edge predicted as crimp/jug (7 each). These follow real ambiguities in the taxonomy:

- Jug vs sloper is a continuum, and the difference is often only visible in 3D.
- Crimp vs foot depends on how the setter uses the hold, not only on what it looks like.
- Edge is the smallest hand class and overlaps both crimp and jug.

AP is nearly flat from IoU 0.50 to 0.90 and falls off only at 0.95, which confirms that localization is not the bottleneck.

The weakest wall is `06.jpg` (class-aware precision 0.74, recall 0.62); its low recall comes from holds missed inside the labelled half, not from the unlabelled top-rope section. The other six fall between 0.77 and 0.91 on both.

## Phase 2: Route Segmentation

### Model

Route IDs have no fixed label set. They are arbitrary per image, and any relabelling of the routes is equally correct. So "which route is this hold on" cannot be trained directly. Phase 2 instead predicts **edges**: for every pair of holds on the same wall, an XGBoost binary classifier predicts `P(same route)`. A clustering step then turns those pairwise probabilities into routes:

1. **Pairwise scorer.** XGBoost `binary:logistic`, depth 3, 400 rounds, learning rate 0.05, subsample 0.8, column sample 0.8, `min_child_weight` 3, `hist` tree method.
2. **Clustering.** Average-linkage agglomerative clustering on the distance matrix `1 - P(same route)`, cut at a route threshold of 0.30 (merge while the average affinity between two clusters is above 0.30). The number of routes is never specified. It falls out of the threshold.

Every pair feature is **symmetric** (`abs`, `min`/`max`, a ratio, or a distance), so `P(i, j) = P(j, i)`. Hold types enter as plain integers rather than XGBoost categoricals, so they mean the same thing at inference no matter which types a given wall happens to contain.

A run trains 35 models: 34 leave-one-wall-out fold models, which produce every reported metric, and one final model trained on all 34 walls, which is the only one saved (`models/checkpoints/phase_2.json`, with its feature order, threshold and linkage in `phase_2_metadata.json`). The final model is never used for evaluation, since it has seen every wall. At inference, `load_model()` and `predict_routes_per_wall(model, metadata, pairs)` turn one wall's pairs into a list of predicted routes, each a set of hold ids.

**Why not DBSCAN.** The first approach clustered holds directly on colour and position with DBSCAN, using hand-tuned colour bins and distance thresholds. Its ceiling turned out to be structural:

- Routes run vertically and sit side by side, so the vertical gap between holds says almost nothing (`dy` alone has AUC 0.50) while the horizontal gap says a lot (`dx` alone, AUC 0.83). No single isotropic `eps` can separate routes.
- Even anisotropic DBSCAN uses a hard threshold, so it cannot combine several weak cues into a soft decision boundary.

The learned pairwise scorer more than doubled route recovery under the same evaluation:

| Method | Recovery @0.8 IoU |
|---|---|
| DBSCAN, colour partition + spatial (best of 42-point sweep) | 33.8% |
| Hand-coded colour + anisotropic DBSCAN | 36.9% |
| Learned pairwise, colour + distance (DBSCAN's features) | 37.3% |
| Learned pairwise, + separate `dx` / `dy` | 53.5% |
| Learned pairwise, + hold area / type / chroma | 73.9% |
| **Current model** (raw-pixel spatial features + hue histogram EMD) | **83.1%** |

*(Rows above the last are from an earlier snapshot of the dataset and are kept as an ablation. Compare their ordering, not their absolute values.)*

#### Evaluation

The headline metric is **route recovery at IoU >= 0.8**: the fraction of ground-truth routes that have a predicted route whose hold set overlaps them with IoU of at least 0.8.

- **Matching.** Predicted routes are matched one-to-one to ground-truth routes with the Hungarian algorithm on hold-set IoU. That is the standard way to score a clustering against labels that may be permuted.
- **Why 0.8.** Grading consumes whole routes. A route missing a third of its holds, or with another route's holds mixed in, produces distorted grading features, so partial recovery is not counted as success.
- **Macro and micro.** Macro is the mean over walls, so every wall counts equally. Micro is total routes recovered over total routes. Both are reported, because a few dense walls hold a large share of the routes.
- **Leave-one-wall-out.** Each wall is scored by a model that never saw it. The wall, not the pair, is the unit of independence: 231k pairs come from only 34 walls.

**Pair metrics are diagnostics, not the target.** Pair PR-AUC averages over 231k pairs, but whether a route clears 0.8 IoU is decided by a handful of boundary pairs. Changes that improve one often hurt the other:

| Change | Pair PR-AUC | Route macro recovery |
|---|---|---|
| all-pair distance normalization | 0.914 -> 0.905 (down) | 0.784 -> 0.822 (up) |
| + wall-context features | 0.914 -> 0.918 (up) | 0.784 -> 0.776 (down) |

Features are therefore selected on route recovery.

### Dataset

`prepare_pairwise.py` reads each wall image and its annotations and extracts per-hold statistics from the pixels inside each polygon. It works in OpenCV Lab colour space, and it erodes each mask slightly first so that edge pixels from the wall behind the hold don't leak in. It then builds every within-wall pair of route-assigned, non-volume holds.

| Stat | Value |
|---|---|
| Walls | 34 |
| Holds | 3652 |
| Pairs | 231302 |
| Positive (same-route) pairs | 10.4% |

The 20 pair features:

| Family | Features | Rationale |
|---|---|---|
| Position | `dx`, `dy`, `distance` | Horizontal and vertical gaps are kept separate because routes run vertically: separating them was worth +16 points on its own. Raw pixels, not divided by hold size (see below). |
| Colour (Lab) | `L_diff`, `a_diff`, `b_diff`, `distance_ab` | a\*b\* is the median over each hold's most saturated quarter of pixels, which reads the plastic and not the chalk or shadow. L (lightness) is kept but is dominated by shading: its within-route spread is about 3x the a\*b\* spread. |
| Chroma | `c75_diff`, `c95_diff`, `chroma_min`, `chroma_max` | Saturation. Tells the model when a hold is grey, white or black, so its hue is unreliable. |
| Hue histogram | `hue_emd`, `hue_conf_diff`, `hue_conf_min`, `hue_conf_max` | Explained below. |
| Type | `cat_min`, `cat_max`, `same_cat` | Hold types from the annotations. |
| Size | `area_ratio`, `absolute_area` | Holds on one route are often from the same set. |

**Hue histogram EMD.** Each hold gets a 16-bin hue histogram, weighted by chroma and soft-binned. `hue_emd` is the circular earth mover's distance between two holds' histograms. EMD responds continuously to small hue shifts that fall within one bin, which bin-by-bin comparisons cannot see, and its circular form keeps red at the +/-180 degree wraparound from reading as maximally different from other reds. `hue_conf` is the fraction of a hold's pixels saturated enough to have a meaningful hue. It lets the model discount `hue_emd` for white, black or chalked holds, about a quarter of all holds. Only the single `hue_emd` value reaches the model, not the 16 raw bins, because 34 walls is too few to learn from per-bin features.

**Why raw pixels.** An earlier version divided distances by each wall's median hold size, so they would be in "hold units". Hold size turned out to vary about twice as much across walls as route spacing does (coefficient of variation 0.26 vs 0.14). It depends on camera distance and on how many small feet the setters used, and neither predicts how far apart routes are. Removing the normalization was worth **+7.2 points** of route recovery. The tradeoff is that the model relies on the framing convention: walls must be photographed head-on, filling the frame.

### Results

Leave-one-wall-out over 34 walls, ground-truth hold masks:

| Route-level | Value |
|---|---|
| Recovery @0.8 IoU, macro | **0.831** (sd 0.191) |
| Recovery @0.8 IoU, micro | **0.776** (257 / 331 routes) |
| Predicted routes | 341 (vs 331 true) |
| Walls with every route recovered | 15 / 34 |
| Median matched-route IoU | 1.000 |
| Matched routes with IoU >= 0.5 | 93.1% |

| Pair-level | Value |
|---|---|
| Pooled PR-AUC | 0.923 |
| Per-wall PR-AUC | mean 0.941, sd 0.072, min 0.658 |
| Precision / recall / F1 @0.40 | 0.842 / 0.885 / 0.863 |

Feature importance (gain): `hue_emd` 27.0%, `distance_ab` 21.8%, `dx` 13.0%, `distance` 8.3%, `b_diff` 5.7%, `L_diff` 4.6%, `chroma_max` 4.6%. All other features are under 3%, and hold type and size together are under 4%.

**Most routes are recovered exactly. The failures are concentrated on dense walls.** The median matched route is a perfect match, and 15 walls come out with every route right. Recovery drops steeply with the number of routes on a wall (Spearman rho = -0.745, p < 0.0001). The worst walls are `02.jpg` (0.35, 20 routes), `29.jpg` (0.44) and `00.jpg` (0.50). On those walls the model over-splits some routes and over-merges others *at the same threshold*, so no global or per-wall threshold fixes them. Six alternative clustering methods were tried, and none beat average linkage.

**The remaining errors look like missing information rather than a modelling failure.** A model trained and tested on halves of a single wall's own holds, with that wall's own lighting and colours available, does no better than the leave-one-wall-out model (mean pair PR-AUC gap -0.010). On the hardest walls, adjacent same-colour routes cannot be told apart from colour, position, size and type at all. The human annotator could not separate them from those cues either; they used the physical start/finish tags. Annotating those tags is the most promising next step.

## Phase 3: Route Grade Classification

### Model

Grades are ordinal (V3 is between V2 and V4) and there are only 181 graded routes, so phase 3 is a **regressor** rather than a 9-way classifier. The raw prediction is rounded to the nearest grade and clipped to V0- to V8+. Three models are compared:

| Model | Settings |
|---|---|
| Baseline | Always predicts the median grade |
| Ridge | Median imputation, standardization, alpha 10 |
| **XGBoost** | 300 trees, depth 3, learning rate 0.03, subsample 0.8, column sample 0.6, `min_child_weight` 3 |

Grading is kept separate from detection because a grade belongs to a route, not an image: one wall has 4 to 20 routes of different grades. A graph neural network was also ruled out, since 181 route graphs are far too few to train one.

#### Evaluation

Phase 3 uses leave-one-wall-out cross-validation, the same as phase 2. Each wall's routes are graded by a model trained on the other 33 walls. Routes are graded in two settings:

1. **Ground-truth routes.** The annotated routes, which measure the grader on its own.
2. **Phase 2 routes.** The routes phase 2 predicted under leave-one-wall-out. Each predicted route takes the grade of the ground-truth route that owns most of its holds. Results are reported for all such routes and for the subset that matches a true route at IoU >= 0.8.

Metrics:

| Metric | Meaning |
|---|---|
| Exact | Predicted grade equals the true grade |
| Within 1 | Prediction is within one grade, roughly the disagreement between gyms and between climbers |
| MAE | Mean absolute error, in grades |
| QWK | Quadratic weighted kappa: agreement on an ordinal scale, with large misses penalized more. 0 is chance, 1 is perfect. |

### Dataset

Phase 3 builds one row per route from the annotations, with 43 features. All lengths and areas are divided by the wall's median hold size, because a move's difficulty depends on its physical length, not its length in pixels.

| Family | Features |
|---|---|
| Counts | `n_holds`, `n_hands`, `n_feet`, and `n_<type>` / `frac_<type>` for each of the 7 hold types |
| Hold size | mean / max / min / std of hand-hold area and foot-hold area |
| Moves | mean / max / min / std of the distance between consecutive hand holds, ordered bottom to top |
| Spacing | mean / max / min / std of hand-to-nearest-hand, hand-to-nearest-foot, and foot-to-nearest-foot distances |
| Extent | Route height and width |

Routes with fewer than 3 typed holds are skipped, `INC` routes are dropped from training, and volumes are excluded. Statistics over an empty set (for example foot spacing on a route with no feet) are left as NaN rather than 0, which XGBoost handles natively. This leaves **181 graded routes on 34 walls**, spread over 9 grades with 16 to 26 routes each.

### Results

Leave-one-wall-out, 181 ground-truth routes:

| Model | Exact | Within 1 | MAE | QWK |
|---|---|---|---|---|
| Baseline (median) | 11.6% | 38.1% | 2.15 | 0.000 |
| Ridge | 23.2% | 61.9% | 1.41 | 0.669 |
| **XGBoost** | **30.4%** | **71.8%** | **1.14** | **0.766** |

XGBoost on phase 2's predicted routes:

| Routes graded | n | Exact | Within 1 | MAE | QWK |
|---|---|---|---|---|---|
| Ground-truth routes | 181 | 30.4% | 71.8% | 1.14 | 0.766 |
| All phase 2 routes | 185 | 29.7% | 71.4% | 1.17 | 0.743 |
| Phase 2 routes with IoU >= 0.8 | 145 | 30.3% | 75.9% | 1.06 | 0.792 |

Most important features: `n_jug` (24.8%), `frac_jug` (8.6%), `n_holds`, `hand_area_min`, `move_max`, `n_foot`, `move_mean`, `frac_crimp`.

**The grader captures the overall difficulty trend, but not individual grades.** Nearly three quarters of predictions are within one grade, and a QWK of 0.77 shows strong ordinal agreement. Exact accuracy is 30%, against 11% for always predicting the median.

The features behave as climbers would expect. The number of jugs is the strongest signal, because easy routes are mostly jugs. Next come the smallest hand hold and the longest move: hard routes have small holds and long reaches.

The confusion matrix shows **regression to the mean** at both ends. V0- routes are mostly predicted as V1, and V8+ routes are mostly predicted as V6-V7. This is expected from a regressor trained on 16 to 26 examples per grade.

Grading phase 2's routes instead of the annotated ones costs almost nothing (QWK 0.766 to 0.743). On the well-segmented routes it scores slightly *higher*, likely because cleanly segmented routes are also the easier, less ambiguous ones. So the phase 2 to phase 3 handoff is not a bottleneck.

## Overall Pipeline Metrics

**Phase 2 to phase 3** is measured end to end above. Grading phase 2's leave-one-wall-out route predictions gives 71.4% within one grade (QWK 0.743), against 71.8% (QWK 0.766) on the annotated routes.

**Phase 1 to phase 2 is not connected yet.** Phase 1 outputs COCO-format hold predictions, and the remaining step is a script that turns one wall's predictions into pairwise rows, calls `predict_routes_per_wall`, and passes the routes to phase 3. Every phase 2 and phase 3 number above uses **annotated hold masks and types**. Running on phase 1's predictions will be lower: predicted masks shift each hold's colour statistics and position, and type errors feed straight into phase 3, whose strongest feature is the jug count.

## Repository Layout

```
data_preprocessing/
  ann_preprocessor.py    clean and validate the CVAT COCO export
  prepare_tiles.py       tile walls into phase 1 train/val COCO (wall-level split)
  prepare_pairwise.py    per-hold Lab / hue features -> within-wall pair table
  prepare_crops.py       per-hold square crops + crop-level COCO (for a future hold-crop model)
  prepare_tabular.py     alternative route-level feature table (96 columns) for grading
datasets/
  tiled_wall_dataset.py  phase 1 training dataset with augmentation
  whole_wall_dataset.py  full-wall dataset
  cropped_hold_dataset.py
models/
  phase_1_cnn.py         Mask R-CNN training; also tiled inference helpers
  phase_1_eval.py        whole-wall evaluation of the phase 1 checkpoint
  phase_2_xgboost.py     pairwise scorer, LOWO evaluation, clustering, inference API
  phase_2_figures.py     phase 2 figures
  phase_3.py             grade regression, LOWO evaluation on GT and phase 2 routes
```

Images (`/home/public/rwiddop/images/`), derived datasets, checkpoints and figures are not tracked in git.

## Usage

Create the environment with `conda env create -f environment.yml`, then run the scripts from the repository root.

```bash
# clean the CVAT export
python data_preprocessing/ann_preprocessor.py instances_default.json annotations.json

# phase 1
python data_preprocessing/prepare_tiles.py <img_dir> annotations.json <out_dir>
CUDA_VISIBLE_DEVICES=2,3 NCCL_P2P_DISABLE=1 torchrun --standalone --nproc_per_node=2 models/phase_1_cnn.py
python models/phase_1_eval.py --walls val

# phase 2 (input/output paths are constants at the top of each script)
python data_preprocessing/prepare_pairwise.py
python models/phase_2_xgboost.py        # asks for a tuning-log note when it finishes
python models/phase_2_figures.py

# phase 3 (reads models/figures/phase_2/predicted_routes.json)
python models/phase_3.py
```

`NCCL_P2P_DISABLE=1` is required on the department GPU machine, where multi-GPU training otherwise hangs.

## License

GPL-3.0. See [LICENSE](LICENSE).
