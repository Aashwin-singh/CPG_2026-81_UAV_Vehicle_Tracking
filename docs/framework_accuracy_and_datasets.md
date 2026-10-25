# Framework: improving detection and tracking accuracy, and new datasets

**Goal.** Raise the accuracy of both branches (YOLO detection and FELNet + Kalman
tracking) and compare against other published UAV trackers **like for like**,
on more than two datasets. This document is the plan: where we stand, what
must change before any comparison is fair, the improvement candidates, the
datasets, and the phases.

---

## 1. Where we stand

Held-out test, shipping configuration (`RESULTS_SUMMARY.md` §1–2):

| | UAVDT (ours) | UAVDT (JMDST paper) | VisDrone (ours) | VisDrone (JMDST paper) |
|---|---:|---:|---:|---:|
| HOTA | 47.8 | 60.1 | **49.3** | 46.4 |
| MOTA | 55.4 | 67.3 | 44.6 | 44.9 |
| IDF1 | 59.7 | 73.5 | 59.7 | 62.4 |
| FPS | 62.9 | 26.6 | 31.8 | 18.6 |

**These are on our own seeded splits, not the official ones** (and the
paper's splits are unpublished), so none of these comparisons is like for like.

### Published UAV trackers on the official test sets

As reported in AMOT's comparison tables (Ma et al., arXiv 2508.01730, Tables
1–2; read this session). Each method's numbers are as published by its
authors; **re-check each against its own paper before quoting**.

| Method | VisDrone2019 test-dev MOTA | IDF1 | UAVDT test MOTA | IDF1 |
|---|---:|---:|---:|---:|
| ByteTrack (2022) | 35.7 | 37.0 | 41.6 | 59.1 |
| UAVMOT (CVPR 2022) | 36.1 | 51.0 | 46.4 | 67.3 |
| OC-SORT (2023) | 39.6 | 50.4 | 47.5 | 64.9 |
| FOLT (ACM MM 2023) | 42.1 | 56.9 | 48.5 | 68.3 |
| STCMOT (2024) | 41.2 | 52.0 | 49.2 | 69.8 |
| DroneMOT (ICRA 2024) | 43.7 | 58.6 | 50.1 | 69.6 |
| DFA-MOT (2025) | 42.9 | 58.3 | 49.9 | 69.3 |
| MM-Tracker (2025) | 44.7 | 58.3 | 51.4 | 68.9 |
| AMOT (2025) | **46.0** | **61.4** | **55.1** | **74.7** |

Most of these report MOTA/IDF1 only, not HOTA. Several papers state that
VisDrone is scored on **five classes (pedestrian, car, van, truck, bus)** with
the official toolkit. Our system tracks four vehicle classes. **Decision
needed (§2.3).**

---

## 2. Step zero: an official, contamination-free protocol

### 2.1 Our current splits overlap the official test sets

Checked on disk this session:

* **VisDrone:** `Datasets/VisDrone_MOT` holds the official
  train 56 / val 7 / test-dev 17 sequences. Our splits re-mix 65 of them, and
  **our train split contains 7 official test-dev sequences**.
* **UAVDT:** the official MOT test set is the 20 sequences in the toolkit's
  `UAV-benchmark-MOTD_v1.0/RES_MOT/*/*/` (M0203 M0205 M0208 M0209 M0403 M0601
  M0602 M0606 M0701 M0801 M0802 M1001 M1004 M1007 M1009 M1101 M1301 M1302
  M1303 M1401). **Our train split contains 5 of them** (M0209 M0601 M0606
  M0801 M1303); our val and test are drawn from them too.

Consequence: the current detector and FELNet **cannot be evaluated on the
official test sets**. They have trained on part of them. Our existing results
stay valid on our own splits, but every official comparison needs models
retrained on the official train splits.

### 2.2 The protocol

| | VisDrone2019-MOT | UAVDT-MOT |
|---|---|---|
| Train | official train (56) | official train (30) |
| Tune (our val) | official val (7) | a seeded subset of the official train, kept out of training |
| Test, touched once | official test-dev (17) | official test (20) |
| Scored by | our evaluator, **cross-checked against TrackEval** on the same files | same, plus the official MATLAB toolkit if feasible |

* Retrain YOLO (same recipe: yolo11m, lr0 0.0025) and FELNet on the official
  train splits only. Keep one configuration for both datasets.
* The UAVDT toolkit ships baseline results (SORT, DSORT, IOU, CMOT, GOG, MDP,
  SMOT, CEM, each on 4 detectors) for exactly the test sequences. Scoring them
  with our evaluator gives a free like-for-like baseline table *and* validates
  our evaluator against published numbers.
* Our HOTA is our own implementation (invariants 6–7). Cross-check it against
  TrackEval before quoting HOTA beside other papers.

### 2.3 Decision for you: which classes on VisDrone?

| Option | Comparable to | Cost |
|---|---|---|
| (a) Vehicles only (car, van, truck, bus): current system | the JMDST paper; not the 5-class tables | none; we state the protocol difference |
| (b) Add pedestrian: retrain the detector with 5 classes | the 5-class tables above | detector retrain; FELNet sees people too; may cost vehicle accuracy |

---

## 3. What limits accuracy today (our evidence)

| Evidence | Source | Points to |
|---|---|---|
| The detector upgrade (yolo11n → yolo11m, low LR) was the largest single gain: UAVDT val HOTA 38.7 → 44.3 | log 2026-08-06 | **detection branch** |
| 94% (UAVDT) / 82% (VisDrone) of ID switches follow a detection gap | `RESULTS_SUMMARY.md` §4.2 | detection recall; tracking through gaps |
| Gap histogram peaks at 4–5 frames (= confirmation N = τ+1) with a second mass at 10+ frames | §4.2 | re-acquisition latency; long-gap re-identification |
| Per-sequence MOTA spans 74.9 → 2.1 on one split | §6.1 | a few hard sequences dominate; analyse them |
| FELNet localisation IoU 0.634 (val); its embeddings barely separate identities (different-ID similarity ~0.11) | §4.1 | tracking-branch box quality; IoU-only association |
| UAVDT DetA 48.7 vs paper 59.0 | §2.3 | detection / partial labelling (MOTA caveat) |

---

## 4. Improvement candidates

Each candidate is a hypothesis with a measurable test on **val**. Ordered by
expected value for its cost. One at a time, as always.

### Detection branch

| ID | Change | Why | Test |
|---|---|---|---|
| D1 | Inference size 640 → 960/1280 (same weights, then retrain at that size) | UAV vehicles are small; the letterbox shrinks UAVDT 1024→640 | HOTA/DetA vs imgsz, FPS cost; conf re-sweep (a detector change invalidates conf) |
| D2 | Sliced inference (SAHI-style tiles) for small objects | standard for aerial small objects | DetA on small boxes; FPS |
| D3 | Bigger/longer: yolo11l, more epochs, more data (MDMT, VisDrone-DET images) | detector capacity was the biggest lever so far | mAP then HOTA; mind 8 GB VRAM (`train_yolo.py` docstring) |
| D4 | Flip test-time augmentation | cheap check of headroom | HOTA vs FPS |

### Tracking branch

| ID | Change | Why | Test |
|---|---|---|---|
| T1 | Faster re-acquisition: revive a recently lost track by IoU after CMC instead of re-confirming over N = τ+1 frames | targets the 4–5-frame gap peak | IDs, FN, AssA |
| T2 | Size-dependent Kalman noise (our weights 1/20, 1/160 are DeepSORT's, untuned) | small UAV boxes move many box-heights | HOTA, IDs |
| T3 | Observation-centric re-update after a gap (OC-SORT's ORU/OCM ○) | Kalman drift during gaps | IDs after gaps |
| T4 | A real re-identification model for long gaps only (10+ frames) | FELNet embeddings do not separate identities | IDs in the 10+ gap mass; FPS |
| T5 | FELNet localisation: GIoU/IoU loss term, larger SSI (deviation, must be measured) | localisation IoU 0.634 | FELNet IoU (`eval_felnet.py`), then HOTA |
| T6 | τ = 2 "accuracy mode" | the paper reports τ = 2 as best MOTA | HOTA vs FPS, in the adaptive-detection framework's τ curve |

Offline-only post-processing (track interpolation, e.g. StrongSORT's GSI ○)
is reported **separately** if at all, since a real-time system cannot use it.

---

## 5. Datasets

| Dataset | What it adds | Access | Conversion work |
|---|---|---|---|
| VisDrone2019-MOT, official splits | like-for-like comparisons | **on disk** | new split files only |
| UAVDT-MOT, official split + toolkit baselines | like-for-like comparisons; ready baseline results | **on disk** | new split files only |
| MDMT (Multi-Drone Multi-Target; IEEE TMM 2023) | **the JMDST paper's own main dataset** (its comparisons and ablations); 88 sequences, 39,678 frames, cars/persons/bicycles, occlusion-annotated | GitHub `VisDrone/Multi-Drone-Multi-Object-Detection-and-Tracking`; MDMT-FULL 25.8 GB on Baidu Netdisk (check other mirrors) | new converter; the paper uses half of the paired sequences, 24/5/13, car only (`PROJECT_CONTEXT.md` A.9) |
| MDMOT (FusionTrack, arXiv 2505.18727, 2025) | vehicle-focused, 5 drones, 1920×1080 | to check | new converter |
| Others to check: VT-MOT (UAV part), SeaDronesSee (maritime MOT) ○ | generalisation beyond road vehicles | to check | — |

**Onboarding a dataset** (the existing path, `ARCHITECTURE.md` data flow):

1. Converter in `jmdst/data/converters/` → unified schema (`schema.py`),
   with boxes clipped and ignore regions kept.
2. `scripts/verify_converted_dataset.py` + `visualize_dataset_samples.py`
   on a few sequences, by eye.
3. Split files (official where they exist), then `export_yolo_dataset.py`.
4. Evaluate with the **current** models first (zero-shot generalisation),
   then retrain.
5. Watch the silent-failure invariants: frame offsets shared between GT and
   predictions (6), object-free sequences (7), root-anchored gitignore (11).

---

## 6. Phases

| Phase | Work | Done when |
|---|---|---|
| 0 | Official splits; score the UAVDT toolkit baselines; TrackEval cross-check | our evaluator reproduces published baseline numbers; split files committed |
| 1 | Retrain detector + FELNet on official train; freeze config on official val | val table; conf re-swept |
| 2 | Official test once → first like-for-like comparison table | table vs §1's published methods |
| 3 | Detection candidates D1–D4, one at a time on val | each: adopt or reject, logged |
| 4 | Tracking candidates T1–T6, one at a time on val | each: adopt or reject, logged |
| 5 | MDMT converter + results (the paper's main dataset) | MDMT table vs the paper's Tables 2–4 |
| 6 | Final official test once | final comparison tables |

**Rules:** tune only on val; the test splits are touched once per frozen
configuration. Every deviation from the paper is logged with its measured
effect. Long training runs are commands for you to run.

### Phase 0 first step (no training)

Score the UAVDT toolkit's SORT/SSD baseline with our evaluator and compare it
with the UAVDT paper's published number for the same tracker and detector. If
they agree, our evaluator is validated on official data before anything else
depends on it.
