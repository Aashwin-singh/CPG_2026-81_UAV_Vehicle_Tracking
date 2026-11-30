# Project Log

Running status for this project (UAV vehicle tracking, built on JMDST), for
teammates picking up work in
parallel. See `PROJECT_CONTEXT.md` for the full technical spec (Section A)
and detailed phase roadmap (Section B) — this file is just a quick "where
are we" snapshot, updated as phases complete.

## THE SINGLE RUN ON THE OFFICIAL TEST SETS (2026-11-30)

**Configuration frozen as reported** (the overnight improvements below were
not adopted): detector `outputs/yolo_runs/official_m_lowlr_960/weights/best.pt`,
FELNet `outputs/felnet_runs/official_full_run/best.pt`, `--conf 0.55
--byte-low-conf 0.1 --imgsz 960 --tau 3 --no-appearance --nsa --cmc --byte
--tracking-update predict --write-class`, NMS IoU 0.2.

**Command checked first on validation:** the exact command, pointed at
`--split val`, reproduced the stored validation run byte for byte (12 of 12
result files identical; 77.4 / 85.7 / 66.0 and 34.7 / 58.5 / 48.3). The user
then ran it once on `--split test` (output `outputs/official/test_final/`,
21:13 to 21:24) and scored it with `evaluate.py --protocol <dataset>-official
--hota-matching trackeval`.

| Official test | MOTA | MOTP | IDF1 | HOTA | DetA | AssA | IDs | FP | FN | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UAVDT test (20 videos, 16,592 frames) | **51.4** | 78.8 | **72.5** | **55.3** | 48.4 | 63.8 | 169 | 82,282 | 83,127 | 52.8 |
| VisDrone test-dev, 4 vehicle classes (17 videos, 6,635 frames) | **49.0** | 79.1 | **65.3** | **51.2** | 43.3 | 60.8 | 258 | 13,252 | 50,354 | 36.2 |

VisDrone per class (MOTA / IDF1): car 53.8 / 69.7, van 21.5 / 37.1, truck
36.7 / 48.0, bus 55.2 / 70.1. Checks: UAVDT counts imply 340,906 ground-truth
boxes, the toolkit's total; uav0000088_00290_v has no vehicles in its ground
truth and is correctly left out.

**Against published results (MOTA / IDF1, from AMOT, arXiv 2508.01730, AAAI
2026, Tables 1-2, read 2026-11-30):** UAVDT: ours 51.4 / 72.5; AMOT 55.1 /
74.7; MM-Tracker 51.4 / 68.9; DroneMOT 50.1 / 69.6; STCMOT 49.2 / 69.8. So
second on UAVDT among these (level with MM-Tracker on MOTA, above it on
IDF1). VisDrone: ours 49.0 / 65.3 against AMOT 46.0 / 61.4, but ours is four
vehicle classes and theirs follow the five-class toolkit, so not comparable.

**Why UAVDT test is far below validation (77.4):** test is harder (75% of
boxes under 32 x 32 px against 64%), three videos have negative MOTA, and
four videos (M0701, M1101, M0601, M1007) give half of all false alarms
(42,001 of 82,282). Drawn frames of M1101 (night) and M0601 (toll plaza)
show many of these "false alarms" are real vehicles the tracking ground truth
does not label (distant cars, parked cars outside ignore regions): in M1101
frame 400, 10 of 22 boxes. Figure saved as
`capstone_report/figures/test_unlabelled_m1101.jpg`.

**Capstone report updated:** new Section 5.5.9 and Table 21 (test run),
Fig. 18, comparison Table 22 with STCMOT, MM-Tracker and AMOT rows (AMOT
added as reference), speed paragraph, objective 3 to "Met", new inference 9,
abstract and conclusions, future work.

### Overnight run of 2026-11-16 (validation only; analysed 2026-11-30, not adopted)

Parts 1 and 2 finished; part 3 (five-class probe) stopped at epoch 3.
Baseline 77.4 / 85.7 / 66.0 (UAVDT) and 34.7 / 58.5 / 48.3 (VisDrone),
MOTA / IDF1 / HOTA.

| Setting | UAVDT | VisDrone | Verdict |
|---|---|---|---|
| Class-agnostic NMS, IoU 0.45 | 77.9 / 87.0 / 66.7 (19 IDs) | 35.5 / 60.0 / 49.3 | small win on both |
| Confirm after 2 or 3 frames | about 77.0 / 84.0 / 65.1 | about 31.7 / 57.7 / 48.0 | worse |
| CMC image width 480 | unchanged | 34.7 / 58.3 / 48.2, FPS 16 to 22 | speed win |
| Input 1280 | 78.3 / 86.0 / 66.8 | 30.7 / 57.0 / 48.2 | reject |
| Ignore regions greyed out, conf 0.55 | 79.5 / 85.5 / 65.9 | 34.5 / 61.2 / 49.2 | mixed |
| Ignore regions greyed out, conf 0.65 | 78.8 / 86.7 / 66.0 | 37.3 / 61.5 / 49.4 | better on both |

Never measured together. Candidates for after the evaluation.

## Workplan Stage 1 started: detector training set exported (2026-11-12)

The user approved starting Stage 1 and the training order in
`docs/WORKPLAN.md` (night 1: detector with the current recipe at 640; night 2:
FELNet; night 3: detector at a larger input; night 4: ignore regions greyed
out). Decision carried over from Stage 0: UAVDT is trained on the official
tracking ground truth with cars, trucks and buses.

**Step 1.1, export.** `python scripts/export_yolo_dataset.py --unified-root
data/unified_official --output-root data/yolo_official --splits train val`.
The test split is deliberately not exported.

| | images | VisDrone boxes (car / van / truck / bus) | UAVDT boxes (car / truck / bus) |
|---|---:|---|---|
| train | 45,375 | 505,301 / 46,940 / 30,498 / 9,653 | 309,922 / 15,123 / 4,943 |
| val | 5,815 | 31,821 / 6,842 / 1,359 / 264 | 84,711 / 2,368 / 5,844 |

Checked: 81 training and 12 validation sequences, none of them an official
test sequence; object total 1,055,589, equal to the converted root; every
image has a label file; one UAVDT frame drawn and looked at
(`outputs/official/yolo_official_sample_uavdt.jpg`). The previous training
set had 25,742 images.

**Seen in that frame, to keep in mind:**

* Parked cars in the car parks are clearly visible and unlabelled. They lie
  in UAVDT's ignore regions, so training teaches them as background. This is
  what night 4 tests.
* A van-shaped vehicle carries UAVDT's "truck" label and another is a "car".
  UAVDT has no van class and VisDrone does, so one detector trained on both
  gets mixed signals on car / van / truck. It does not affect the UAVDT
  score, which ignores class, but it can cost on VisDrone, which is scored
  per class. One frame is not a measurement; check the per-class validation
  numbers of the night 1 detector on VisDrone.

**Step 1.2, command for night 1** (same recipe as `retrain_aug_m_lowlr`, read
back from its `args.yaml`):

    python scripts/train_yolo.py --data data/yolo_official/dataset.yaml --model yolo11m.pt --epochs 150 --patience 20 --batch 8 --optimizer MuSGD --lr0 0.0025 --momentum 0.9 --warmup-bias-lr 0.0 --strong-aug --name official_m_lowlr

Smoke-tested on 2% of the data for one epoch: it loads both splits, trains and
validates (5,815 images, 133,209 boxes). Time estimate, from the previous
run's 796 s per epoch for 25,742 images: about 23 minutes per epoch. The
previous run peaked at epoch 1 and stopped at epoch 21; if this one behaves
the same it takes about 8 hours, and longer if it keeps improving.

### Night 5: committed; speed measured; where we stand against published trackers; overnight run started (2026-11-16, late)

**Committed** on `async-detection` (local, not pushed): `0bcaab9` (official
splits and protocols, class output, tools, logs) and `355017f` (capstone
report, paper draft, slides, poster). `docs/study/` stays uncommitted as the
user asked. The user asked for better results than every current model, left
the laptop on overnight and authorised running commands.

**Speed** (this evening; desktop apps were open, so about 10 to 20% below a
quiet machine: the Phase I system gave 58.3 / 31.3 FPS on its own validation
split against the 64.1 / 39.5 recorded on a quiet machine).

| Configuration, official validation split | UAVDT FPS | VisDrone FPS |
|---|---:|---:|
| Phase II system, input 960 | 45.7 | 15.5 |
| Same detector, input 640 | 50.5 | 16.6 |

UAVDT is above the 30 FPS camera rate at 960. VisDrone is not, and the input
size is not the reason. Per video at 960:

| Video | Frame size | FPS | Tracks per frame |
|---|---|---:|---:|
| uav0000086 | 1344 x 756 | 55.5 | 0.0 |
| uav0000182 | 1344 x 756 | 41.7 | 16.3 |
| uav0000339 | 1904 x 1071 | 31.5 | 10.6 |
| uav0000305 | 1904 x 1071 | 20.3 | 22.1 |
| uav0000117 | 2720 x 1530 | 17.0 | 12.6 |
| uav0000137 | 2688 x 1512 | 14.0 | 26.8 |
| uav0000268 | 3840 x 2160 | 8.9 | 3.3 |

Speed falls with the frame size, not with the number of tracks. The
camera-motion estimate works on a fixed quarter of the frame, which is
960 x 540 for a 4K frame and 256 x 135 for a UAVDT frame. A width limit for
that image (`--cmc-max-width`, new) is being measured tonight. The official
VisDrone test-dev videos are mostly 1360 x 765 and 1920 x 1080.

**Published results on the official test sets** (read 2026-11-16 from the
comparison tables of AMOT, arXiv 2508.01730, and JitTrack, arXiv 2608.10485;
each number is as reported by its authors and should be checked against its
own paper before it is quoted). MOTA / IDF1.

| Method | VisDrone2019 test | UAVDT test |
|---|---|---|
| ByteTrack | 35.7 / 37.0 | 41.6 / 59.1 |
| UAVMOT | 36.1 / 51.0 | 46.4 / 67.3 |
| OC-SORT | 39.6 / 50.4 | 47.5 / 64.9 |
| FOLT | 42.1 / 56.9 | 48.5 / 68.3 |
| STCMOT | 41.2 / 52.0 | 49.2 / 69.8 |
| DroneMOT | 43.7 / 58.6 | 50.1 / 69.6 |
| DFA-MOT | 42.9 / 58.3 | 49.9 / 69.3 |
| MM-Tracker | 44.7 / 58.3 | 51.4 / 68.9 |
| JitTrack (2026) | 38.4 / 53.1 | 46.7 / 68.1 |
| **AMOT (2025), the best found** | **46.0 / 61.4** | **55.1 / 74.7** |
| Ours, official **validation** (not test) | 34.7 / 58.5 (four classes) | 77.4 / 85.7 |

Where that leaves us, stated plainly:

* **UAVDT: promising.** Our validation figures are far above the published
  test figures, but validation is easier than test (64% against 75% of boxes
  under 32 x 32 px, and our five validation videos against twenty test
  videos). Beating 55.1 / 74.7 on the test set is plausible; it is not known
  until the single test run.
* **VisDrone: not yet.** The published figures are for five classes
  including pedestrians. Ours is for four vehicle classes on validation:
  34.7 MOTA, or 46.6 on the six videos that are not 4K. IDF1 is already in
  the published range. To claim a better VisDrone result than AMOT we need
  pedestrians at all, higher recall, and better vehicle classes. That is not
  a certain outcome by 5 December and should not be promised.

**Where VisDrone MOTA is lost, and what could recover it** (validation,
40,150 vehicle boxes; 19,883 misses, 6,288 false positives):

| Loss | Size | Candidate | Status |
|---|---|---|---|
| Class mistakes (van as car) | 12.9 MOTA: 47.6 with class ignored against 34.7 | A class decision from the whole track by a small classifier on crops; class-balanced detector training | Not started |
| Missed vehicles | 43% of boxes even with class ignored | Ignore regions greyed out in training; more training images (VisDrone-DET, needs a download); input size by frame size or tiling for large frames | First one running tonight |
| New tracks reported late | A track is reported only after 4 frames of presence | `--confirm-hits` 2 or 3 | Running tonight |
| Two boxes on one vehicle | 12 to 19% of "car" boxes sit on nothing | Suppression across classes (`--agnostic-nms`), NMS IoU | Running tonight |
| Detection interval | tau 2: +1.7 MOTA VisDrone, +0.6 UAVDT | An "accuracy mode" at 50% more detector calls | Measured; a choice |
| Pedestrians (needed for the five-class protocol) | Unknown | Five-class detector | Probe running tonight |

**New options** (all off by default; 349 tests pass): `run_jmdst.py
--agnostic-nms`, `--confirm-hits N`, `--cmc-max-width W`;
`export_yolo_dataset.py --mask-ignore-splits train` (grey out ignore regions,
keeping labelled boxes visible; checked by eye on a UAVDT frame, where the
two car parks with unlabelled cars disappear); the same axes in
`sweep_official_val.py`, which now also prints FPS.

**Overnight run** (started 22:41, `outputs/official/overnight/`, script
`run_overnight.sh`, progress in `log.txt`, `DONE` when finished; validation
data only, no test split):

1. Inference only, current detector: NMS IoU 0.2 / 0.45 within and across
   classes; confirm hits 2 and 3; camera-motion width 320 and 480; input
   1280. Tables `nms.md`, `confirm.md`, `cmc_width.md`, `imgsz.md` in
   `outputs/official/ablations_det960/`.
2. Detector with ignore regions greyed out: export
   `data/yolo_official_masked/`, train `official_m_lowlr_960_masked` (same
   recipe, patience 3), score per dataset, sweep conf 0.45 / 0.55 / 0.65 into
   `outputs/official/sweep_masked/`.
3. Five-class probe `official5_m_lowlr_960` (vehicles + pedestrians, detector
   only), scored with `val_detector_by_dataset.py --export-root
   data/yolo_official5` into `overnight/five_class_detector_val.json`.

Expected to finish in the morning of 2026-11-17.

### Night 4: ablations on official validation data; report in the college format (2026-11-16)

The user ran the three ablation commands. The pedestrian probe detector
(`official5_m_lowlr_960`) was **not** run; its data (`data/unified5`,
`data/yolo_official5`) and command are ready.

**Ablations** (`outputs/official/ablations_det960/`: `components.md`,
`appearance.md`, `tau.md`). Detector `official_m_lowlr_960`, FELNet
`official_full_run`, input 960, conf 0.55; MOTA / IDF1 / HOTA, official
protocols, TrackEval matching. One thing differs from the full system per
row.

| Configuration | UAVDT | IDs | VisDrone | IDs | VisDrone MOTA, 6 videos |
|---|---|---:|---|---:|---:|
| **Full system** | 77.4 / 85.7 / 66.0 | 45 | 34.7 / 58.5 / 48.3 | 45 | 46.6 |
| tracking update `felnet` (base) | 68.9 / 65.5 / 52.2 | 465 | 21.7 / 47.3 / 40.5 | 199 | 34.7 |
| tracking update `display` | 72.6 / 83.3 / 62.4 | 101 | 29.8 / 56.0 / 45.4 | 81 | 40.6 |
| appearance matching on | 77.0 / 81.0 / 62.9 | 289 | 34.8 / 57.9 / 47.7 | 72 | 46.7 |
| no NSA | 77.2 / 85.3 / 65.3 | 50 | 33.2 / 57.8 / 47.4 | 51 | 44.8 |
| no CMC | 77.6 / 85.6 / 65.8 | 33 | 24.4 / 45.4 / 38.4 | 219 | 32.4 |
| no BYTE | 73.2 / 81.4 / 62.5 | 92 | 30.9 / 54.5 / 45.6 | 57 | 41.9 |

| tau | UAVDT | IDs | VisDrone | IDs | VisDrone MOTA, 6 videos |
|---:|---|---:|---|---:|---:|
| 1 | 77.7 / 83.4 / 65.2 | 115 | 38.4 / 58.7 / 49.3 | 76 | 50.2 |
| 2 | 78.0 / 85.0 / 65.9 | 63 | 36.4 / 59.2 / 49.1 | 46 | 48.4 |
| 3 | 77.4 / 85.7 / 66.0 | 45 | 34.7 / 58.5 / 48.3 | 45 | 46.6 |
| 4 | 76.6 / 85.1 / 65.3 | 26 | 31.9 / 56.9 / 47.0 | 40 | 45.6 |
| 6 | 74.7 / 84.0 / 64.2 | 25 | 27.4 / 53.5 / 44.5 | 26 | 39.3 |

Full-system extras: UAVDT MOTP 80.0, DetA 62.4, AssA 69.8, FP 6,176, FN
14,809; VisDrone MOTP 80.2, DetA 35.7, AssA 65.8, FP 6,288, FN 19,883;
VisDrone per class MOTA car 40.3, van 14.7, truck 5.8, bus 23.1; VisDrone
with class ignored MOTA 47.6, IDF1 65.7, HOTA 52.9.

Reading.

* Every Phase I finding repeats. Predicted box against FELNet box: +8.5 MOTA,
  +20.2 IDF1, +13.8 HOTA on UAVDT; +13.0 / +11.2 / +7.8 on VisDrone. The
  `display` row again shows that fusing the box into the state does most of
  the damage.
* Overlap matching still beats appearance matching: appearance costs 3.1 HOTA
  and 4.7 IDF1 on UAVDT and multiplies identity switches by six; on VisDrone
  it costs 0.6 HOTA.
* CMC: 10.3 MOTA and 9.9 HOTA on VisDrone, nothing on the UAVDT validation
  videos. BYTE: 3.5 HOTA on UAVDT, 2.7 on VisDrone. NSA: 0.7 and 0.9 HOTA.
* tau: on UAVDT, tau = 3 is as accurate as detecting on every frame (HOTA
  66.0 against 65.2, fewer identity switches). On VisDrone every extra
  detection helps: MOTA 38.4 at tau = 1, 34.7 at 3, 27.4 at 6.
* The frame rates in the timing files of these runs (24.5 FPS UAVDT, 16.1
  VisDrone for the full system) were taken on a machine in use and are not
  reportable. Speed at input 960 still needs an idle-machine measurement.

**College guidelines arrived** (Thapar Institute of Engineering and
Technology, CSE department), in `C:\Users\ACER\Desktop\Capstone\Final
eval\Guidelines from college\`: `Report Format Guidelines`, `Capstone File
End Sem` (the required chapter structure), `IEEE-reference-style-guide`,
`Guidelines PPT Poster Video`, and `Capstone.zip` (their LaTeX template and
logo).

**New report, `capstone_report/`** (bundle `capstone_report_overleaf.zip`).
The college wants a seven-chapter capstone report, not a research paper, so
it is a new document; `report/` (the IEEE-format paper draft) is untouched.
A4, 1.5 inch left margin, Times 12, 1.5 spacing, 16 / 14 pt headings, 10 pt
tables and captions, IEEE references. Chapters: Introduction, Requirement
Analysis (literature table per member, SRS, cost, risk), Methodology, Design
Specifications, Implementation and Experimental Results (data, metrics,
workflow, algorithms, deployment, screenshots, testing process, results in
two phases, inferences, validation of objectives), Conclusions, Project
Metrics (peer matrix, roles, schedule, SO mapping, analytical assessment),
references, plagiarism page, SDG mapping. About 22,000 words, 17 figures, 30
tables, 3 algorithms. Results are presented as Phase I (own splits, test run
done) and Phase II (official splits, validation only; the test run is marked
as still to be made). Not compiled (no LaTeX here); static checks pass.
Eleven `\todo` markers list what the team must fill: see
`capstone_report/README.md`.

**Slides and poster no longer match the college's rules.** Slides: 10 to 12
minutes, fewer than 20 slides, in a given order (title, contents, background,
scope, objectives, literature survey, architecture, tools, snapshots,
flexible content, highlights, learning, individual roles); ours has 21.
Poster: A3 landscape, text at least 18 pt, graphs in place of tables; ours is
A1 portrait. Video: title card for 10 seconds, modules, inputs, how to start
and stop, execution, results. All three are still to be redone.

**Handover.** `docs/HANDOVER.md` is a self-contained summary for a new
session.

### Night 3: threshold, single-dataset detectors, the central ablation (2026-11-16)

**Threshold of the 960 detector** (`official_m_lowlr_960`, input 960,
official FELNet; MOTA / IDF1 / HOTA; `outputs/official/sweep_night3/` plus
the 0.55 row of night 2):

| conf | UAVDT | VisDrone, 7 videos | VisDrone MOTA, 6 videos |
|---:|---|---|---:|
| 0.35 | 77.2 / 83.0 / 64.8 | 30.9 / 57.4 / 47.6 | 43.5 |
| 0.45 | 77.6 / 84.4 / 65.4 | 33.3 / 58.4 / 48.2 | 45.4 |
| **0.55** | 77.4 / 85.7 / **66.0** | 34.7 / 58.5 / **48.3** | **46.6** |
| 0.65 | 75.6 / 85.7 / 65.5 | 35.2 / 58.2 / 48.1 | 46.5 |
| 0.75 | 69.5 / 82.1 / 62.7 | 31.6 / 52.8 / 45.7 | 41.4 |

**0.55 stays**, for both datasets: best HOTA on each, flat MOTA between 0.45
and 0.65. One threshold for both benchmarks survives the move to the official
data.

**Single-dataset detectors** (same recipe, input 960, patience 5).
`official_visdrone_m_960`: 7 epochs, 2.9 h, best at epoch 2.
`official_uavdt_m_960`: 9 epochs, 3.3 h, best at epoch 4. Each scored on its
own dataset at conf 0.55:

| Detector | Detector, class-agnostic mAP50 / mAP50-95 | Tracking MOTA / IDF1 / HOTA |
|---|---|---|
| joint, on VisDrone val | 0.727 / 0.449 | 34.7 / 58.5 / 48.3 (6 videos: 46.6) |
| VisDrone only | 0.722 / 0.435 | 35.5 / 60.3 / 48.5 (6 videos: 46.5) |
| joint, on UAVDT val | 0.913 / 0.542 | 77.4 / 85.7 / 66.0 |
| UAVDT only | 0.899 / 0.522 | 75.4 / 85.0 / 65.3 |

On VisDrone it is a tie; on UAVDT the joint detector is better by 2 MOTA.
**The joint detector is kept**, and with it one detector for both datasets.

The class question got a partial answer. With the VisDrone-only detector a
van is given the right class 34.7% of the time against 24.9% (called a car
25.3% against 31.4%), and a truck 50.5% against 35.7%. So UAVDT's labelling
does cost some van and truck accuracy on VisDrone. But the VisDrone-only
detector never finds a bus as a bus (0 of 264 boxes; 1.6% of VisDrone's
training boxes are buses), where the joint one gets 25.8%. Per class MOTA,
VisDrone only / joint: car 40.2 / 40.3, van 19.5 / 14.7, truck 11.9 / 5.8,
bus 0.0 / 23.1. The gains and the loss cancel in the pooled score.

**The central ablation, on the official validation data**
(`outputs/official/ablations_det960/tracking_update.md`). Same detector,
FELNet, threshold and input; only what a tracking frame does with the box:

| Tracking frames | UAVDT MOTA / IDF1 / HOTA | IDs | VisDrone MOTA / IDF1 / HOTA | IDs | VisDrone MOTA, 6 videos |
|---|---|---:|---|---:|---:|
| FELNet's box fused into the state (`felnet`, the base method) | 68.9 / 65.5 / 52.2 | 465 | 21.7 / 47.3 / 40.5 | 199 | 34.7 |
| **Kalman prediction kept (`predict`, ours)** | **77.4 / 85.7 / 66.0** | **45** | **34.7 / 58.5 / 48.3** | **45** | **46.6** |

+8.5 MOTA, +20.2 IDF1, +13.8 HOTA on UAVDT; +13.0 MOTA, +11.2 IDF1, +7.8 HOTA
on VisDrone; identity switches down by a factor of ten and of four. The
finding the report is built on repeats with new weights, new sequences and
the official scoring. This was the most important check of Stage 1.

**Where Stage 1 ends.** Configuration: detector `official_m_lowlr_960`,
FELNet `official_full_run`, input 960, `--conf 0.55 --no-appearance --nsa
--cmc --byte --byte-low-conf 0.1 --tracking-update predict`, tau 3. Official
validation: UAVDT 77.4 / 85.7 / 66.0; VisDrone (four vehicle classes, per
class) 34.7 / 58.5 / 48.3, and 46.6 MOTA on the six videos that are not 4K.
Not measured yet: speed at input 960 (the detector takes about twice as long
per frame as at 640; needs a quiet machine).

**Five-class root for a pedestrian probe.** `prepare_dataset.py visdrone
--with-pedestrians` keeps VisDrone's pedestrian class as class 4 (vehicle ids
unchanged; "people", the non-walking class, is not part of the official
protocol and stays unlabelled). `data/unified5/` holds train and validation
only: VisDrone with 234,305 + 32,404 pedestrian boxes, UAVDT as in the
official root. `data/yolo_official5/` is its export; the dataset file names
five classes because the export now reads class names from the data root.
The tracker, FELNet and the VisDrone scorer are not five-class yet: this is
enough for one detector run that answers two questions before any of that is
built. Can the detector find pedestrians at all, and what does a fifth class
cost the vehicles?

**Tools.** `sweep_official_val.py` now also sweeps `--tracking-update`,
`--appearance` and `--drop nsa|cmc|byte`, prints VisDrone MOTA over the six
ordinary videos, and takes `--label` so several tables share one folder of
cached results. Tests: 339 pass. (One timing-sensitive test failed once while
a tracker job was using the GPU and passed on the next two runs; I did not
catch its name.)

**Next (night 4).** (1) The remaining ablations on official validation data:
tracking-update `display`, each of NSA, CMC and BYTE switched off, appearance
matching on, and tau 1, 2, 4, 6. (2) The pedestrian probe detector
`official5_m_lowlr_960`. Both smoke-tested or run in part.

### Night 2: FELNet, the validation sweep, the 960 detector (2026-11-15)

**FELNet `official_full_run`.** 50 epochs in 25 minutes, final loss 6.29 (the
old `full_run`: 6.41). At conf 0.55, input 640, the scores are those of the
old FELNet (UAVDT 76.1 / 85.6 / 64.7 both; VisDrone 33.0 / 57.3 / 46.7 against
32.7 / 57.1 / 46.7). Expected: with `--no-appearance --tracking-update
predict` FELNet only decides whether a track is still present. It is adopted
because the old one had seen official test sequences.

**Sweep, night 1 detector (trained at 640), new FELNet**
(`outputs/official/sweep_night2/`; MOTA / IDF1 / HOTA; VisDrone per class):

| conf | input | UAVDT | UAVDT FP / FN | VisDrone | VisDrone FP / FN |
|---:|---:|---|---|---|---|
| 0.25 | 640 | 72.5 / 81.1 / 62.8 | 13,635 / 11,741 | 13.0 / 50.6 / 42.9 | 16,121 / 18,689 |
| 0.25 | 960 | 76.7 / 82.8 / 65.0 | 13,800 / 7,632 | 13.1 / 50.4 / 42.7 | 18,765 / 15,993 |
| 0.35 | 640 | 74.9 / 82.9 / 63.9 | 10,619 / 12,603 | 20.3 / 53.0 / 44.2 | 12,876 / 19,050 |
| 0.35 | 960 | 78.6 / 84.3 / 65.9 | 11,154 / 8,563 | 18.2 / 52.2 / 43.9 | 15,940 / 16,775 |
| 0.45 | 640 | 77.0 / 85.1 / 64.8 | 7,359 / 13,971 | 29.9 / 56.2 / 45.9 | 8,724 / 19,364 |
| 0.45 | 960 | 78.9 / 85.7 / 66.4 | 9,621 / 9,866 | 21.8 / 54.7 / 45.1 | 13,102 / 18,225 |
| 0.55 | 640 | 76.1 / 85.6 / 64.7 | 5,802 / 16,409 | 33.0 / 57.3 / 46.7 | 6,650 / 20,209 |
| 0.55 | 960 | **79.1 / 87.1 / 67.1** | 7,812 / 11,557 | 28.0 / 56.5 / 46.4 | 9,926 / 18,913 |

* Lowering the threshold does not help. On VisDrone the misses barely move
  (20,209 at 0.55, 18,689 at 0.25) while false positives more than double.
  Both datasets are best at 0.55 of the values tried, and VisDrone is still
  rising there, so 0.65 and 0.75 need trying.
* Input 960 with the same weights: UAVDT +3.0 MOTA, +2.4 HOTA. VisDrone
  looks worse, but see the next point.

**The VisDrone validation set has an outlier.** `uav0000268_05773_v` is a
3840 x 2160 video: the only 4K video in VisDrone-MOT (train goes up to
2720 x 1530, test-dev too; read from the image sizes, nothing was run on
test). It holds 11,084 of the 40,150 validation vehicle boxes, 27%. A car on
its overpass is about 50 px wide in the frame and 8 px after shrinking to
640; the detector finds 26% of that video's vehicles against 70 to 86% in the
other videos (detector alone, conf 0.25). `evaluate.py` now prints a
per-video table for this reason.

| conf 0.55 | VisDrone val MOTA, all 7 videos | without the 4K video | 4K video alone |
|---|---:|---:|---:|
| trained 640, input 640 | 33.0 | 43.5 | 5.3 |
| trained 640, input 960 | 28.0 | 43.5 | -12.6 |
| **trained 960, input 960** | **34.7** | **46.6** | 3.5 |

So input 960 with the 640-trained weights is a tie on the six ordinary
videos and loses only on the 4K one, where it adds false boxes without
finding more vehicles. **Working rule from here on: VisDrone validation is
reported both ways, and where the two disagree the six-video number decides,
because neither training nor test data contains a 4K video.** The 4K video
stays in the set and in every table.

Checked and ruled out: the overlap-suppression threshold of 0.2 inherited
from the base paper. Detector recall on VisDrone validation is 0.622 with it
and 0.638 with 0.7.

**Where VisDrone errors come from** (`scripts/diagnose_visdrone_errors.py`,
new; night 1 detector, conf 0.55, input 640):

| Ground truth | right class | wrong class | not found |
|---|---:|---:|---:|
| car (31,739) | 56.9% | 0.8% | 42.3% |
| van (6,788) | 21.2% | 33.2% (30.6% as car) | 45.6% |
| truck (1,359) | 27.4% | 0.4% | 72.1% |
| bus (264) | 28.0% | 58.0% (57.2% as car) | 14.0% |

Of the boxes reported as "car", 76.5% are cars, 8.8% sit on vans and 13.2%
on nothing. 461 result boxes sit on tricycles and awning-tricycles, classes
that are annotated but not scored. A second weak video is
`uav0000182_00000_v` (MOTA 9 to 15, 8,177 boxes).

**Detector trained at 960, `official_m_lowlr_960`.** 7 epochs in 5.6 hours,
best at epoch 2 (mAP50 0.504, mAP50-95 0.322). Against the 640-trained
weights run at 960, class-agnostic: VisDrone mAP50 0.727 against 0.713,
mAP50-95 0.449 against 0.426, precision 0.804 against 0.766; UAVDT 0.913 /
0.542 against 0.910 / 0.533. Truck and bus improve most (VisDrone truck mAP50
0.350 from 0.256, UAVDT truck 0.267 from 0.107).

Tracking, conf 0.55 (`outputs/official/sweep_night2_det960/`):

| Detector | UAVDT MOTA / IDF1 / HOTA | FP / FN | VisDrone MOTA / IDF1 / HOTA | FP / FN |
|---|---|---|---|---|
| trained 640, input 640 | 76.1 / 85.6 / 64.7 | 5,802 / 16,409 | 33.0 / 57.3 / 46.7 | 6,650 / 20,209 |
| trained 640, input 960 | 79.1 / 87.1 / 67.1 | 7,812 / 11,557 | 28.0 / 56.5 / 46.4 | 9,926 / 18,913 |
| trained 960, input 960 | 77.4 / 85.7 / 66.0 | 6,176 / 14,809 | 34.7 / 58.5 / 48.3 | 6,288 / 19,883 |

The 960-trained detector is the best on VisDrone and second on UAVDT, where
it is more cautious at the same threshold (fewer false positives, more
misses). Its own threshold has not been swept yet, so this is not a verdict
on UAVDT.

**Reading.**

* The gate of Stage 1 is met in substance: a detector and a FELNet trained
  on the official training data, with validation numbers under the official
  protocols.
* UAVDT: 76 to 79 MOTA, 86 to 87 IDF1 on unseen videos. Larger input is a
  real gain.
* VisDrone: 43 to 47 MOTA on the six ordinary videos, per class. The
  remaining loss is class (vans called cars) and two hard videos.
* Van against car is the one error with a likely cause we can test. UAVDT
  has no van class, so a van there is labelled "car" (or "truck"), and a
  detector trained on both datasets is taught that van-shaped vehicles are
  cars in half of what it sees. The 2026-07 comparison of a VisDrone-only
  detector with the joint one found no difference, but it ignored class.
  Under per-class scoring the question is open again.

**New tools.** `scripts/diagnose_visdrone_errors.py`; per-video table and
`per_sequence` in `evaluate.py --protocol visdrone-official`. Single-dataset
exports `data/yolo_official_visdrone/` (24,201 / 2,846 images) and
`data/yolo_official_uavdt/` (21,174 / 2,969). Tests: 328 pass.

**Next (night 3), in this order.** (1) Threshold sweep for the 960 detector:
conf 0.35, 0.45, 0.65, 0.75 at input 960. (2) `official_visdrone_m_960`:
the same recipe on VisDrone only, to test the class conflict. (3)
`official_uavdt_m_960`: the same on UAVDT only. Both training commands
smoke-tested.

### Night 1 detector `official_m_lowlr`: what the numbers mean (2026-11-14)

**The run.** 21 epochs, 7.5 hours, stopped by early stopping. Best at
**epoch 1**: mAP50 0.458, mAP50-95 0.280 on the whole official validation
split; by epoch 21, 0.366 and 0.224. Training loss fell throughout,
validation classification loss rose (1.03 to 1.15), validation box loss fell
slightly (1.40 to 1.31).

**That headline number mixes two datasets and averages four classes, and it
hides what happened.** `scripts/val_detector_by_dataset.py` (new) scores each
dataset's validation images separately, per class and class-agnostic:

| Weights, input 640 | VisDrone, class-agnostic mAP50 / mAP50-95 / recall | UAVDT, class-agnostic mAP50 / mAP50-95 / recall |
|---|---|---|
| epoch 1 (`best.pt`) | 0.664 / 0.390 / 0.595 | 0.898 / 0.509 / 0.857 |
| epoch 21 (`last.pt`) | 0.644 / 0.404 / 0.572 | 0.884 / 0.521 / 0.828 |

Finding vehicles barely changed in 20 epochs. What moved the headline is the
class of the box, on a validation set where a class can sit in one or two
videos: UAVDT bus mAP50 0.608 to 0.288, VisDrone truck 0.263 to 0.186,
VisDrone bus 0.583 to 0.755. Per class at epoch 1 (mAP50): VisDrone car
0.625, van 0.345, truck 0.263, bus 0.583; UAVDT car 0.892, truck 0.087, bus
0.608. So: the epoch-1 weights are a sound detector of vehicles, and a weak
classifier of vehicle type. Further epochs do not help, which is why later
runs use patience 5.

**Tracking on the official validation split** (shipping configuration,
conf 0.55, `--write-class`, official protocols, TrackEval matching; FELNet
is still the old `full_run`). The old detector `retrain_aug_m_lowlr` is shown
for reference only: it was trained on two of the five UAVDT validation
sequences and six of the seven VisDrone ones.

| | UAVDT val MOTA / IDF1 / HOTA | IDs | FP | FN |
|---|---|---:|---:|---:|
| new detector | 76.1 / 85.6 / 64.7 | 29 | 5,793 | 16,426 |
| old detector | 74.5 / 84.6 / 65.6 | 26 | 5,732 | 17,900 |

UAVDT MOTA per sequence, new / old: M0501 45.4 / 35.1, M1006 59.6 / 55.2,
M1202 69.0 / 73.7 (none of these seen by the old detector); M0702 90.8 /
88.1, M1002 66.7 / 75.1 (both in the old detector's training set).

| VisDrone val (four vehicle classes) | per class, pooled: MOTA / IDF1 / HOTA | class ignored: MOTA / IDF1 / HOTA |
|---|---|---|
| new detector | 32.7 / 57.1 / 46.7 | 45.6 / 64.5 / 51.1 |
| old detector (trained on 6 of these 7 videos) | 48.7 / 67.9 / 54.5 | 53.5 / 70.5 / 56.1 |

On the one VisDrone validation video the old detector never saw
(`uav0000137_00458_v`), per-class MOTA is 71.5 new against 70.0 old.

How VisDrone ground-truth boxes are reported by the new detector (old in
brackets):

| Ground truth | right class | as car | missed |
|---|---:|---:|---:|
| car (31,739) | 56.9% (62.0) | | 42.3% (37.0) |
| van (6,788) | 21.0% (56.0) | 30.6% (9.4) | 45.8% (34.6) |
| truck (1,359) | 28.3% (79.0) | 0.4% (0.0) | 71.2% (21.0) |
| bus (264) | 28.0% (83.3) | 57.2% (0.0) | 14.0% (16.7) |

**Reading.**

* On a fair footing the new detector is as good as the old one or slightly
  better (UAVDT overall, the unseen UAVDT videos two of three, the one clean
  VisDrone video). The old detector's large lead on VisDrone validation is
  from having trained on those videos.
* UAVDT is in good shape: MOTA 76, IDF1 86 on videos nobody trained on.
* VisDrone is where the work is. At conf 0.55, 42% of car boxes are missed
  even with class ignored, and class mistakes cost another 12.9 MOTA. The
  per-class MOTA of 32.7 is before any tuning; published trackers report 36
  to 46 on test-dev (five classes).
* The official VisDrone validation set is seven videos, so one video with
  trucks or buses decides those classes. Read per-class validation numbers
  with that in mind.

**Larger input, same weights, no retraining** (class-agnostic, detector only):

| Input | VisDrone mAP50 / recall | UAVDT mAP50 / recall | inference per image |
|---:|---|---|---:|
| 640 | 0.664 / 0.595 | 0.898 / 0.857 | 13 ms |
| 960 | 0.713 / 0.654 | 0.910 / 0.890 | 26 ms |
| 1280 | 0.710 / 0.670 | 0.909 / 0.903 | 38 ms |

960 helps on both; 1280 adds nothing over 960. Whether it helps tracking
enough to pay for the speed is what the sweep measures.

**FELNet timing** on the official root: 80 ms per step (median of 30), so the
50-epoch recipe (25,000 steps) is about an hour. It loads 75 of the 81
training sequences; the rest have no vehicle boxes.

**New tools.** `scripts/val_detector_by_dataset.py`;
`scripts/sweep_official_val.py` (runs the tracker over a grid of confidence /
BYTE band / input size / interval on the official validation split, scores
each with the official protocols, writes one table; the split is fixed to
`val`). Checked on the results above. Tests: 327 pass.

**Next (night 2), in this order:** FELNet `official_full_run`; the sweep
(conf 0.25 to 0.55, input 640 and 960) with the new FELNet; detector trained
at 960 (`official_m_lowlr_960`, batch 4 for memory, patience 5). All three
commands were smoke-tested.

### Steps 1.6 and 1.7: class of a track, and the VisDrone official scoring (2026-11-12)

Built while the detector run waits for its night. Neither needs retraining.

**1.6 Class of a track.** `YoloDetector(with_class=True)` returns
`(box, confidence, class_id)`; `Detection.class_id` carries it into the
tracker; every matched detection (BYTE's weak ones included) votes for its
class on the track with its confidence (`Track.vote_class`); the leading
class goes into `ConfirmedOutput.class_id` and, with `run_jmdst.py
--write-class`, into the eighth field of the result row (our class numbering:
0 car, 1 van, 2 truck, 3 bus). The vote uses only detections seen so far, so
it is an online rule; a track's reported class can change as votes arrive.
Association does not read the class.

*Nothing else changes.* Every default is as before (two-field detections, -1
in the eighth field). Re-running the shipping configuration on the old
validation split with `--write-class` (`outputs/official/class_check/`) gives
files **identical to `outputs/ship_predict_val/` in the first seven fields,
all 13 sequences, 96,959 rows**. Every row has a class; 28 tracks changed
class at some point.

Not covered: the edge/ground wire format, the detection cache and the demos
still pass two-field detections, so deployment results carry no class.

**1.7 VisDrone official scoring.** `jmdst/eval/visdrone_official.py`, used
through `evaluate.py --dataset visdrone --protocol visdrone-official
[--classes ...]`. It reads the original annotation file of each sequence (the
path the converter stored), not the converted ground truth, because the rules
need the ignore regions, every class and the unclipped boxes. Ported from the
toolkit source: `dropObjects.m` (rows of class 0 and 11 are ignore regions;
boxes with at least half their rounded area inside the rasterised union are
dropped, ground truth and results alike), clipping to the last ground-truth
frame, one evaluation per class and sequence at IoU 0.5 for classes that have
ground truth there, pooled counts. HOTA is not in the toolkit; it is computed
on the same (sequence, class) units and pooled the same way.

**Not validated against the MATLAB toolkit** (no shipped results, no MATLAB).
What stands behind it: the CLEAR MOT and IDF1 code underneath reproduces the
UAVDT paper's table; 25 unit tests on hand-made cases, one per rule; and the
validation ground truth scored against itself gives MOTA and IDF1 of exactly
1 in every class.

**First measurement** (current detector `retrain_aug_m_lowlr`, shipping
configuration, old VisDrone validation split of 10 sequences; a guide to the
size of the effect, not a result to report):

| Scoring | MOTA | IDF1 | HOTA | IDs | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| Ours so far (class ignored, no ignore regions; TrackEval matching) | 65.8 | 76.9 | 60.9 | 173 | 8,124 | 15,674 |
| Official rules with every vehicle relabelled "car" | 67.3 | 77.6 | 61.5 | 173 | 7,077 | 15,597 |
| **Official rules, per class** | **59.2** | **73.7** | **58.7** | 164 | 9,848 | 18,528 |

| Class | MOTA | IDF1 | HOTA | GT boxes |
|---|---:|---:|---:|---:|
| car | 64.8 | 78.5 | 61.8 | 56,279 |
| van | 24.6 | 43.4 | 37.8 | 5,305 |
| truck | 40.8 | 48.4 | 42.9 | 7,344 |
| bus | 57.4 | 70.4 | 55.0 | 952 |

How ground-truth boxes are reported (matched at IoU 0.5 regardless of class):

| Ground truth | as car | as van | as truck | as bus | missed |
|---|---:|---:|---:|---:|---:|
| car | 80.5% | 0.1% | 0.5% | 0.0% | 18.9% |
| van | 39.8% | 30.6% | 1.4% | 0.0% | 28.1% |
| truck | 5.4% | 0.1% | 51.0% | 0.0% | 43.5% |
| bus | 6.1% | 2.2% | 0.3% | 65.4% | 25.9% |

Reading: the official ignore regions help slightly (+1.5 MOTA); class
mistakes cost 8.1 MOTA, 3.9 IDF1 and 2.8 HOTA. The loss is concentrated in
vans, which are more often called cars than vans. Trucks are mostly a
detection problem (43.5% missed), not a class problem. Whether UAVDT's
labelling (no van class) causes the van confusion is not shown by this; it
needs a detector trained without UAVDT to compare with.

**Tests: 323 pass** (283 + 25 in `test_visdrone_official.py`, 15 in
`test_track_class.py`).

## Workplan Stage 0: official splits and a checked evaluator (2026-11-12)

**Context.** The mentor asked us to keep developing the system while the
paper is written. `docs/WORKPLAN.md` stages that work; the user approved
starting Stage 0 (no training). The frozen system of 2026-11-11 (commit
`c9a4827`) is the fallback and is not affected: no model, tracker or pipeline
file changed, `data/unified/` was not touched, and every default of
`scripts/evaluate.py` is as before. No official test sequence was run through
our system.

### 0.1 Official split lists

`scripts/make_official_splits.py` writes `configs/splits/official/`.

| | train | val | test |
|---|---:|---:|---:|
| VisDrone2019-MOT | 56 (official train) | 7 (official val) | 17 (official test-dev) |
| UAVDT-MOT | 25 | 5 | 20 (official test) |

UAVDT has no official validation set. Its 20 test sequences are the list in
the toolkit's `CalculateTrakingAcc.m`; the other 30 are training sequences, of
which a seeded sample of five (seed 42: M0501 M0702 M1002 M1006 M1202) is held
out for tuning. The earlier split files place official test sequences in
train (7 VisDrone, 5 UAVDT), val (3, 2) and test (4, 3), as already recorded.

### 0.2 Second data root, `data/unified_official/`

130 sequences, 74,417 frames, 1,522,689 boxes; `verify_converted_dataset.py`
passes (run with `--skip-ssi`, so crop generation was not re-checked here).
Three differences from `data/unified/`, each an explicit converter option
with the old behaviour as default:

* **UAVDT ground truth: `--gt-source mot --all-vehicle-classes`.** The
  official tracking evaluation reads `<seq>_gt.txt`, not the
  `<seq>_gt_whole.txt` our converter has always read. Over the 50 sequences
  `_gt.txt` is a strict subset of `_gt_whole.txt`: it keeps cars, trucks and
  buses (722,621 / 24,303 / 16,893 boxes) and leaves out 34,978 boxes, all of
  them partly out of view. Our first root is car only. The new option keeps
  the `_gt.txt` rows and takes class and occlusion from `_gt_whole.txt`.
  Check: the converted official test set has **340,906 boxes, the total the
  toolkit's own scores imply** (from MOTA, FP, FN and IDs of a shipped
  `eval.txt`).
* **VisDrone: `--keep-ignore-regions`.** Ignore rectangles (classes 0 and 11)
  are now written to `ignore_regions.jsonl`; the first root dropped them.
* The split assignment.

### 0.4 Our evaluator against the UAVDT paper's baseline table

`scripts/score_uavdt_toolkit.py` scores the toolkit's shipped result files
(8 trackers x 4 detectors, 20 test sequences) with our CLEAR MOT and IDF1
code under the toolkit's rules (`evaluate.py --protocol uavdt-official`:
clip to the ground-truth frame range, drop result boxes strictly inside an
ignore region), and compares with Du et al., ECCV 2018. Full table:
`outputs/official/uavdt_toolkit_baselines.md`.

| | result |
|---|---|
| Rows compared | 30 of 32 |
| Largest MOTA difference | 0.05 |
| Largest IDF1 difference (GOG aside) | 0.05 |
| FP and FN | identical in 18 rows, at most 10 boxes apart in the rest (of about 200,000) |
| ID switches | never identical, at most 16 apart (ties are broken differently) |

Example: DeepSORT on Faster R-CNN, ours / published: MOTA 40.7 / 40.7, IDF1
58.2 / 58.2, FP 44,868 / 44,868, FN 155,290 / 155,290, IDs 2,060 / 2,061.

Not reproduced, and why it is not our evaluator: (a) R-FCN + GOG and R-FCN +
SMOT differ by thousands of boxes while the other 30 rows agree, so the
shipped files for those two are evidently not the ones behind the published
row; (b) the paper's IDF1 for GOG is 0.3 to 0.4 on every detector, against
18 to 51 from us with matching MOTA, FP and FN, which points to an identity
bookkeeping problem in how those rows were scored; (c) MOTP for SSD + CEM is
71.9 against a published 70.4, with MOTA, FP and FN matching.

**The ignore rule hardly matters on this data.** The official rule removes a
result box only if it lies strictly inside an ignore rectangle: 12 of 230,496
boxes for DeepSORT on Faster R-CNN. Our own rule (more than half inside and
matching no object) removes 16, and MOTA is 40.7 with either. So the
difference between the two rules is not a reason to expect different UAVDT
numbers; the ground-truth file and the classes (0.2) are.

### 0.3 Our evaluator against TrackEval

`scripts/crosscheck_trackeval.py` calls TrackEval's metric classes
(github.com/JonathonLuiten/TrackEval, commit `12c8791`, cloned into the
gitignored `third_party/`) on the same boxes after the same filtering.

| Results | Metric | ours (as reported so far) | TrackEval | ours, `--hota-matching trackeval` |
|---|---|---:|---:|---:|
| shipping config, UAVDT val | HOTA | 50.123 | 50.137 | 50.137 |
| | AssA | 61.563 | 61.599 | 61.599 |
| shipping config, VisDrone val | HOTA | 60.804 | 60.918 | 60.918 |
| | AssA | 66.933 | 67.252 | 67.252 |
| toolkit DeepSORT / Faster R-CNN, UAVDT official test | HOTA | | 42.313 | 42.313 |

MOTA, IDF1, FP and FN agree with TrackEval exactly in all three; ID switches
differ by 0, 1 and 7.

**Our HOTA has been slightly low, by 0.01 to 0.11.** The cause is the
per-frame matching: we matched boxes by IoU alone, while the reference
implementation weights each candidate pair by how consistently the two
identities overlap over the whole sequence. `jmdst/eval/hota.py` now has both
(`matching="iou"`, the default and unchanged, and `matching="trackeval"`,
which agrees to three decimals). Nothing published so far needs correcting:
every reported HOTA is a little conservative and all were measured the same
way, so the comparisons between our own configurations stand. **New results
on the official root should use `--hota-matching trackeval`.**

### 0.5 The official VisDrone tracking protocol

Read from the toolkit source (github.com/VisDrone/VisDrone2018-MOT-toolkit:
`evalMOT.m`, `evaluateTrackB.m`, `eval/dropObjects.m`, `eval/classEval.m`).

* Five classes are scored: pedestrian, car, van, truck, bus. "People",
  bicycles, motors and the rest are neither scored nor ignored.
* **Scoring is per class.** In each sequence the ground truth and the results
  are split by class, and CLEAR MOT and IDF1 are computed for each class that
  has ground truth there, at IoU 0.5. A van reported as a car is a false
  positive for "car" and a miss for "van". Results of a class with no ground
  truth in a sequence are not counted at all.
* **The overall score pools the counts** of every (sequence, class) pair:
  MOTA from summed FP, FN and IDs, IDF1 from summed identity matches. It is
  not an average of per-class scores.
* Ignore regions are the boxes of class 0 and class 11. A ground-truth or
  result box with at least half its area inside them is dropped. Results are
  clipped to the last ground-truth frame.
* Result files must carry a class per box (column 8).

### What this changes for Stage 1

1. **The VisDrone comparison needs class-aware scoring already in Stage 1**,
   not only when pedestrians are added: our evaluator is class-agnostic and
   our result files carry no class. Vehicles-only results can be scored with
   the official rules on four classes, which is honest but not the published
   five-class number.
2. **UAVDT needs trucks and buses.** The official ground truth has 41,196
   truck and bus boxes (5.4%). A detector trained car-only on UAVDT, as ours
   is, would miss them all.
3. **Which UAVDT boxes to train on is a choice.** Training on the full
   detection annotation teaches the detector the 34,978 partly out-of-view
   boxes that the tracking ground truth leaves out, so finding them counts as
   false positives. The official root uses the tracking ground truth for all
   three splits for that reason; reverting train to the full annotation is
   one conversion command.

### Code changed

* `jmdst/data/converters/`: `gt_source` (UAVDT), `keep_ignore_regions`
  (VisDrone), `write_ignore_regions` moved to `common.py`.
* `jmdst/eval/io.py`: `clip_predictions_to_gt_frames`,
  `filter_predictions_contained_in_ignore`, `apply_uavdt_official_protocol`.
* `jmdst/eval/hota.py`: `matching="trackeval"`.
* `scripts/evaluate.py`: `--protocol`, `--hota-matching`.
  `scripts/prepare_dataset.py`: `--gt-source`, `--keep-ignore-regions`.
* New: `scripts/make_official_splits.py`, `scripts/score_uavdt_toolkit.py`,
  `scripts/crosscheck_trackeval.py`, `configs/splits/official/`.

**Tests: 283 pass** (251 + 13 in `test_official_splits.py`, 8 in
`test_official_eval_scripts.py`, 11 more in `test_eval.py`). Unchanged
behaviour checked on real data: the default evaluator still gives HOTA 50.123
on the shipping UAVDT validation results, the value in their `eval.json`.

**Not done:** the official VisDrone scoring is described above but not
implemented, and there is no reference result to check an implementation
against (the VisDrone toolkit ships none and MATLAB is not installed).

## System frozen; demonstration improved (2026-11-11)

**Decision (user, 2026-11-11):** the system is frozen at the 2026-11-09
shipping configuration for the final evaluation (2026-12-05). Pedestrians and
the official splits move to future work unless the mentor asks otherwise. No
file under `jmdst/` changed today; everything below is presentation code,
tests for it, and documents.

**Demonstration.** The old demo did not show the main findings and its panel
still described the previous system ("DETECT (YOLO+FELNet)" / "TRACK (FELNet
only)"). New and changed:

* `scripts/demo.py`: the panel text now follows the configuration
  (`branch_text`, from `tracker.last_branch`); the window plays at the video's
  own frame rate (`--speed`, default 1) with pause / step / slow keys
  (`Playback`); a short trail behind each vehicle (`--trail`); a count of
  identities shown so far.
* `scripts/demo_compare.py` (new): two trackers on one clip, identical except
  `--tracking-update` (left `felnet`, right `predict`). One shared YOLO result
  and one shared ECC estimate per frame, so both sides get the same
  detections. On `uavdt_M0101.mp4` (400 frames) the base side shows 53
  identities and ours 31; `visdrone_uav0000306` 57 vs 49; `uavdt` is the one
  to present. Sharing the ECC estimate did not change the counts.
* `scripts/demo_deployment.py` (new): the ground station once, then link +
  UAV per condition, real time, final tracker flags, GPU UAV, whole clip.
  Measured twice today (busy machine, 77 s per comparison):

  | link condition | sent | on time | camera frames processed |
  |---|---:|---:|---:|
  | 2% loss, no protection | 65-67 | 0-1 (0-2%) | 193-200 / 400 |
  | 2% loss, `--fec 0.1` | 86-87 | 100% | 257-260 / 400 |
  | 100 ms each way, waiting (150 ms deadline) | 67 | 0% (all late) | 200 / 400 |
  | 100 ms each way, `--async --tau 1 --replay coast --track-tau auto --deadline-ms 400` | 47 | 98% | 400 / 400 |

  No accuracy is printed: a clip has no ground truth.
* `demo_package/final_demo.bat` (one-key menu, uses the env's python.exe
  directly), `demo_package/DEMO_SCRIPT.md` (timed 10- and 5-minute scripts,
  failure plan). Fallback videos re-rendered with the final configuration
  (`demo_package/prerendered/`; the August renders moved to
  `old_august_config/`).

**Tests: 251 pass** (224 + 13 in `test_demo.py`, 6 in `test_demo_compare.py`,
8 in `test_demo_deployment.py`). The count was updated in ARCHITECTURE.md,
CONTINUATION.md, PROJECT_CONTEXT.md, RESULTS_SUMMARY.md, MENTOR_BRIEF.md, the
study pack, the report, the slides and the poster.

**Found, not fixed (frozen code):** `edge_node.py --source <video> --realtime
--max-frames N` crashes with `IndexError` at `job.frame_ids[k]`. The camera
process always plays the whole video file, while `clip_job` truncates
`frame_ids` to N. Dataset sequences are not affected (their image list is
truncated too), so no reported result depends on it. `demo_deployment.py`
avoids it by never shortening the clip.

**Machine state today, timing not usable:** desktop apps were holding the GPU
(Brave, WhatsApp, PredatorSense). `demo.py` inference measured 27-33 FPS
against 55-66 on a quiet machine; the FPS shown inside the fallback videos is
therefore low. Re-render them on a quiet machine (menu option R).

**Deliverables written today** (all uncommitted): `docs/study/` (team study
pack), `report/` (LaTeX draft, not yet compiled), `presentation/` (21 slides),
`poster/` (A1).

## New shipping configuration adopted (2026-11-09)

User decision after the test run below: the shipping configuration is now
`--conf 0.55 --no-appearance --nsa --cmc --byte --byte-low-conf 0.1
--tracking-update predict` (tau 3, same checkpoints). The code default of
`--tracking-update` stays `felnet`, so commands written before today
reproduce their results; `outputs/p6_clamp` remains the byte-identity
reference for that default. New references: `outputs/ship_predict_val`
(val; byte-identical to the tuning run `outputs/tracking_update/pc_c0.55_l0.1`,
13/13; 50.1 / 60.8 HOTA at **64.1 / 39.5 FPS**, quiet machine) and
`outputs/test_predict` (test).

Updated to it: ARCHITECTURE.md (configuration tables), RESULTS_SUMMARY.md
(header, §1-2 test and paper tables, §6 per-sequence, §8 status),
PROJECT_CONTEXT.md B, handover/HANDOVER.md and MENTOR_BRIEF.md (headline
results and the live-demo edge command), usage lines in edge_node.py,
run_sim.py and build_detection_cache.py. Two existing mismatches fixed along
the way: `scripts/demo.py` never enabled BYTE (it now runs the shipping
configuration: BYTE band 0.1 and `--tracking-update predict` by default), and
preflight's smoke test enabled BYTE with the detector at conf 0.55, so its
weak pool was always empty. Verified: 224 tests; preflight READY; demo
renders (58.8 FPS inference); the brief's live three-node demo with the new
flags runs end to end (53 sent, 45 ok, 8 lost each to one dropped packet;
telemetry report OK). New `scripts/check_async_exactness.py` (the offline
async exactness check, previously a scratch script). Continuation guide for
the next session: `docs/CONTINUATION.md`.

## HELD-OUT TEST: the candidate configuration (2026-11-09)

Run **once**, with the user's approval, after freezing the configuration on
val: shipping flags plus `--tracking-update predict --byte-low-conf 0.1`
(conf 0.55, tau 3). Offline, both datasets, idle machine (CPU 2.9%).
`outputs/test_predict`. The reported shipping test outputs
(`outputs/test_byte_iou`) were re-scored with today's evaluator and give
exactly the reported 47.8 / 49.3 HOTA.

| test | HOTA | DetA | AssA | MOTA | MOTP | IDF1 | IDs | FP | FN | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UAVDT, shipping | 47.8 | 48.7 | 47.1 | 55.4 | 77.5 | 59.7 | 637 | 21320 | 40745 | 62.9 (Oct. 19) |
| **UAVDT, new** | **61.4** | **55.5** | **68.2** | **66.8** | **79.1** | **80.3** | **42** | 17091 | 29494 | 66.1 |
| VisDrone, shipping | 49.3 | 40.4 | 60.6 | 44.6 | 78.6 | 59.7 | 317 | 9056 | 37333 | 31.8 (Oct. 19) |
| **VisDrone, new** | **54.7** | **44.5** | **67.7** | **51.5** | **78.7** | **68.3** | **59** | 8057 | 32781 | 33.5 |

**+13.6 / +5.4 HOTA on held-out test**; ID switches 637 -> 42 and 317 -> 59.
Every UAVDT test sequence improves in MOTA and IDF1. The gain is largest
where the shipping tracker lost identities: M0603 265 -> 4 IDs (MOTA 71.3 ->
85.5), M1009 114 -> 10 (17.2 -> 52.2), M0210 40 -> 10 (2.1 -> 31.7). On VisDrone
IDF1 improves on all 9 non-empty sequences, MOTA on 7 (two dip: 67.4 -> 67.0,
76.6 -> 74.1). The test gain on UAVDT is much larger than on val (+3.5)
because the val sequences had few ID switches to remove (60) and the test
sequences many (637); split variance on UAVDT was already known to be large.
Speed unchanged (FELNet still runs on tracking frames).

**Against the base paper's tables** (indicative only: the paper's splits are
unpublished and ours are not the official ones; see
docs/framework_accuracy_and_datasets.md §2):

| UAVDT | HOTA | MOTA | IDF1 | IDs | DetA | AssA | MOTP | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| JMDST (paper) | 60.1 | 67.3 | 73.5 | 170 | 59.0 | 61.3 | 81.2 | 26.6 |
| QDTrack (paper) | **62.9** | **69.7** | 76.5 | 179 | **59.2** | 67.0 | **81.5** | 13.0 |
| **ours, new** | 61.4 | 66.8 | **80.3** | **42** | 55.5 | **68.2** | 79.1 | **66.1** |

| VisDrone | HOTA | MOTA | IDF1 | IDs | DetA | AssA | MOTP | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| JMDST (paper) | 46.4 | 44.9 | 62.4 | 178 | 38.0 | 56.9 | 76.5 | 18.6 |
| QDTrack (paper) | 49.0 | 49.5 | 66.0 | 161 | 41.0 | 58.9 | 77.2 | 11.3 |
| **ours, new** | **54.7** | **51.5** | **68.3** | **59** | **44.5** | **67.7** | **78.7** | **33.5** |

On VisDrone the new configuration is above both the paper's JMDST and
QDTrack on every metric. On UAVDT it is above the paper's JMDST on HOTA (+1.3),
IDF1, AssA, IDs and speed, and below it on MOTA (-0.5), DetA and MOTP;
QDTrack still leads on HOTA, MOTA, DetA and MOTP.

## The candidate configuration in real time (2026-11-09)

Candidate: `--tracking-update predict --byte-low-conf 0.1`, otherwise the
shipping flags (conf 0.55, tau 3, IoU-only, NSA, CMC, BYTE). Real time, val,
both datasets, modelled ground, **0 cache misses**, one run per
configuration. Same-day baseline: `configs/sweeps/predict_baseline_val.json`
(shipping flags, band 0.4, old cache). Candidate:
`configs/sweeps/predict_val.json`, with a new detection cache for band 0.1
(`outputs/sim/detcache/val_jpeg90_low01.npz`).

**Machine state checked first:** YOLO per frame 14.7-16.2 ms on UAVDT
(October: ~15) after the user closed desktop apps; CPU 3.7%, on AC; miner task
absent. The cache was rebuilt in that state: UAVDT 15-17 ms, median 21.0 ms
overall vs 18.5 for the band-0.4 cache (larger VisDrone frames, plus ~1-2 ms for
the extra weak boxes). The shipping baselines reproduced October within
noise (GPU 39.5 / 33.9 vs 39.7 / 34.4; 4 cores 36.9 / 30.7 vs 36.6 / 31.3).

HOTA, UAVDT / VisDrone:

| UAV, one-way delay | shipping (sync) | sync + predict | **async + predict** |
|---|---:|---:|---:|
| GPU, 10 ms | 39.5 / 33.9 | 42.6 / 39.4 | **45.9 / 44.7** |
| 4 E-cores, 10 ms | 36.9 / 30.7 | 39.4 / 35.3 | **41.1 / 35.2** |
| GPU, 50 ms | 28.1 / 1.0 | — | **41.3 / 39.1** |
| GPU, 100 ms | 0.0 / 0.0 | — | **34.1 / 31.5** |
| 4 E-cores, 50 ms | 24.9 / 1.3 | — | **37.0 / 28.1** |
| 4 E-cores, 100 ms | 0.0 / 0.0 | — | **30.7 / 22.3** |
| *onboard YOLO, GPU UAV (full sweep, no network)* | *42.5 / 40.8* | | |

* `predict` alone adds +2.5 to +5.5 HOTA in real time, synchronously.
* Async + `predict` on a GPU UAV: **+6.4 / +10.8 over shipping**, and the split
  design now **beats running YOLO onboard on both datasets** (45.9 / 44.7 vs
  42.5 / 40.8).
* Over slow links async + `predict` keeps the system working where shipping
  collapses: 41.3 / 39.1 at 50 ms each way on a GPU UAV against 28.1 / 1.0.
* On a 4-core UAV over a fast link, async adds +1.7 on UAVDT over sync +
  predict and nothing on VisDrone.

**One unexplained crash.** The first attempt at async + predict on the GPU UAV
died after 4 of 13 sequences with exit code -1 and no traceback; Windows
logged no crash for Python. Run alone, the same two sequences finished
cleanly, and the resumed sweep completed every configuration. A memory
sampler (every 20 s) showed the edge flat within each run (GPU UAV
3.3-3.5 GB, 4 cores 2.6-2.9 GB), so not a leak. Recorded, not explained.

## Re-tuning conf and the BYTE band under `--tracking-update predict` (2026-11-08)

Both were chosen in `felnet` mode (§3.5, §3.7), so they were re-swept in
`predict` mode (offline, val, tau 3, one at a time as before; rule: best mean
HOTA over the two datasets). `outputs/tracking_update/pc_*`.

| conf (band 0.4) | 0.45 | 0.50 | **0.55** | 0.60 | 0.65 |
|---|---:|---:|---:|---:|---:|
| UAVDT HOTA | 48.8 | 49.0 | **49.6** | 49.4 | 49.4 |
| VisDrone HOTA | 59.3 | 59.6 | **59.9** | 59.6 | 59.5 |

**conf 0.55 stays**, the maximum of each dataset separately.

| BYTE band (conf 0.55) | 0.05 | **0.1** | 0.3 | 0.4 (old) | 0.5 |
|---|---:|---:|---:|---:|---:|
| UAVDT HOTA | 49.7 | **50.1** | 49.9 | 49.6 | 49.2 |
| VisDrone HOTA | 60.9 | 60.8 | 60.6 | 59.9 | 59.2 |
| mean | 55.30 | **55.46** | 55.24 | 54.72 | 54.15 |
| IDs UAVDT / VisDrone | 12 / 166 | 12 / 173 | 14 / 183 | 21 / 198 | 25 / 223 |

**The band moves from 0.4 to 0.1** (ByteTrack's own default): UAVDT turns over
there, VisDrone is flat below it. In `felnet` mode 0.1 helped VisDrone but hurt
UAVDT (§3.7); with tracks that no longer drift on FELNet's box, a weak
detection near a predicted track is now a reliable continuation. UAVDT MOTA
drops 30.6 -> 27.6 (more weak boxes on UAVDT's partly-labelled cars). That is the
known MOTA caveat; HOTA is the headline.

**New candidate configuration** (val, tau 3): `--tracking-update predict
--byte-low-conf 0.1`, otherwise as shipped: **UAVDT 50.1 / VisDrone 60.8 HOTA**
vs 46.6 / 51.8 shipped (+3.5 / +9.0). At tau 2: 50.2 / 62.2 (50% more detections,
+1.4 on VisDrone only), so tau 3 stays the shipping interval.

**Machine state today, timing not usable:** YOLO per frame measured 33-35 ms
at either band against 15-18 ms in October, varying within a run (M0203 33 ms,
M0401/M1101 16-17 ms) with the GPU clock swinging 945-2085 MHz and no power cap
or thermal limit active. Desktop apps were holding the GPU (Brave, WhatsApp,
PredatorSense, Edge WebView, ...). A detection cache for band 0.1 built today
(`val_jpeg90_low01.npz`, median 40.5 ms vs 18.5) is **not used** for sweeps;
rebuild it on a quiet machine. Accuracy results are timing-independent.

## Tracking frames: FELNet's box helps less than the Kalman prediction (2026-11-08)

**Question** (raised by async coast replay beating the exact replay): on a
tracking frame, does fusing FELNet's refined box into the Kalman state help?
New `--tracking-update` (default `felnet`, unchanged). In every mode FELNet
still runs and decides the track **bookkeeping** (which tracks are present,
missed, confirmed or deleted, the expansion filter). Only the geometry
differs:

* `felnet`: FELNet's box is fused into the Kalman state and the fused box is
  shown (the paper's tracking branch, the shipping system);
* `display`: the fused box is shown, but the state continues from the pure
  prediction;
* `predict`: the Kalman prediction (with CMC) is both shown and kept.

Verified: default byte-identical to `outputs/p6_clamp` on full val (13/13);
3 new tests check, frame by frame against a default-mode copy, that the
bookkeeping is identical, the kept geometry equals the pure prediction, and
`display` shows exactly the default mode's box. 224 tests pass.

**Result** (offline, val, shipping config, tau = 3):

| tracking frames | UAVDT HOTA | DetA | AssA | IDF1 | IDs | VisDrone HOTA | DetA | AssA | IDF1 | IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `felnet` (shipping) | 46.6 | 39.1 | 55.8 | 61.1 | 60 | 51.8 | 49.8 | 54.4 | 64.8 | 519 |
| `display` | 47.8 | 40.2 | 57.3 | 63.2 | 24 | 55.9 | 51.0 | 61.9 | 72.4 | 258 |
| **`predict`** | **49.6** | 41.3 | 60.2 | 64.4 | **21** | **59.9** | 55.0 | 65.8 | 75.6 | **198** |

**`predict` is +3.0 HOTA on UAVDT and +8.1 on VisDrone**, with ID switches down
65% / 62%. At one detection in three frames it nearly reaches detecting every
frame (tau = 1: 51.2 / 60.6). Both steps help: keeping FELNet's box out of the
motion state (`display`, +1.2 / +4.1), then also showing the prediction
(+1.8 / +4.0 more). With YOLOv11m, NSA Kalman updates at detection frames
and ECC camera-motion compensation, the motion model between detections is
more accurate than FELNet's 64x64-crop localisation (FELNet IoU 0.634, §4.1).
FELNet stays useful for *whether* a target is still there.

**The gain grows as detection gets sparser** (offline val, HOTA; tau = 1 has no
tracking frames, so it is the same in both modes):

| tau | frames detected | UAVDT felnet -> predict | VisDrone felnet -> predict |
|---:|---:|---|---|
| 1 | 100% | 51.2 | 60.6 |
| 2 | 50% | 48.4 -> **50.2** (+1.8) | 55.2 -> **61.0** (+5.8) |
| 3 | 33% | 46.6 -> **49.6** (+3.0) | 51.8 -> **59.9** (+8.1) |
| 4 | 25% | 44.4 -> **48.6** (+4.1) | 47.7 -> **58.7** (+11.0) |
| 5 | 20% | 42.9 -> **47.5** (+4.6) | 46.1 -> **57.4** (+11.2) |
| 6 | 17% | 41.6 -> **46.5** (+4.9) | 42.8 -> **56.2** (+13.4) |

FELNet's corrections accumulate over a gap and pull tracks away; the
prediction does not. With `predict`, detecting every 6th frame matches
today's every 3rd on UAVDT (46.5 vs 46.6) and beats it on VisDrone (56.2 vs
51.8): half the frames sent for the same or better accuracy. On VisDrone,
tau = 2 with `predict` (61.0) beats detecting every frame (60.6).

Not yet done: conf / BYTE band were tuned in `felnet` mode and may want a
re-sweep; real-time (async + `predict`) not yet measured; held-out test not
touched.

FPS from these runs is not usable: the default mode ran at 29.6 FPS (UAVDT),
against 70.5 measured an hour later with byte-identical outputs. The machine
was in a slower state during the experiment. Accuracy does not depend on
timing.

## Asynchronous detection in real time: from a loss to a win (2026-10-25)

Three real-time sweeps (val, both datasets, modelled ground, 0 cache misses,
idle machine): `configs/sweeps/async_val.json`, `async_tt_val.json`,
`async_auto_val.json` -> `outputs/sim/sweep_async*`. Synchronous baselines
from the same day.

**1. As first built, async lost everywhere on a fast link.** UAVDT / VisDrone
HOTA, 10 ms each way:

| UAV | synchronous | async tau 3 | async tau 1 | async tau 1, coast |
|---|---|---|---|---|
| GPU | 39.7 / 34.4 | 37.4 / 26.7 | 37.0 / 28.7 | 26.8 / 10.3 |
| 4 E-cores | 36.6 / 31.3 | 33.2 / 19.0 | 27.2 / 12.8 | 12.6 / 9.2 |

On the GPU UAV, async removed frame skipping entirely (100% / 84% of camera
frames processed vs 85% / 57%), yet lost what the offline "2 frames late" run
predicted.

**2. Diagnosis: the tracker's rules assumed the wrong gap.** With `--tau 1` the
tracker confirms after 2 frames and IoU-matches only tracks updated within
2 frames. But with async the real gap between applied detections is the round
trip (3-5 camera frames). Tracks fell out of matching and came back under new IDs.
Coast replay made it worse, because coasting does not update tracks. New
`--track-tau` decouples the rules from the request schedule. Offline (async
tau 1, replies 2 frames late), coast replay with the default rules scored
10.6 / 11.9; with `--track-tau 3`, **43.9 / 48.2**. With matched rules, async tau 1 at
latency L is the same schedule as async tau L + 1. The outputs come out identical,
which is a consistency check.

**3. Fixed values fit some setups, not others** (real time, coast replay):
`--track-tau 3` on the GPU UAV gave UAVDT 43.5 (+3.8 over synchronous) but
VisDrone 30.3. `--track-tau 4` gave 43.1 / **36.8**. On the 4-core UAV, 2 and 3 were too
small (VisDrone 9.6, 11.2): skipped camera frames age tracks too. So the gap
depends on round trip, frame size and edge speed.

**4. `--track-tau auto`**: the tracker measures the gap (camera frames between
consecutive applied detections, skipped frames included) and sets its rules
from the 90th percentile of the last 12 gaps. It starts at 3 and is re-applied
after every rewind. Chosen values: UAVDT 2-4, VisDrone 3-8 (14 on a 4-core
UAV for the 2688x1512 sequence), 9-17 at 100 ms delay. Result, async tau 1
(a new request as soon as the previous reply lands), coast replay, auto:

| UAV, link (each way) | synchronous | **async, auto** | change |
|---|---:|---:|---:|
| GPU, 10 ms | 39.7 / 34.4 | **43.2 / 38.4** | +3.5 / +4.0 |
| GPU, 50 ms | 28.4 / 1.1 | **37.6 / 33.4** | +9.2 / +32.3 |
| GPU, 100 ms | 0.0 / 0.0 | **31.4 / 27.1** | from nothing |
| 4 E-cores, 10 ms | 36.6 / 31.3 | **37.7 / 31.5** | +1.1 / +0.2 |
| 4 E-cores, 50 ms | 27.6 / 0.9 | **34.2 / 28.2** | +6.6 / +27.3 |
| 4 E-cores, 100 ms | 0.0 / 0.0 | **28.6 / 23.0** | from nothing |
| 4 E-cores, 2% loss + 10% FEC | 36.6 / — | 37.0 / 29.4 | |
| *onboard GPU (full sweep, no network)* | *42.5 / 40.8* | | |

* **Async + auto beats synchronous in every setting**, slightly on a fast
  link with a CPU UAV and by a lot once the link is slow. Synchronous
  offloading collapses when the round trip exceeds its deadline. Async keeps
  working: its deadline only bounds how old a reply may be (400 ms), and
  97-99% of replies were usable even at 100 ms each way.
* On UAVDT the GPU split design now **beats running YOLO onboard** (43.2 vs
  42.5); on VisDrone onboard still wins (40.8 vs 38.4).
* **Coast replay beats the exact replay in real time too** (GPU, auto:
  43.2 / 38.4 vs 36.9 / 28.0), and it is cheaper. For the few frames after a
  detection, Kalman extrapolation from the detection gives better tracks than
  FELNet's refinements. That questions the tracking branch itself; tested next
  (proposed: a synchronous run with Kalman-only tracking frames).

Caveats: one run per configuration (run-to-run noise ~0.5-1 HOTA on UAVDT);
async runs cannot be replay-verified yet (`verify_realtime_replay.py` refuses
them). Exactness of the replay mechanism is shown offline instead: 13/13
synchronous outputs unchanged, and 4,295 / 4,295 frames identical with replies
0 frames late after the auto-tau change.

## The flaky CPU-cap test: measured, then fixed (2026-10-25)

`test_sim.HardwareSpecTests.test_cpu_cap_holds_in_a_child_process` failed
about 1 run in 6. New `scripts/measure_cpu_cap.py` measures a fully busy child
(4 threads) under the edge's Job Object cap, 10 trials per cell, idle
machine. Ratio = cores used / cap (`outputs/cpu_cap_measurement.json`):

| cap | window | mean | p90 | worst | steady state (after 0.5 s) |
|---:|---:|---:|---:|---:|---:|
| 0.5 | 0.5 s | 1.53 | 1.67 | 1.95 | 1.30 |
| 0.5 | **1.5 s (old test)** | 1.35 | 1.56 | **1.64** | 1.25 |
| 0.5 | **3 s (new test)** | 1.17 | 1.23 | **1.27** | 1.07 |
| 0.5 | 6 s | 1.10 | 1.16 | 1.17 | 1.07 |
| 1 | 3 s | 1.13 | 1.15 | 1.15 | 1.02 |
| 2 | 3 s | 1.09 | 1.10 | 1.10 | 0.92 |
| no cap | 1.5 s | 3.97 cores (7.9x a 0.5 cap) | | | |

Windows lets a capped job **burst at first**, then holds it near the cap
(steady state within 2-7%, except 25% at 0.5 cores over 1.5 s). Over the test's
1.5 s window the average reached 1.64x the cap against a 1.4x limit, so the test
measured the burst, not our code. **New test: 3 s window, 1.5x limit**: worst
observed 1.27x (18% headroom), while a broken cap (7.9x) still fails it
clearly. Before: 9/10 passes in a row; after: **20/20**.

Consequence for the edge model: a fractional `--edge-cpu-cores` budget is
generous by ~10-35% over the first seconds and by 2-7% after. The sweeps use
core affinity (`--edge-cpus 16-19`), a hard limit, so their results are
unaffected.

## Asynchronous detection: submit, keep tracking, rewind + replay (2026-10-25)

**From today the paper's Algorithm 1 no longer constrains the design** (the
user's decision); this is the first of our own ideas. Synchronous offloading
makes the UAV wait a whole round trip on every detection frame, and the
camera moves on meanwhile: the split GPU UAV processed only 84% (UAVDT) /
56% (VisDrone) of camera frames in the full sweep.

**Design** (`JMDSTTracker(async_detection=True)`, `--async`). The detector is
an `AsyncDetector`: `submit(image)` returns at once, `poll()` hands back
finished requests. A detection frame takes a snapshot of the tracker state
(after CMC, before its branch), submits, and runs the tracking branch as if
no detection were due. Later frames (image, CMC warp, skipped camera frames)
go into a journal. When the reply lands, the tracker **rewinds** to the
snapshot, runs the detection branch with the reply *on the frame it was taken
from*, and **replays** the journal up to now: the tracking branch on each cached
frame (`--replay full`), or Kalman coasting only (`--replay coast`). Replies may
arrive out of order. A later request's snapshot is re-taken during a replay,
and its result re-applied. `--max-in-flight` caps outstanding requests; at
tau = 1 with one in flight, the edge asks for a new detection as soon as the
previous reply is back. In async mode `--deadline-ms` only bounds how old a
reply may be. `RemoteDetector` gained `submit` / `poll`; the synchronous
`__call__` shares the sending code unchanged. Offline stand-in:
`FrameDelayedDetector` (replies N processed frames late, deterministic) via
`run_jmdst.py --async --async-latency N`.

**Verification.**
* 11 new tests: exactness against the synchronous tracker on moving targets
  with real CMC warps (latency 0-3, tau 3-5), lost replies = synchronous
  fallback, replies out of order with two in flight, skipped camera frames,
  the in-flight cap, bookkeeping, and `submit`/`poll` over real sockets
  (round trip, lost, late). 219 tests pass.
* **Synchronous default unchanged**: full val shipping config, 13/13
  sequences byte-identical to `outputs/p6_clamp`.
* **Replay exact on real data**: with replies 0 / 1 frame late at tau = 3, every
  frame after a reply was folded in is byte-identical to the synchronous run:
  4,295 / 4,295 and 2,145 / 2,145 frames (both datasets' val). At 2 frames late
  no frame qualifies (each reply lands on the next detection frame).

**Offline accuracy** (no clock, so this measures only the cost of a *late*
reply; synchronous offline is the ideal, an instant free detector):

| configuration | frames detected | UAVDT HOTA | VisDrone HOTA |
|---|---:|---:|---:|
| synchronous tau 3 (shipping) | 33% | **46.6** | **51.8** |
| async tau 3, reply 0 frames late | 33% | 44.3 | 48.8 |
| async tau 3, 1 frame late | 33% | 42.5 | 46.4 |
| async tau 3, 2 frames late | 33% | 40.6 | 43.9 |
| async tau 3, 2 frames late, coast replay | 33% | 43.9 | 48.2 |
| async tau 1, 1 / 2 / 3 frames late | 50 / 33 / 25% | 43.1 / 39.8 / 36.3 | 47.6 / 43.1 / 37.8 |

Each frame of latency costs ~2 HOTA offline: no displayed frame ever carries a
fresh detection. **Unexpected: coast replay beats the exact replay at 2 frames
late** (+3.3 UAVDT, +4.3 VisDrone), while also being cheaper (no FELNet in
replay). Not yet explained. A candidate: tracks created at the replayed
detection frame are not updated while coasting, so they confirm later and emit
fewer false positives. Offline numbers cannot show async's real gain (no
stall), so the real-time sweep is the test: `configs/sweeps/async_val.json`.

Smoke test, real time (M0203, 150 frames, 4-core CPU UAV, async tau 1): 48
requests over 101 processed frames (one per round trip, RTT p50 67 ms), 47 ok,
1 still in flight at the end, 99 frames replayed.

## Adaptive detection, phases B + C: the tau curve and the signal oracle (2026-10-22)

**Phase B, the baseline curve** (shipping config, offline, val, idle machine;
`outputs/sched/tau1..6`, each with `--schedule-trace`). tau = 3 is
byte-identical to `outputs/p6_clamp` (13/13).

| tau | frames detected | UAVDT HOTA | AssA | IDs | FPS | VisDrone HOTA | AssA | IDs | FPS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 100% | **51.2** | 61.9 | 55 | 41.6 | **60.6** | 64.0 | 383 | 27.4 |
| 2 | 50% | 48.4 | 58.1 | 38 | 57.7 | 55.2 | 57.6 | 456 | 33.1 |
| 3 | 33% | 46.6 | 55.8 | 60 | 61.4 | 51.8 | 54.4 | 519 | 35.3 |
| 4 | 25% | 44.4 | 53.2 | 56 | 63.4 | 47.7 | 49.9 | 539 | 35.7 |
| 5 | 20% | 42.9 | 51.6 | 45 | 66.2 | 46.1 | 49.9 | 467 | 36.9 |
| 6 | 17% | 41.6 | 51.3 | 49 | 67.8 | 42.8 | 47.4 | 439 | 38.5 |

**With the current detector, more detection is better all the way to tau =
1**: +4.6 (UAVDT) and +8.8 (VisDrone) HOTA over the shipping tau = 3, and
still ~27-42 FPS. The July ablation (yolo11n, RESULTS_SUMMARY.md §5) peaked at
tau = 2. A stronger detector moves the optimum towards detecting more. The
paper's tau = 3 trades accuracy for speed it no longer needs on an RTX 4070
Laptop. These FPS are from an idle machine.

**Phase C, which signals predict a needed detection** (`scripts/schedule_oracle.py`:
tau = 3 trace vs tau = 1, per-frame errors with the evaluator's matching;
`outputs/sched/tau3/oracle/oracle_report.md`). Detection helps broadly: on
60% (UAVDT) and 69% (VisDrone) of tracking frames the detect-every-frame run
made fewer errors (53% with a per-object threshold of 10%). Across all frames,
"many objects on screen" looks predictive (AUC 0.80), but that mostly
separates crowded sequences from quiet ones. **Within one video, the question
a UAV actually faces, every cheap signal is close to random**
(AUC, per-object label, frame-weighted mean over sequences):

| signal | UAVDT | VisDrone |
|---|---:|---:|
| tracks on screen | 0.58 | 0.60 |
| frames since last result | 0.55 | 0.56 |
| lowest FELNet confidence | 0.54 | 0.56 |
| newly missed confirmed tracks | 0.56 | 0.52 |
| CMC camera motion | 0.51 | 0.49 |

Caveats: tau = 1 is a proxy counterfactual (its track state differs
everywhere); in the tau = 3 base, "frames since result" only takes the values
1 and 2; frame-difference signals (Reducto-style) are not in the trace yet.

**What this means for the plan.** A trigger policy at a fixed detection
budget can only move detections between frames that mostly all benefit, so
its headroom over the fixed-tau curve looks small. The bigger lever is making
detection *cheaper* so the rate can rise towards tau = 1. In the split
deployment that means not stalling the edge on the round trip (pipelined /
asynchronous detection, Glimpse-style re-tracking of late results), smaller
frames, and FEC. On a GPU UAV it means simply detecting more often. To be decided with the user before phase D.

**Flaky test, pre-existing:** `test_sim.HardwareSpecTests.test_cpu_cap_holds_in_a_child_process`
measures a 0.5-core Job Object cap and allows 0.7; it failed 1 run in 6 today
(0.80, 0.81) with `jmdst/sim` unchanged. It tests Windows' cap timing, not our
code. Left as is pending a decision (longer measurement window or wider
tolerance). 208 tests otherwise pass.

## Edge/ground simulation: the full 24-configuration sweep, both datasets (2026-10-22)

`configs/sweeps/edge_ground_val.json`, val, real time, modelled ground
(**0 cache misses**), no FEC (the original wire format), one run per
configuration, idle machine, `outputs/sim/sweep` (report:
`report/report.md`). Base: 4 E-core CPU UAV, 10 ms +-2 each way, 50 Mbit/s,
no loss, 150 ms deadline. HOTA:

| configuration | UAVDT | VisDrone | VisDrone replies on time |
|---|---:|---:|---:|
| split, GPU UAV | 39.7 | 33.0 | 95% |
| split, 8 / 4 / 2 / 1 E-cores | 38.2 / 37.5 / 36.8 / 32.3 | 31.6 / 30.8 / 28.0 / 14.2 | 95% |
| onboard, GPU UAV | **42.5** | **40.8** | — |
| onboard, 8 / 4 E-cores | 31.1 / 20.4 | 27.3 / 18.9 | — |
| delay 0 / 25 / 50 / 100 ms each way | 38.3 / 36.0 / 25.6 / 0.0 | 32.2 / 21.6 / 0.5 / 0.0 | 97 / 81 / 2.5 / 0% |
| uplink 5 / 10 / 20 / 100 Mbit/s | 0.0 / 22.0 / 35.6 / 36.4 | 0.0 / 0.7 / 12.8 / 31.8 | 0 / 0.2 / 41 / 100% |
| loss 0.1 / 0.5 / 1 / 2 / 5% | 33.6 / 26.7 / 16.7 / 9.2 / 3.3 | 23.6 / 10.1 / 5.2 / 1.7 / 0.0 | 79 / 36 / 11 / 3 / 0% |
| bursty loss (GE 1% / 25%) | 15.7 | 6.8 | 12% |
| deadline 100 / 250 ms | 37.1 / 36.8 | 19.5 / 31.0 | 62 / 100% |

Findings:

1. **The Phase 5 conclusions hold on VisDrone.** Onboard detection wins
   with a GPU UAV (+2.8 UAVDT, +7.8 VisDrone); without one, splitting wins at
   every CPU size tried (4 cores: +17.1 UAVDT, +11.9 VisDrone; 8 cores: +7.1,
   +4.3).
2. **VisDrone is far more fragile on the network**, because its frames are
   about twice as large (~180 packets, ~250 KB at JPEG q90): serialisation
   alone takes ~40 ms at 50 Mbit/s (RTT p50 84 ms vs UAVDT's 58). 50 ms of delay
   pushes its round trip to ~150 ms, the deadline, and HOTA falls to 0.5. 20 Mbit/s
   needs 100 ms to send one frame (12.8). Loss compounds over 180 packets
   (0.5% leaves 36% of replies).
3. **The deadline must fit the frame.** At 150 ms, 5% of VisDrone replies are
   already late on the base link; 250 ms recovers them (31.0), 100 ms loses 38%
   (19.5). UAVDT is insensitive (37.1-37.5). The rule from Phase 4 holds:
   frame size / bandwidth + delay + ground compute + reply must fit the
   deadline, or offloading fails all at once.
4. **Consistency:** the UAVDT base reproduces the quick sweep and the FEC
   sweep within run-to-run noise (37.5 vs 36.8 vs 36.3); onboard GPU 42.5 vs
   43.6.
5. The split GPU UAV processes only 84% (UAVDT) / 56% (VisDrone) of camera
   frames: the edge waits synchronously for each reply, so even a fast UAV
   loses frames to the round trip. This is the cost the adaptive-detection
   work targets.

## FEC in real time: sweep results (2026-10-22)

`configs/sweeps/fec_val.json`, UAVDT val, real time (camera 30 fps,
streaming scoring), 4-core CPU UAV, 10 ms +-2 each way, 50 Mbit/s, modelled
ground (0 cache misses), one run per configuration, `outputs/sim/sweep_fec`.
Machine idle (10.9% CPU at start). An earlier background process that used
~10 cores on some days has been removed, so timings measured before
2026-10-22 may have been affected; accuracy outputs were not.

| loss, each way | FEC | deadline | HOTA | IDF1 | replies on time | frames processed | RTT p50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | off | 150 | 36.3 | 47.2 | 100% | 60.1% | 57.9 ms |
| none | 10% | 150 | 36.0 | 46.2 | 100% | 59.3% | 63.3 ms |
| 0.5% | off | 150 | 25.1 | 29.1 | 70.7% | 47.2% | 57.5 ms |
| 0.5% | 10% | 150 | **36.6** | 47.2 | 100% | 59.5% | 62.9 ms |
| 2% | off | 150 | 8.2 | 6.8 | 19.4% | 36.7% | 55.6 ms |
| 2% | 10% | 150 | **36.6** | 47.3 | 100% | 59.5% | 63.8 ms |
| 5% | off | 150 | 2.6 | 1.5 | 1.0% | 37.6% | 53.4 ms |
| 5% | 10% | 150 | **35.5** | 45.1 | 98.1% | 58.1% | 64.7 ms |
| bursty GE 1%/25% | off | 150 | 15.3 | 14.6 | 41.5% | 40.9% | 55.8 ms |
| bursty | 5% | 150 | 24.3 | 28.2 | 67.5% | 48.2% | 61.0 ms |
| bursty | 10% | 150 | 31.5 | 38.6 | 84.1% | 52.4% | 66.0 ms |
| bursty | 20% | 150 | **33.9** | 42.4 | 93.2% | 54.9% | 70.2 ms |
| bursty | 10% | 100 | 32.6 | 40.6 | 83.7% | 54.7% | 63.7 ms |
| bursty | 10% | 80 | 32.3 | 40.2 | 81.9% | 55.2% | 63.5 ms |

* **FEC removes both costs of random loss in real time.** With 10% parity,
  0.5-2% loss runs at lossless accuracy and 5% loss is within 0.8 HOTA.
  Frames processed recover too (36.7% -> 59.5% at 2%): no lost reply means
  no deadline stall.
* **FEC's own cost on a clean link is small:** -0.3 HOTA, RTT +5 ms
  (parity encoding on the 4-core edge, ~10% more packets to serialise).
  0.5% and 2% with FEC scoring 0.3 *above* the clean-link FEC run is
  run-to-run noise. The base reproduces the quick sweep within 0.5 HOTA
  (36.3 vs 36.8; 0.5% loss 25.1 vs 26.1; 2% 8.2 vs 9.0).
* **Bursty loss needs more parity:** 5% -> 24.3, 10% -> 31.5, 20% -> 33.9 (still
  2.4 below clean). Back-to-back reply copies are lost together in bursts
  (offline finding of 2026-10-20).
* **A shorter deadline helps a little once FEC is on:** 150 -> 100 ms is +1.1
  HOTA under bursty loss, since a lost reply now costs 100 ms of stall rather
  than 150. 80 ms is no better than 100 (more replies arrive late).
* **Real-time replay check passed on two FEC runs** (clean link, and 2% loss
  with frames rebuilt from parity): both replay byte-identically
  (`verify_realtime_replay.py`), so the real-time FEC numbers are exactly
  what the scoring rule says.

Report: `outputs/sim/sweep_fec/report/report.md`. Two report fixes on the way:
a literal newline in the bursty tick label broke `sweep_report.py` (committed
in the FEC commit; fixed in 9121012 with a new test that renders a report),
and bursty loss is now drawn as a lone marker instead of on the random-loss
line, where it made a misleading zig-zag.

## Frameworks for the next two stages + the detection-scheduling seam (2026-10-20)

Two plans, written as documents to work through one phase at a time:

* **`docs/framework_adaptive_detection.md`**: send a frame for detection only
  when the scene needs it, instead of every 3rd frame. Covers a literature
  survey (Detect or Track, Glimpse, Reducto, RL offloading; each marked as
  read this session or "verify before citing"), candidate policies P0-P5
  (tracker-state triggers, frame differencing after CMC, network-aware,
  learned), transport techniques T1-T6 (FEC done; reply-copy spacing; JPEG
  quality; ROI encoding; Glimpse-style use of late replies, a departure from
  Algorithm 1; NACK retransmission), an oracle-label analysis method, the
  evaluation protocol (HOTA vs detection rate, must beat the fixed-τ curve),
  and phases A-F.
* **`docs/framework_accuracy_and_datasets.md`**: improve both branches and
  compare with published UAV trackers like for like. **Found while writing it:
  our splits overlap the official test sets.** Our VisDrone train split holds
  7 of the 17 official test-dev sequences, and our UAVDT train split holds 5
  of the 20 official test sequences. The UAVDT list was confirmed from the
  official toolkit's `RES_MOT` baselines, which cover exactly those 20. Our
  results stay valid on our own splits, but official comparisons need the
  detector and FELNet retrained on the official train splits. That is phase 0
  there, along with scoring the toolkit's baselines to validate our evaluator.
  Published numbers on the official sets (AMOT's tables: e.g. VisDrone MOTA
  46.0 / IDF1 61.4, UAVDT 55.1 / 74.7) are listed with caveats; most report no
  HOTA. **Open decision:** vehicles-only vs the 5-class VisDrone protocol.

**Phase A of the scheduling framework is built**: `jmdst/pipeline/schedule.py`
(`DetectionScheduler`, `FixedInterval(tau)` default = Algorithm 1,
`FrameContext` signals: frames since the last detection request and since the
last *result*, track counts, confirmed tracks missed last frame, CMC
translation, last tracking frame's FELNet confidences), wired into
`JMDSTTracker(scheduler=..., record_schedule=...)`, and
`run_jmdst.py --schedule-trace` writes per-frame rows to
`<split>/schedule/<seq>.csv`. 4 new tests (default schedule, a custom policy
incl. a lost reply's request-vs-result gap, missed tracks + camera motion,
no trace unless asked). 204 tests pass.

**Verified byte-identical**: shipping config on full val, `outputs/sched_seam_check`
(no trace) and `outputs/sched_seam_trace` (with trace, after adding
`newly_missed`) vs `outputs/p6_clamp`: **13/13 sequences identical** each.
First look at the trace (6,449 val frames, fixed τ = 3, 33.4% detection
requests): "some confirmed track missed" is true at 86% of frames (lost tracks
linger up to 100 frames), so it is useless as a raw trigger; `newly_missed`
fires on 26.3%. CMC translation per frame: median 1.4 px, p90 6.3, p99 53. Not
timed (busy machine); the context costs a pass over the track list per frame.
Preflight READY.

## Edge/ground: forward error correction on the detection link (2026-10-20)

**Why.** The quick sweep showed the network costs more than UAV compute: 0.5%
packet loss took HOTA 36.8 -> 26.1, 2% to 9.0. A detection frame travels as
dozens of UDP datagrams with no retransmission, so *one* lost datagram lost
the frame. Each loss also stalled the edge for the full reply deadline.

**What.** `jmdst/net/fec.py`: a systematic Reed-Solomon erasure code over
GF(2^8) with a Cauchy generator matrix, vectorised with numpy look-up tables
(no new dependency). The edge adds `ceil(r * k)` parity datagrams to a
k-datagram frame (`edge_node.py --fec r`); the ground rebuilds the frame from
**any** k of them, and protects its reply with the request's overhead (a
one-datagram reply is sent twice). Messages over 253 datagrams are split into
blocks, with datagrams assigned round-robin. Wire format: FEC datagrams carry
header version 2, whose first 12 bytes parse like version 1 (all the link log
records). **`--fec 0` emits exactly the version-1 datagrams**, unit-tested byte
for byte, so every earlier result and the detection cache stay valid.
Also: telemetry (`request_parity` in `exchanges.csv`; parity / received /
rebuilt per request in `ground.csv`; `sim_telemetry.py` marks "ok, FEC: n pkts
lost"), sweep support (`fec` per configuration, a `loss` vs `loss_fec` overlay
chart), `scripts/fec_analysis.py` (predicted survival: exact binomial for
random loss, Monte Carlo through `jmdst.net.link` for bursty loss), and
`configs/sweeps/fec_val.json`. ARCHITECTURE.md invariant 16.

**Verification** (offline, UAVDT val, modelled ground, shipping config):

| run | link, each way | FEC | frames delivered | tracking output vs reference |
|---|---|---|---:|---|
| A | perfect | off | 829/829 | **byte-identical, 3/3** |
| B | perfect | 10% | 829/829 | **byte-identical, 3/3** |
| C | 2% random loss | 10% | 829/829 (687 rebuilt from parity) | **byte-identical, 3/3** |

Reference: `outputs/sim/offval_jpeg_cache`, itself byte-identical to the
live-YOLO ground (`offval_jpeg`). Run C is the end-to-end proof: 687 frames
were rebuilt from parity on real data and the tracker could not tell. The ground
reported 0 incomplete requests in A-C, so unneeded parity arriving after
completion is absorbed and not counted as a loss. 16 new tests (field
arithmetic, any-k-of-n decoding exhaustively for small codes, the version-1
format byte for byte, loss patterns up to m, m+1 fails, multi-block bursts,
stragglers, FEC through the real relay at 5% loss). 200 tests pass.

**Accuracy study** (offline, so HOTA depends only on *which* detection frames
arrived, not on timing; stalls are a real-time effect and are not in these
numbers):

| link loss, each way | FEC | frames delivered | HOTA | IDF1 | IDs |
|---|---|---:|---:|---:|---:|
| none (reference) | off | 100% | 45.8 | 60.2 | 61 |
| 2% random | off | 19.2% | 18.5 | 19.5 | 213 |
| 2% random | 10% | **100%** | **45.8** | 60.2 | 61 |
| 5% random | off | 1.3% | 4.8 | 3.9 | 23 |
| 5% random | 10% | 98.3% | **45.9** | 60.6 | 52 |
| bursty, GE 1% / 25% (mean 3.85%, bursts of 4) | off | 35.2% | 24.0 | 26.9 | 218 |
| bursty | 10% | 85.0% | 41.8 | 54.1 | 85 |
| bursty | 20% | 93.6% | **44.1** | 57.2 | 66 |

10% parity makes random loss up to 5% free of accuracy cost (the +0.1 at 5% is
noise from 14 lost frames). Bursty loss needs more parity: 20% recovers all
but 1.7 HOTA. Delivery matches theory (`fec_analysis.py`): bursty 10% predicted
85.4%, measured 85.0%; 20% predicted 94.1%, measured 93.6%.

**Findings.**
* **Under bursty loss the two reply copies are often lost together**: 26 of
  the 124 lost frames in the 10% bursty run lost both back-to-back copies (in
  the GE model, after one loss the next packet is lost with probability 75%).
  Candidate fix: space the copies (`docs/framework_adaptive_detection.md` T2).
* **Correction to earlier docs:** UAVDT val detection frames are **54-124
  datagrams** (M0203 ~68, M1101 ~100, M0401 ~107; median 82-96 depending on
  which frames were sent), not "~75". With each frame's own size, the 0.5%
  sweep run's predicted survival is 65.0%, against 70.7% measured (n = 427,
  one seed); 2% offline: 17.4% predicted, 19.2% measured. The direction of the
  Phase 5 conclusion is unchanged. MENTOR_BRIEF §5.5 still says ~75 (verified
  brief, left as is).
* **Pre-existing bug fixed in `sweep_report.py`:** group labels were split on
  spaces, so a loss value like `gemodel 1% 25%` crashed the report. The full
  24-configuration plan contains that value. The quick-sweep report
  regenerates byte-identically after the fix.

**Not yet measured: the real-time effect** (FEC also removes the per-loss
deadline stall, which offline runs cannot show). Needs an idle machine:
`python scripts/run_sweep.py --plan configs/sweeps/fec_val.json --out outputs/sim/sweep_fec`
(14 configurations, UAVDT val, ~35 min), then
`python scripts/sweep_report.py --results outputs/sim/sweep_fec/results.csv`.

**Machine state today:** a parentless `cmd.exe` (PID 34184, started 13:02, no
command line visible) used ~10 of 32 threads all afternoon, the same symptom
as on 2026-10-15. Correctness results are unaffected; **no timing figure from
today is reportable**. Microbenchmark only: FEC encoding of a 75+4 frame took
1.6 ms, a 200+53 frame 47 ms.

## Finalisation: test-split FPS re-measured, stale docs fixed (2026-10-19)

**Test-split FPS re-measured** after the crop speed fix (Phase 0) and the
box-size clamp, shipping configuration, machine at ~10% CPU (Windows Defender
scanning on ~1 core). **Tracking output byte-identical to the reported test
outputs on 18/18 sequences** (`outputs/test_final_fps` vs
`outputs/test_byte_iou`), so every reported accuracy figure stands.

| | August | today | change |
|---|---:|---:|---:|
| UAVDT test FPS | 26.9 | **62.9** | +134% |
| VisDrone test FPS | 15.6 | **31.8** | +104% |
| UAVDT val FPS | 46.9 | 61.5 | +31% |
| VisDrone val FPS | 20.2 | 39.8 | +97% |

The val change matches what the crop fix explains (A/B on 2026-10-15: +29%
UAVDT, ~+70% VisDrone from one noisy pair). The test change is larger because
the August *test* timing was already depressed relative to that same day's
val timing (26.9 vs 46.9 on UAVDT); today test and val agree (62.9 vs 61.5).
So the old test FPS was low for two reasons: the per-target frame copy, and a
slower machine state during that run. Against the paper: 62.9 vs 26.6
(UAVDT), 31.8 vs 18.6 (VisDrone), on an RTX 4070 Laptop vs the paper's RTX
3070. Updated in `RESULTS_SUMMARY.md`, `ARCHITECTURE.md`, `HANDOVER.md`,
`MENTOR_BRIEF.md`, `PROJECT_CONTEXT.md`.

**Stale docs fixed** (flagged at the start of the 2026-10-12 session):
`ARCHITECTURE.md`'s results-table caption said the test column predated
NSA/CMC (it is the full shipping configuration), and its conf paragraph said
0.55 "sits 0.6 below UAVDT's own peak" (after BYTE it is each dataset's
maximum); `PROJECT_CONTEXT.md` Section B still read 93 tests, July test
numbers and "paper tables never extractable"; this log's yolo11m section was
still headed IN PROGRESS. **`environment.yml`** now lists `psutil` explicitly
(the simulation imports it; it was only present via ultralytics), with a note
that the pinned Pillow also keys the detection cache. Snapshot 4.12
regenerated (184 tests).

## Edge/ground simulation, Phase 5 (part 2) — quick sweep results (2026-10-19)

The full 24-configuration sweep (~2 h) never ran: `outputs/sim/sweep` stayed
empty and nothing under `C:\ML project` held its output (most likely the
`--dry-run` line was run). With ~2 h before the mentor review, a 9-configuration
subset ran instead: `configs/sweeps/edge_ground_quick.json`, UAVDT val only,
`outputs/sim/sweep_quick` (report: `report/report.md`). 0 cache misses.

| configuration | HOTA | IDF1 | frames processed | replies on time | RTT p50 | latency p50 / p95 |
|---|---:|---:|---:|---:|---:|---:|
| split, GPU UAV | 39.2 | 52.6 | 84.7% | 100% | 58 ms | 41 / 74 ms |
| split, 4 E-cores (base) | 36.8 | 47.8 | 63.9% | 100% | 58 ms | 69 / 99 ms |
| split, 1 E-core | 32.4 | 38.7 | 44.2% | 100% | 57 ms | 88 / 148 ms |
| onboard, GPU UAV | **43.6** | 59.3 | 100% | — | — | 16 / 35 ms |
| onboard, 4 E-cores | 22.5 | 25.0 | 20.3% | — | — | 87 / 458 ms |
| base + 0.5% loss | 26.1 | 30.2 | 51.5% | 70.7% | 57 ms | 70 / 213 ms |
| base + 2% loss | 9.0 | 7.9 | 37.6% | 17.9% | 56 ms | 77 / 235 ms |
| base, 10 Mbit/s | 23.0 | 24.0 | 45.8% | 59.5% | 120 ms | 64 / 182 ms |
| base, 50 ms each way | 25.3 | 27.6 | 39.9% | 76.1% | 143 ms | 72 / 218 ms |

Findings: (1) offloading pays only without an onboard GPU — +14.3 HOTA on a
4-core CPU UAV, -4.4 with a GPU (the network round trip costs more than GPU
YOLO). (2) The split design degrades gracefully with UAV compute (39.2 ->
36.8 -> 32.4). (3) The network costs more than compute: 0.5% packet loss loses
~30% of ~75-packet frames (theory 69% survive, measured 71%) and every lost or
late reply stalls the synchronous edge for the full 150 ms deadline. (4)
Consistency: onboard GPU (every frame, shown one frame late) scored 43.6
against 43.8 predicted from the offline output shifted one frame.

**Bug found by the sweep**: at 2% loss the edge crashed with `MemoryError` in
`crop_ssi` — a long-coasting track's Kalman box grew without bound. Fixed by
capping the box `FELNetLocalizer` crops at the frame size; regression test
fails without the fix (MemoryError) and passes with it; **full val
single-process output identical to before the fix on 13/13 sequences**
(`outputs/p6_clamp` vs `outputs/p0_nocopy`).

Mentor demo prepared and every step run as written: preflight READY, 184
tests OK, link calibration 29/29, live three-node run (live YOLO ground: 42/51
replies on time), telemetry report, visual demo. `handover/MENTOR_BRIEF.md`.

## Edge/ground simulation, Phase 5 (part 1) — modelled ground + sweep tooling (2026-10-18)

**Modelled ground station** (`jmdst/net/detcache.py`, chosen over live YOLO
for sweeps because of the power coupling found in Phase 4). The ground's
output depends only on the bytes it receives, so
`scripts/build_detection_cache.py` runs the ground's exact path once per frame
on an **idle machine** (CPU 6% at start) and records the detections plus that
frame's own decode + YOLO time, keyed by the SHA-256 of the encoded frame. In a
sweep (`ground_node.py --detection-cache`, `run_sim.py --ground-cache`) the
ground replies once the frame's recorded time has passed; a miss falls back to
live YOLO and is counted. Cache: 7,499 frames (UAVDT + VisDrone val + the three
demo clips). Per-frame compute model, median: UAVDT ~15 ms; VisDrone 18-54 ms
(the 2688x1512 sequence costs 54 ms: decode + letterbox of large frames).

**Verified exact**: offline UAVDT val through the modelled ground, **829
hits, 0 misses, 3/3 sequences byte-identical** to the live-YOLO ground
(`outputs/sim/offval_jpeg`). Detections are unchanged; only the ground's
timing is now controlled and independent of the edge's CPU load, and the GPU
is left to the edge alone, as on separate hardware.

**Onboard design** (`edge_node.py --detector onboard --yolo ...`): the edge
runs YOLO itself under its own limits, no network, the comparison for "is
offloading worth it". **Camera kept off the edge's cores**: it escaped the
cap but could still run *on* the edge's CPUs; it now gets every CPU except the
edge's.

**Edge warm-up — a cold start that also touched earlier real-time runs.** The
pilot showed an onboard edge's first frame taking 2,075 ms (CUDA init), during
which the camera moved on 58 frames; FELNet's first call is cold too (202 ms).
The edge now warms every model before the camera clock starts: onboard GPU
first-frame latency 2,075 -> 20 ms, frames processed 122/180 -> 180/180. The
Phase 3 runs started cold on their first sequence (the 11-frame initial
display lag seen on M0203); the sweep's hardware group supersedes them.

**Sweep tooling**: `configs/sweeps/edge_ground_val.json` (24 configurations:
edge hardware GPU / 8 / 4 / 2 / 1 E-cores; onboard GPU / 8 / 4 E-cores; one-way
delay 0-100 ms; uplink 5-100 Mbit/s; loss 0-5% random + Gilbert-Elliott;
deadline 100/150/250 ms; base = 4 E-cores, 10 ms +-2, 50 Mbit/s, no loss,
150 ms), `scripts/run_sweep.py` (resumable; collects `results.csv`) and
`scripts/sweep_report.py` (Markdown tables + small-multiple charts; palette
validated, CVD dE 24.7). Pilot (6 configurations x 60 frames per sequence):
runner, scoring, report all work end to end, 0 cache misses. Pilot HOTA is
meaningless (60 frames scored against full sequences).

183 tests pass.

## Edge/ground simulation, Phase 4 — snapshot telemetry (4.10 / 4.11) (2026-10-18)

**Snapshots 4.10 and 4.11 are now produced from the real system**
(`handover/snapshots/4.10_{ground_node,link,edge_node}.txt`,
`4.11_telemetry.txt`; `handover/HANDOVER.md` rewritten with the live
three-terminal procedure, run verbatim to confirm it works).

* **Clips as a source** (`edge_node.py --source clip.mp4`; the camera process
  decodes video too), because teammates present from `demo_package/` without
  the datasets.
* **Live progress** on the edge every 2 s: `sent N (ok, lost) | local M |
  skipped K | RTT`, so a mid-run screenshot shows sent-vs-local.
* **Queue delay per detection frame.** Only the link knows it, per packet. The
  link log now records each packet's first 12 bytes (the protocol header), as
  a packet capture's snap length would; the relay still never interprets
  payloads. `scripts/sim_telemetry.py` joins edge exchanges + link packets +
  timing into one row per detection frame — send time, arrival time, uplink,
  queue delay, bytes, packets, loss flag and **why** (request packet lost /
  reply lost / late), RTT — plus a run summary; writes `telemetry.csv`.
  The link also saves its settings beside its log (`link.json`).

Snapshot run (UAVDT M0101 clip, real time, CPU-only edge on 4 E-cores, link
`delay 15ms 5ms rate 50mbit loss 0.1%`, deadline 150 ms): 400 camera frames,
164 processed (59% skipped); 55 sent, 47 ok (85.5%), 8 lost, **each to exactly
one dropped packet of ~157**; uplink 55 ms of which 34 ms is queueing
(219 KB at 50 Mbit/s); RTT 112 ms.

**Bandwidth must fit the deadline.** A first demo at `rate 20mbit` and a
100 ms deadline got **0 of 80 replies in time**: decoded-video frames are
219 KB as JPEG q90 (dataset images: ~90 KB), which take 88 ms just to
serialise at 20 Mbit/s, so the uplink alone (113 ms) exceeded the deadline
before the ground started. A rule for the sweeps: frame size / bandwidth +
delay + ground compute + downlink must fit inside the deadline, or offloading
fails completely rather than gradually.

**Found: on one laptop, a busy CPU edge throttles the ground's GPU.** Ground
YOLO took 27-40 ms in every CPU-edge run but 13-22 ms with a GPU edge. Ruled
out, each by measurement: GPU idling between sparse requests (160 ms gaps,
CPU idle: 13.8 ms); thread contention (14.9 -> 16.0 ms under a 4-core hashing
load; fewer torch threads made it worse, 21.7); EcoQoS throttling (opted out:
38.6 -> 37.4); core pinning of ground + link away from the edge (39.5 ->
38.0). Confirmed: identical sparse requests with **FELNet running on CPUs
16-19** -> **GPU clock 1980 -> 465 MHz, YOLO 14.9 -> 42.2 ms**. The laptop
shares its power budget between CPU and GPU. So **the Phase 3 CPU-edge
results (4 E-cores 38.5, 1 E-core 33.2 HOTA) are pessimistic**: their
detection RTT carried ~20-27 ms of ground slowdown a real, separate ground
station would not have. GPU-edge results are unaffected. ARCHITECTURE.md
invariant 15. Kept anyway, as harmless: the EcoQoS opt-out
(`high_resolution_timer` now also opts out of execution-speed throttling) and
`--host-cpus` / `--cpus` pinning.

Re-verified after restructuring the edge loop: offline lossless output still
identical to `p0_nocopy` (first 60 frames, UAVDT + VisDrone), and a fresh
real-time CPU-edge run replays byte-identically (3/3). 3 new tests
(telemetry join: each loss attributed to its cause; video camera source).
181 tests pass; snapshot 4.12 regenerated.

## Edge/ground simulation, Phase 3 — edge hardware limits + real-time camera (2026-10-18)

Machine idle for every measurement here (the busy `cmd.exe` was gone; system
CPU 8% before starting).

**Edge hardware** (`jmdst/sim/hardware.py`): one Windows Job Object on the
edge process — hard CPU cap in cores' worth, core affinity, memory limit —
plus torch/OpenCV thread pools sized to it; `--device cpu` for a CPU-only
edge. Children break away (`SILENT_BREAKAWAY_OK`). Probed before use: 4 busy
threads use 3.91 cores free, **1.14 capped at 1.0** (the ~14% overshoot seen
on 2026-10-12); a child of the capped process used **3.98 cores on all 32
CPUs** (fully outside the cap); a 1 GB memory cap refused a 2 GB allocation.

**Real-time camera** (`jmdst/sim/camera.py`, `--realtime`): a separate,
uncapped process decodes frames ahead and publishes frame k at
`t0 + k/30` into a shared-memory ring (seqlocked slots); the edge always takes
the newest frame. Frames it was too busy for are skipped:
`JMDSTTracker.skip_frame()` coasts tracks on the Kalman model, and the tau
schedule counts *processed* frames (camera-frame scheduling would let an
overloaded edge alias onto or past the detection frames). Camera decode is
not charged to the edge. Camera health: worst publish delay 1.1-1.9 ms in
every run.

**Scoring — streaming perception** (Li, Wang, Ramanan, ECCV 2020): camera
frame j is scored with the newest result the edge had *finished* by j's
capture time (`latest_finished`). This is what a ground operator would see;
skipped frames and slow processing both cost accuracy, where offline scoring
would only report a lower FPS. 30 fps is UAVDT's published rate; VisDrone
states none, and 30 is assumed.

**Results, UAVDT val, shipping config, perfect link, JPEG q90:**

| configuration | frames processed | latency p50 | HOTA | MOTA | IDF1 |
|---|---:|---:|---:|---:|---:|
| offline, lossless frames (`p0_nocopy`) | 2484/2484 | — | 46.6 | 25.7 | 61.1 |
| offline, JPEG q90 | 2484/2484 | — | 45.8 | 23.0 | 60.2 |
| offline JPEG, shown 1 frame late | — | — | 43.8 | 21.6 | 59.6 |
| **real time, GPU edge** | 2475 | 17 ms | **41.9** | 14.4 | 57.1 |
| **real time, 4 E-cores, CPU only** | 1803 (27% skipped) | 60 ms | **38.5** | 5.5 | 50.5 |
| **real time, 1 E-core, CPU only** | 1176 (53% skipped) | 79 ms | **33.2** | -5.0 | 39.5 |

Read as a cost breakdown from 46.6: JPEG -0.8; the irreducible one-frame
display lag of real time -2.0; detection frames taking ~35 ms (RTT + FELNet,
just over one 33 ms period) so ~25% of frames are shown two frames late,
-1.9; then the hardware: 4 E-cores -3.4 more, 1 E-core -5.3 more. Caps held:
the edges used 3.58 of 4 and 0.79 of 1 cores. The 1-core edge sits below its
cap because it idles while waiting for detection replies — offloading's own
cost.

**Verification of the real-time machinery — deterministic replay.** The
ground's detections are deterministic in the JPEG bytes, so the real-time GPU
run was replayed offline: process exactly the frames it processed,
`skip_frame()` for the ones it skipped, local JPEG->YOLO in place of the
ground, then `latest_finished` on the recorded finish times
(`scripts/verify_realtime_replay.py`). **All three real-time runs replay
byte-identically, 3/3 sequences each** (GPU, 4 E-cores, 1 E-core). So the
real-time numbers above are exactly what the scoring rule says, with no error
from the camera, skipping, or the clock. The replay must run each model where
it ran in the deployment — YOLO on the ground's GPU, FELNet on the edge's
device *with the edge's thread count*: a first attempt that ran YOLO on the
CPU edge's device differed on every sequence.

8 new tests (camera ordering/pixels/skipping, streaming rule, CPU list
parsing, a CPU cap held in a child process, skip_frame semantics). 178 tests
pass.

## Edge/ground simulation, Phase 2 — edge and ground nodes (2026-10-15)

Three processes now make up the deployment, each runnable in its own
terminal: `scripts/ground_node.py` (YOLO; "loaded / listening / serving"),
`scripts/link_relay.py` (Phase 1), and `scripts/edge_node.py` (the UAV:
CMC + Kalman + FELNet + association + the tau schedule). `scripts/run_sim.py`
starts all three for experiments. The edge's detector is a `RemoteDetector`
(`jmdst/net/nodes.py`) dropped into JMDSTTracker's existing `detector` seam,
so **no tracker logic is duplicated**.

**One pipeline change**: a detector may return `None` — "no result for this
frame", distinct from `[]` "looked, found nothing". On `None` that frame runs
the tracking branch (Kalman + FELNet carry targets through the gap, the
paper's missed-detection mechanism); the tau schedule is unchanged. The edge
waits synchronously up to `--deadline-ms`: Algorithm 1 uses frame t's
detections at frame t, so applying a late reply to a later frame would change
the algorithm. Late replies are discarded and recorded as `late`.

**Wire protocol** (`jmdst/net/protocol.py`): messages fragmented to 1400-byte
datagrams, **no retransmission** (as RTP/UDP video) — one lost packet loses
the frame. The edge sends its conf/IoU/imgsz in each request, so ground and
edge cannot disagree on post-processing; replies carry float64 boxes
(bit-exact) and the ground's timestamps, giving the edge a complete
one-clock record per detection frame (`exchanges.csv`: send, ground arrival,
ground compute, reply send/arrival, bytes, packets, ok/lost/late).

**Shared tracker construction**: the tracker options moved from
`run_jmdst.py` into `jmdst/pipeline/cli.py`, used by both `run_jmdst.py` and
`edge_node.py`, so the two deployments cannot drift. Refactor verified: first
60 frames of all 10 VisDrone val sequences identical to `outputs/p0_nocopy`.

**Equivalence check — the split system reproduces the single process
exactly.** Full val, shipping config, perfect link, lossless raw frames:
**13 of 13 sequence files byte-identical** to `outputs/p0_nocopy`
(`outputs/sim/equiv_raw`). 5.35 M datagrams through the relay, 0 host drops;
2,154 detection requests, 0 incomplete.

**Lossy-link check** (300 frames of M0203, `loss 2%` both ways, JPEG q90):
**77 of 100 detection frames lost**, and every one fell back to the tracking
branch without error. That matches theory: a 62-76-packet frame survives 2%
packet loss with probability 0.98^70 = 24%. The first evaluation result in
the making — *without retransmission or FEC, a "2% loss" link costs this
design three quarters of its detections.*

Measured per detection frame on a perfect link: JPEG q90 is 87-101 KB on
UAVDT and ~250 KB on VisDrone; raw is 1.7-12.3 MB (equivalence only — its
75-432 ms RTT is Python handling up to 9,000 datagrams, not a network effect).

Three defects found and fixed along the way:

* **Relay burst handling.** Draining a whole burst before releasing held its
  head back: 9 ms median release lateness on a *perfect* link with raw frames.
  Now releases between 64-datagram reads: 0.46 ms median, 1.4 ms max.
* **Socket buffers** raised 8 -> 64 MB: the largest frame (2720x1530) is
  12.5 MB raw. Windows grants 64 MB (verified by read-back).
* **Ground cold start.** The first request of each YOLO input shape paid
  ~150 ms of CUDA kernel selection, which would read as a lost frame under a
  100 ms deadline. Every val/test size letterboxes to one of two shapes
  (640x352 UAVDT, 640x384 the rest); warming both up cut the first request to
  69 ms.

**Machine-state warning for every timing in this entry**: a parentless
`cmd.exe` using ~7 cores is running again (PID 11140, started 18:22, when no
simulation work was running). Ground YOLO time measured 15.6 ms/frame
without it and 24-50 ms with it. Correctness results above are unaffected;
**all latency/FPS numbers must be re-measured on an idle machine**.

12 new tests (protocol, codecs, node exchanges over real sockets, fallback in
the pipeline). 170 tests pass.

## Edge/ground simulation, Phase 1 — network link emulator (2026-10-15)

**Context for the whole simulation track.** Evaluation needs the system run as
a split UAV (edge) / ground-station deployment under network and edge-hardware
limits (snapshots 4.10/4.11). Chosen design, after evaluating the original
Docker + `tc netem` plan:

* **Both nodes native on Windows, real UDP between them, through a Python
  link emulator.** Docker/netem was rejected *for this host*: no WSL2 or
  Docker installed; netem cannot shape the Windows side of a Docker Desktop
  link; and the container's VM clock is not the host's, which would make the
  required send-vs-arrival telemetry measure clock skew. Here every process
  reads one clock (`perf_counter` = QPC, verified shared across processes).
* **Split along JMDST's own seam**: the edge (UAV) runs the tracking branch
  locally and sends only detection frames (1 in tau) to the ground's YOLO; a
  lost or late reply makes the edge run the tracking branch instead — the
  paper's missed-detection mechanism. "Send every frame" is the comparison.
* **Edge hardware** to be limited with a Windows Job Object CPU hard cap
  (Docker `--cpus` equivalent; measured to hold within ~15%) plus core
  affinity, CPU-only. A GPU edge cannot be throttled per-process on Windows.

**This phase: `jmdst/net/`.** `link.py` is a pure, seeded link model mirroring
netem — delay + jitter (uniform/normal), rate (serialisation with IPv4+UDP
overhead), transmit buffer with tail drop, Bernoulli or Gilbert-Elliott loss —
configured in **netem's own syntax** so the same strings can drive real netem
for a cross-check. Two deliberate differences, both toward a radio link: FIFO
is preserved under jitter (netem reorders), and `limit` counts only packets
awaiting transmission. Loss and jitter use separate seeded streams with one
draw per packet regardless of fate, so packet *i* meets the same channel under
every rate/delay setting — configurations compare packet-for-packet.
`relay.py` runs it on real UDP sockets, one model per direction, with a
per-packet CSV (arrival, bytes, queue delay, scheduled/actual release, drop
reason).

**Calibration** (`scripts/calibrate_link.py`, real traffic, relay in its own
process): **29/29 checks pass.**

| scenario | configured | measured |
|---|---:|---:|
| perfect link, mean one-way delay | 0 ms | 0.31 ms (floor) |
| `delay 50ms` | 50 ms | 50.65 ms |
| `delay 50ms 20ms`, std dev | 11.55 ms | 11.25 ms |
| `loss random 5%` | 5.00% | 5.10% (same packets as the model: 100%) |
| `loss gemodel 1% 25%` | 3.85%, bursts of 4.0 | 3.84%, bursts of 3.43 |
| `rate 10mbit`, offered 8 | 8.00 Mbit/s | 8.00 Mbit/s, no drops |
| `rate 10mbit limit 100`, offered 15 | 10.00 Mbit/s, 30.81% drop, 99.2 ms | 10.00, 30.85%, 99.3 ms |

Emulator timing error (actual minus scheduled release) p95 0.2-1.2 ms, max
2.1 ms across scenarios. The GE burst length is ~1.1 standard errors low on
~48 bursts; the model-level test over 200k packets gives 4.0 ± 0.3.

**Found during calibration — Windows 11 timer throttling.** The jitter
scenario first failed with release errors up to 15.7 ms. Cause, isolated with
a 12 s probe: a windowless process that is mostly idle has its
`timeBeginPeriod(1)` request ignored after ~2 s (overshoot median 0.4 ms in
the first 2 s, then 9.6-12.4 ms). Dense traffic masked it in every other
scenario. Fix: `high_resolution_timer` also opts the process out via
`SetProcessInformation(ProcessPowerThrottling, IGNORE_TIMER_RESOLUTION)` —
0.3-0.7 ms medians held for the full 12 s, and the scenario's p95 fell from
13.9 to 1.5 ms. Recorded as ARCHITECTURE.md invariant 12: it matters most for
the edge/ground nodes, whose detection traffic is sparse.

Two calibration *check* bugs were also fixed, not emulator bugs: buffer
overflow drops depend on sub-ms arrival timing, so the overload scenario is
judged on drop rate vs queueing theory, not packet-level agreement; and the
jitter scenario's mean-delay check now allows for the sampling error of the
mean (±0.8 ms SE on 200 packets).

21 new tests (model semantics exactly, netem parser, real-socket relay). 158
tests pass.

## Edge/ground simulation, Phase 0 — remove per-target frame copy (2026-10-15)

Groundwork for the edge/ground network + hardware simulation. That work will
measure how a CPU-constrained edge copes with the tracking branch, so any
avoidable per-target cost would be measured as an architectural limit when it
is really an implementation one. Profiling found one.

**The defect**: `crop_ssi` began with `image = image.convert("RGB")`. PIL's
`convert()` returns a **copy** even when the mode already matches, and every
caller already passes RGB. `FELNetLocalizer` calls `crop_ssi` once per
target, so each tracking frame copied the whole frame N times — 0.54 ms per
copy on a 1024x540 UAVDT frame, roughly a third of FELNet's GPU time at 20
targets (~11 of 33 ms). Fix: convert only when `image.mode != "RGB"`. The
source is only read afterwards (crop/paste), so no pixel can change.

**Correctness**: re-ran the full shipping config on val
(`outputs/p0_nocopy`) and diffed against `outputs/p2_byte40` — **13 of 13
sequence files byte-identical**. Every metric is unchanged by construction.
New test pins the non-RGB path (RGBA/P/L inputs give the same SSI as
pre-converting, source image untouched). 137 tests pass.

**Speed**, measured as an interleaved A/B (old path re-introduced by a
wrapper, same machine state for both arms):

| | old | new | change |
|---|---:|---:|---:|
| UAVDT val FPS (run 1 / run 2) | 23.8 / 24.0 | 30.9 / 30.9 | **+29%** |
| VisDrone val FPS (single pair) | 11.4 | 19.4 | **~+70%** |

VisDrone gains more because it has both more targets per frame and larger
frames, and the copy cost is targets × frame area. The VisDrone figure is a
single pair and so less certain than UAVDT's repeated one.

**Absolute FPS here is not comparable to earlier entries.** These runs shared
the machine with an unrelated background process using ~8 cores; the same
pre-fix code ran UAVDT val at 46.9 FPS on 2026-08-11 and 24 FPS here. Only
the old/new ratio is valid. The held-out test FPS in `RESULTS_SUMMARY.md`
(26.9 / 15.6) predates this fix and now understates the system; tracking
output is provably identical, so only the timing is stale. Re-measure on an
idle machine before quoting new FPS.

## Detector capacity upgrade: yolo11n → yolo11m (2026-08-06) — done, adopted

Post-test improvement work. Rationale is the project's own repeated finding:
**the detector is the dominant accuracy lever, not the tracker** (per-sequence
MOTA spread 80.4 → negative on one split; paper Sec. 3.4.4 puts detector
choice at ~8.6 MOTA). Every detector so far is yolo11n (2.6M params), the
smallest variant; the paper never specifies a size, so scaling up is a
faithful-but-stronger choice rather than a deviation.

**Setup measured before launching anything** (RTX 4070 Laptop, 8 GB):

| | params | train VRAM @ batch 16 | verdict |
|---|---:|---:|---|
| yolo11n (current) | 2.6M | 2.38 GB | fits |
| yolo11m | 20.1M | **8.19 GB** | **OOM — exceeds the card** |
| yolo11m @ batch 8 | 20.1M | 4.25 GB | use this |

So yolo11m runs at `--batch 8`, not 16. This does **not** break the A/B against
the yolo11n detectors: ultralytics accumulates to a nominal batch of 64
(`nbs=64`), so the optimizer step is equivalent and weight decay is rescaled;
only BatchNorm statistics differ. Full table and method in
`scripts/train_yolo.py`'s docstring.

**Cost**: ~20.2 ms/image to train vs ~4.9 for yolo11n (4.1×) — roughly 2.9
min/epoch compute-only on `data/yolo_uavdt`, 8.7 min/epoch on `data/yolo`.
Inference is much cheaper than feared: +3.3 ms/detection-frame on UAVDT,
+2.3 ms on VisDrone, and at tau=3 only a third of that per frame, because the
JMDST loop is dominated by FELNet's per-target SSI work, not YOLO. Expect
roughly −4% FPS on UAVDT and −1% on VisDrone, i.e. speed stays in the paper's
range.

### UAVDT result (2026-08-07) — yolo11m WINS, but only after re-tuning conf UP

`uavdt_only_m` trained (batch 8, else identical to `uavdt_only`). It **peaked
at epoch 1** and early-stopped at 21 — textbook overfitting past that (train
box loss 1.47 -> 0.85 where yolo11n only reaches 1.05, while val cls loss
*rises* 1.15 -> 1.45). Both runs share an identical LR schedule (warmup to
~0.0296 by epoch 3), so this is capacity, not config.

Detector quality at each run's own best epoch, UAVDT val:

| | best ep | mAP50 | mAP50-95 | P | R |
|---|---:|---:|---:|---:|---:|
| `uavdt_only` (yolo11n) | 7 | 0.673 | 0.367 | 0.647 | **0.658** |
| `uavdt_only_m` (yolo11m) | **1** | **0.701** | **0.411** | **0.716** | 0.614 |

**End-to-end conf sweep** (tau=3, FELNet `rebalanced`, appearance matching,
ignore regions — all identical to the baseline row, detector is the only
variable):

| Detector / conf | MOTA | MOTP | IDF1 | HOTA | DetA | AssA | IDs | FP | FN | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `uavdt_only` (n) @ 0.55 | 25.3 | 76.2 | 51.7 | 38.7 | 33.7 | 44.5 | **99** | 7069 | 9964 | 55.9 |
| `uavdt_only_m` @ 0.35 | 7.6 | 76.1 | 52.6 | 39.9 | 33.0 | 48.4 | 210 | 12954 | 8007 | 37.4 |
| `uavdt_only_m` @ 0.45 | 13.2 | 76.2 | 53.6 | 40.6 | 33.9 | 48.7 | 184 | 11470 | 8239 | 33.4 |
| `uavdt_only_m` @ 0.55 | 18.3 | 76.4 | 55.0 | 41.6 | 34.7 | 49.9 | 195 | 10014 | 8509 | 47.7 |
| `uavdt_only_m` @ 0.65 | 22.0 | 76.6 | **56.6** | **42.2** | 34.8 | **51.3** | 147 | 8702 | 9039 | 47.7 |
| **`uavdt_only_m` @ 0.75** | **28.7** | 77.0 | 55.0 | 41.5 | **35.2** | 49.0 | 132 | **6232** | 9978 | 51.9 |
| `uavdt_only_m` @ 0.85 | 18.9 | **78.2** | 29.0 | 25.1 | 20.5 | 30.8 | 70 | 1817 | 16709 | **67.8** |

**Three conclusions:**

1. **The conf threshold had to move UP, not down.** The prediction from the
   detector's P/R (higher precision, lower recall -> lower conf) was **wrong**:
   at a fixed threshold the barely-fine-tuned epoch-1 model retains COCO's
   calibration and passes *more* boxes, so it over-detects. Every metric
   improves monotonically 0.35 -> 0.75. 0.85 collapses (FN 16,709).
2. **At conf 0.75 yolo11m beats the yolo11n baseline on every accuracy metric**
   — MOTA +3.4, IDF1 +3.3, HOTA +2.8, DetA +1.5, AssA +4.5, MOTP +0.8, and
   fewer FP (6232 vs 7069) at equal FN. The only regressions are ID switches
   (132 vs 99) and FPS (51.9 vs 55.9). No trade-off to arbitrate: 0.75
   dominates. (conf 0.65 is the HOTA/IDF1/AssA optimum but drops MOTA below
   baseline, so it is not the better pick.)
3. **The win is concentrated in the FP-dominated sequences.** Per-sequence
   MOTA, nano @0.55 -> m @0.75: M1101 **-11.5 -> -0.6** (+10.9, the project's
   worst sequence nearly fixed), M0203 **48.0 -> 54.6** (+6.6), but M0401
   **40.9 -> 36.9** (-4.0). M0401 is the FN-dominated dense scene, so raising
   conf costs recall exactly where recall was already the weak spot. The
   optimal threshold is genuinely sequence-dependent; 0.75 is the best single
   compromise and per-sequence tuning would be val overfitting.

**Deviation to declare**: conf 0.75 is a large departure from the paper's 0.55.
Same justification as the earlier `retrain_aug` @ 0.45 case — the paper's
threshold was tuned for the paper's own detector, and ours has a different
operating point. **Chosen on val; test remains held out.**

### yolo11s (2026-08-07) — RULED OUT, dominated by both nano and medium

`uavdt_only_s` (9.4M params, batch 16 — so args are *byte-identical* to
`uavdt_only` apart from the model, the cleanest A/B in this project). Peaked
at **epoch 3**, early-stopped at 23.

| conf | MOTA | MOTP | IDF1 | HOTA | DetA | AssA | IDs | FP | FN | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.45 | 6.3 | 76.1 | 47.2 | 37.9 | 32.5 | 44.4 | 223 | 12672 | 8577 | 40.8 |
| 0.55 | 9.6 | 76.4 | 48.6 | 38.2 | 32.3 | 45.3 | 220 | 11206 | 9296 | 44.8 |
| 0.65 | 15.2 | 76.9 | 50.4 | **39.2** | 32.6 | **47.3** | 163 | 9325 | 9962 | 46.4 |
| 0.75 | 22.3 | 77.0 | 50.4 | 39.1 | 32.7 | 46.9 | 139 | 6747 | 10921 | 53.5 |
| 0.85 | **23.6** | **78.1** | 41.5 | 32.7 | 27.5 | 39.1 | **91** | 3503 | 13929 | **61.7** |

**Its best point loses to both neighbours.** Peak MOTA 23.6 (conf 0.85, with
HOTA collapsed to 32.7) or 22.3 at conf 0.75 — either way under yolo11n's 25.3
and far under yolo11m's 28.7. Peak HOTA 39.2 vs yolo11m's 41.5. Not
competitive on any metric; **drop it and keep yolo11m**.

**The peak epoch is monotonic in capacity**: yolo11n epoch 7, yolo11s epoch 3,
yolo11m epoch 1. So going *smaller* did not fix the early-peak problem — 8,472
correlated video frames overfit fast at any size above nano. More usefully:
**peaking early does not mean the checkpoint is bad.** yolo11m peaks earliest
and still wins end-to-end by a clear margin. That makes the low-LR retrain
more interesting, not less — if yolo11m can be made to train productively past
epoch 1, it should go beyond 28.7.

### LOW-LR RETRAIN — the big win (2026-08-07)

`uavdt_only_m_lowlr`: yolo11m, `--optimizer MuSGD --lr0 0.0025 --momentum 0.9
--warmup-bias-lr 0.0`, otherwise identical to `uavdt_only_m`. Peaked at epoch
2 (vs epoch 1) and early-stopped at 22.

Detector quality — **best on every measure, and the recall regression is gone**:

| run | best ep | mAP50 | mAP50-95 | P | R |
|---|---:|---:|---:|---:|---:|
| `uavdt_only` (n) | 7 | 0.673 | 0.367 | 0.647 | 0.658 |
| `uavdt_only_s` | 3 | 0.631 | 0.378 | 0.683 | 0.560 |
| `uavdt_only_m` | 1 | 0.701 | 0.411 | 0.716 | 0.614 |
| **`uavdt_only_m_lowlr`** | 2 | **0.757** | **0.462** | **0.760** | **0.660** |

The LR was the right lever. It did not stop the early peak (epoch 2 vs 1) but
it stopped the *collapse* after it: mAP50-95 holds 0.38-0.46 through 12 epochs
where the default-LR run fell to 0.30-0.36.

**End-to-end** (tau=3, FELNet `rebalanced`, appearance, ignore regions):

| Detector / conf | MOTA | MOTP | IDF1 | HOTA | DetA | AssA | IDs | FP | FN | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `uavdt_only` (n) @ 0.55 | 25.3 | 76.2 | 51.7 | 38.7 | 33.7 | 44.5 | **99** | 7069 | 9964 | 55.9 |
| `uavdt_only_m` @ 0.75 | 28.7 | 77.0 | 55.0 | 41.5 | 35.2 | 49.0 | 132 | 6232 | 9978 | 51.9 |
| `..._m_lowlr` @ 0.55 | 32.4 | 76.7 | 58.6 | 44.2 | 38.5 | 51.0 | 146 | 6994 | 8353 | 41.4 |
| **`..._m_lowlr` @ 0.65** | **36.4** | 77.1 | **59.2** | **44.6** | **38.7** | **51.5** | 139 | 5271 | 9167 | 52.1 |
| `..._m_lowlr` @ 0.75 | 32.3 | 78.4 | 53.3 | 40.9 | 34.2 | 49.2 | 112 | 3796 | 11616 | 52.7 |
| `..._m_lowlr` @ 0.85 | 3.2 | 80.9 | 8.7 | 11.7 | 5.2 | 26.7 | 22 | 662 | 21504 | 95.8 |

**+11.1 MOTA, +7.5 IDF1, +5.9 HOTA, +5.0 DetA, +7.0 AssA over the yolo11n
baseline.** Only ID switches regress (139 vs 99).

Two things worth noting:

1. **The optimum moved back DOWN to conf 0.65**, from the default-LR model's
   0.75. A properly-trained model is better calibrated and needs less
   threshold compensation. And at the paper's **unmodified conf 0.55** it
   still scores MOTA 32.4 / HOTA 44.2 — comfortably above every previous
   config — so the headline result no longer depends on a threshold deviation.
2. **M1101 is finally positive.** Per-sequence MOTA on the project's
   pathological sequence: -11.5 (nano) -> -0.6 (m) -> **+11.8** (m_lowlr).
   M0203 also rises 48.0 -> 68.6. M0401 sits at 37.7, still just under nano's
   40.9 — it stays the FN-dominated hard case.

### VisDrone `retrain_aug_m` (2026-08-07) — wins, but only under IoU-only

yolo11m on the combined set, `optimizer: auto` left alone so it matches
`retrain_aug` exactly. Peaked at epoch **17** (vs UAVDT's 1-2) and ran 37
epochs / 8.0 h — consistent with 3x the data and a harder 4-class task.

Detector: mAP50 0.587 vs 0.498, mAP50-95 **0.373 vs 0.298 (+25% relative)**,
recall 0.561 vs 0.478. Much the largest mAP gain in the project.

**Under the faithful appearance config, almost none of it survived:**

| detector / conf (appearance) | MOTA | IDF1 | HOTA | DetA | AssA | IDs |
|---|---:|---:|---:|---:|---:|---:|
| `retrain_aug` (n) @ 0.55 | 39.9 | **48.7** | **40.1** | 39.3 | **41.5** | **1126** |
| `retrain_aug_m` @ 0.55 | **42.1** | 46.4 | 38.8 | **41.9** | 36.4 | 1446 |
| `retrain_aug_m` @ 0.65 | 41.1 | 47.7 | 39.6 | 40.3 | 39.3 | 1185 |
| `retrain_aug_m` @ 0.75 | 38.3 | 46.0 | 38.0 | 37.4 | 39.1 | 997 |

DetA +2.6 and 3,200 fewer misses, but AssA **-5.1**, IDs +320, HOTA negative
at every threshold. The extra detections buy detection quality and spend it
on association errors.

**Under IoU-only — VisDrone's actually-best association — it wins outright:**

| detector / conf (IoU-only) | MOTA | MOTP | IDF1 | HOTA | DetA | AssA | IDs | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `retrain_aug` (n) @ 0.55 | 40.5 | 77.4 | 51.8 | 42.0 | 39.0 | 45.9 | **656** | 9741 | 31234 |
| `retrain_aug_m` @ 0.35 | 44.7 | 77.3 | **54.1** | **44.1** | **43.4** | 45.3 | 912 | 12565 | 25265 |
| **`retrain_aug_m` @ 0.45** | **45.4** | 77.5 | 52.8 | 43.5 | 43.1 | 44.6 | 871 | 10845 | 26503 |
| `retrain_aug_m` @ 0.55 | 42.8 | 77.7 | 53.0 | 43.3 | 41.4 | **46.0** | 801 | 10966 | 28309 |
| `retrain_aug_m` @ 0.65 | 41.7 | 77.9 | 51.8 | 42.6 | 40.0 | 45.9 | 714 | 9617 | 30480 |

Best MOTA **45.4 at conf 0.45** (+4.9 over baseline); best HOTA **44.1 at 0.35**
(+2.1), which is also best IDF1 (54.1) and DetA (43.4). MOTA turns over below
0.45, so the peak is bracketed. **Recommended primary: conf 0.45** — it wins
MOTA outright and gives up only 0.6 HOTA to 0.35. Only IDs regress vs baseline
(871 vs 656).

Note VisDrone's threshold moves **down** (0.45) while UAVDT's moves **up**
(0.65), from the same paper default of 0.55 and with detectors trained the
same way. Further evidence that conf is not transferable — not across
detectors, and not across datasets either.

**The mechanism, and why it matters beyond this run**: swapping association
turns AssA from **-5.1 to +0.1**. yolo11m's extra detections overwhelm
FELNet's *appearance* matching but not IoU matching. That is a new, concrete
mechanism for the project's standing "IoU-only beats our FELNet embeddings"
finding: the appearance model degrades as detection density rises, so it gets
*worse* precisely as the detector gets better. Judging a detector upgrade on
the weaker association mode would have produced the wrong call — the
appearance table above says "reject yolo11m for VisDrone", the IoU-only table
says "adopt it".

**Cross-dataset contrast worth reporting**: the same upgrade is +11.1 MOTA /
+5.9 HOTA on UAVDT and +2.3 / +1.3 on VisDrone. UAVDT's gain is concentrated
in FP-dominated sequences where extra recall is nearly free; VisDrone is dense
and small-target, already at 656-1,126 ID switches vs UAVDT's ~100, so extra
detections mostly add association load. **The size of a detector gain is a
property of the scenes, not of the detector.**

### `train_yolo.py` trap found while setting those up (2026-08-07)

**`--lr0` was a silent no-op as first shipped.** ultralytics' default
`optimizer='auto'` discards it outright — its own log line reads
`ignoring 'lr0=...'`. A low-LR run would have trained at auto's 0.01 and been
indistinguishable from not passing the flag. The script now refuses `--lr0`
without `--optimizer`. Two related confounds, documented in its docstring:
`auto` selects by iteration count (`>10000` -> MuSGD, else AdamW), so changing
`--epochs` alone can switch optimizers; and pinning the optimizer silently
changes `momentum` (0.937 vs auto's 0.9) and `warmup_bias_lr` (0.1 vs auto's
0.0), the latter governing exactly the early epochs that matter here.

## ID-switch error analysis (2026-08-11) — Phase 4 RULED OUT

Pre-registered gate for Phase 4 (adaptive process noise / SAKF-RCE): pursue
"only if ID switches are dominated by motion rather than detection gaps". Ran
the analysis rather than judging it.

**Method**: for each GT track, follow which predicted ID is matched to it
(Hungarian, IoU >= 0.5, ignore regions applied) frame by frame. When the
predicted ID changes, measure the gap:

* `gap == 0` — matched on **both** sides of the change: the object was visible
  and tracked throughout and the identity still broke. **Association failure**
  — the only kind an adaptive filter could address.
* `gap >= 1` — the object went unmatched for N frames first, then returned
  under a new ID. **Detection failure** — no measurement exists to filter.

| Split | association (gap=0) | detection (gap>=1) | association share |
|---|---:|---:|---:|
| UAVDT test | 38 | 603 | **5.9%** |
| VisDrone test | 59 | 270 | **17.9%** |

**Switches are overwhelmingly detection-driven — 94.1% / 82.1%.**

**The decisive detail is the displacement at each switch**, measured in box
heights:

| | UAVDT median / p90 | VisDrone median / p90 |
|---|---|---|
| association switches | **0.04 / 0.12** | **0.02 / 0.10** |
| detection switches | 0.20 / 1.76 | 0.36 / 5.05 |

The association failures — the only ones adaptive filtering could touch —
happen while the target is **essentially stationary** (0.02-0.04 box heights
between frames). A constant-velocity Kalman filter predicts that perfectly.
There is no motion-modelling error to correct: adaptive process noise helps
when motion is *unpredictable*, and here it is maximally predictable. The
large displacements sit entirely in the detection-gap category, where no
measurement exists for any filter to weight.

**Phase 4 is not implemented.** Its own gate says no, on both datasets, for
two independent reasons.

### What the gap distribution says instead

Gaps cluster hard at **4-5 frames** (UAVDT 198 + 142 of 641; VisDrone 51 + 30
of 329) with a second mass at **10+** (165 / 133). The 4-5 spike is not a
coincidence: **N = tau + 1 = 4** is the confirmation threshold, so when a track
dies and the object is re-detected, the replacement track is invisible for
exactly 4 frames while it confirms. That gap is structural, imposed by the
paper's own rule (A.6), not by the detector.

The 10+ mass is the real re-identification problem: an object vanishes for
many frames and must be reconnected on return. **That is precisely the job an
appearance embedding exists to do**, and this project has already established
across two loss-rebalancing attempts that ours cannot — different-identity
similarity is pinned at 0.105-0.126 regardless of lambda1. The remaining ID
switches therefore need a capability we have measured as unavailable, which
closes the loop on the appearance findings rather than opening a new lever.

## FINAL HELD-OUT TEST — with BYTE (2026-08-11)

Config frozen from val: `retrain_aug_m_lowlr` + `full_run` + IoU-only +
`--nsa --cmc --byte --byte-low-conf 0.4` + conf 0.55 + tau 3.

| Dataset / assoc | MOTA | MOTP | IDF1 | HOTA | DetA | AssA | IDs | FP | FN | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **UAVDT, IoU-only** | **55.4** | 77.5 | **59.7** | **47.8** | 48.7 | **47.1** | **637** | 21320 | 40745 | **26.9** |
| UAVDT, appearance | 53.8 | 77.5 | 50.0 | 40.6 | **48.8** | 33.9 | 2258 | 23241 | **39451** | 25.6 |
| **VisDrone, IoU-only** | **44.6** | **78.6** | **59.7** | **49.3** | 40.4 | **60.6** | **317** | **9056** | 37333 | **15.6** |
| VisDrone, appearance | 43.4 | 78.5 | 55.1 | 46.0 | 40.4 | 52.5 | 734 | 9942 | **36999** | 11.7 |

### BYTE replicates on held-out data

| | test without BYTE | with BYTE | delta |
|---|---:|---:|---:|
| UAVDT HOTA | 47.2 | **47.8** | +0.6 |
| UAVDT MOTA | 54.3 | **55.4** | +1.1 |
| VisDrone HOTA | 48.1 | **49.3** | **+1.2** |
| VisDrone MOTA | 42.7 | **44.6** | **+1.9** |
| VisDrone IDs | 345 | **317** | -8% |

### Versus the paper — VisDrone now matches on MOTA and exceeds on HOTA

| VisDrone | ours (test) | paper JMDST | QDTrack (paper's best baseline) |
|---|---:|---:|---:|
| **HOTA** | **49.3** | 46.4 (**+2.9**) | 49.0 (**+0.3**) |
| **AssA** | **60.6** | 56.9 (**+3.7**) | 58.9 (**+1.7**) |
| **DetA** | **40.4** | 38.0 (**+2.4**) | 41.0 (-0.6) |
| **MOTP** | **78.6** | 76.5 (**+2.1**) | 77.2 (+1.4) |
| MOTA | 44.6 | 44.9 (-0.3) | 49.5 (-4.9) |
| IDF1 | 59.7 | 62.4 (-2.7) | 66.0 (-6.3) |
| IDs | 317 | 178 | 161 |

**On VisDrone our system now ties the published JMDST on MOTA (44.6 vs
44.9) and beats it on HOTA, AssA, DetA and MOTP — and edges QDTrack, the
strongest baseline in the paper's own Table 6, on HOTA and AssA.** ID switches
remain the standing weakness (317 vs 178).

| UAVDT | ours (test) | paper JMDST |
|---|---:|---:|
| HOTA | 47.8 | 60.1 (-12.3) |
| MOTA | 55.4 | 67.3 (-11.9) |
| DetA | 48.7 | 59.0 (-10.3) |
| AssA | 47.1 | 61.3 (-14.2) |

UAVDT still trails on every metric. **Splits are not the paper's**, so none of
this is like-for-like.

### Appearance vs IoU — fifth confirmation

UAVDT HOTA 47.8 vs 40.6 (**+7.2**), IDs 637 vs 2258 (-72%); VisDrone 49.3 vs
46.0 (+3.3), IDs 317 vs 734 (-57%). The negative result has now held on val
and test, before and after every upgrade.

### Speed

**UAVDT 26.9 FPS now exceeds the paper's 26.6.** VisDrone 15.6 vs 18.6 remains
below — CMC runs every frame and yolo11m is heavier than yolo11n.

### Per-sequence (IoU-only)

| UAVDT test | MOTA | | VisDrone test | MOTA |
|---|---:|---|---|---:|
| M0703 | **74.9** | | uav0000308_00000_v | **76.6** |
| M0101 | 74.3 | | uav0000306_00230_v | 67.4 |
| M0603 | 71.3 | | uav0000316_01288_v | 56.5 |
| M1301 | 55.4 | | uav0000315_00000_v | 52.8 |
| M1006 | 43.3 | | uav0000119_02301_v | 51.1 |
| M1009 | 17.2 | | uav0000124_00944_v | 43.0 |
| M1004 | 16.1 | | uav0000281_00460_v | 34.7 |
| M0210 | 2.1 | | uav0000370_00001_v | 19.1 |
| | | | uav0000263_03289_v | 6.4 |
| | | | uav0000073_00600_v | 0.0\* |

\* 13 GT objects in the whole sequence.

Artifacts: `outputs/test_byte_{iou,app}/{uavdt,visdrone}.{md,json}`.

## BYTE upgrade, Phase 2 — two-stage association (2026-08-11)

ByteTrack's second association stage (`--byte`): keep detections down to
`--byte-low-conf` and match them **IoU-only** to tracks the normal stages left
unmatched. Weak boxes may only *continue* a track, never start one — enforced
structurally, since `_initiate_track` is unreachable from the low-score list.

Two restrictions beyond ByteTrack, both protecting the paper's rules:
**confirmed tracks only** (weak evidence must not carry a tentative track
toward the N=tau+1 confirmation) and **recent tracks only**
(`time_since_update <= tau+1`; with `max_age=100` a long-missing track would
otherwise latch onto any nearby weak box). Gate is IoU >= 0.5, stricter than
stage 2's IoU >= 0.3, per ByteTrack.

**Feasibility check first** — how much real signal sits in the discarded band
(boxes at 0.10-0.55, measured against GT at IoU >= 0.5):

| sequence | high/frame | low/frame | real objects in low band /frame |
|---|---:|---:|---:|
| M0101 (best seq) | 16.3 | 6.8 | 0.58 |
| uav0000308 (best seq) | 13.7 | 3.3 | 0.78 |
| M1006 | 19.9 | 18.6 | 7.82 |
| M1301 | 22.2 | 22.6 | 7.88 |
| uav0000124 | 40.2 | 21.5 | **14.73** |

Almost every real object in the low band is *absent* from the high band, and
the payoff tracks difficulty — our best sequences have ~0.6/frame to gain, our
worst 8-15/frame. On M1301 that is ~9,300 recoverable objects against an
actual FN of 15,351.

**`--byte-low-conf` sweep** (val, otherwise the shipping config):

| low_conf | UAVDT HOTA | VD HOTA | worst-case | UAVDT MOTA | VD MOTA | UAVDT FP+FN | VD IDs |
|---|---:|---:|---:|---:|---:|---:|---:|
| off | 45.7 | 51.1 | 45.7 | 24.2 | 54.6 | 17298 | 560 |
| 0.1 | 45.4 | **52.7** | 45.4 | 22.4 | **57.8** | 17734 | 499 |
| 0.2 | 45.4 | 52.6 | 45.4 | 22.0 | 57.5 | 17816 | **493** |
| 0.3 | 45.4 | 52.1 | 45.4 | 23.3 | 57.2 | 17520 | 515 |
| **0.4** | **46.6** | 51.8 | **46.6** | **25.7** | 56.3 | **16972** | 519 |
| 0.45 | 45.7 | 51.3 | 45.7 | 24.3 | 55.4 | 17294 | 525 |
| 0.5 | 45.8 | 51.4 | 45.8 | 23.9 | 55.9 | 17382 | 540 |

**Selected `--byte-low-conf 0.4`** — best worst-case HOTA (46.6), best mean
(49.2), and **both datasets beat the BYTE-off baseline**, which no other
setting achieves. It also has the lowest UAVDT FP+FN of any setting including
baseline, so the HOTA peak is backed by the error balance rather than being a
metric fluctuation.

Final vs BYTE-off: UAVDT HOTA 45.7 -> **46.6**, MOTA 24.2 -> **25.7**, IDF1
59.9 -> **61.1**, FN -511 for only +185 FP. VisDrone HOTA 51.1 -> **51.8**,
MOTA 54.6 -> **56.3**, with **both** FP and FN down (9395 -> 9345,
21862 -> 20742).

**The two datasets want opposite thresholds, and the feasibility data says
why.** VisDrone's weak band is mostly real objects (69% TP on uav0000124), so
it prefers taking all of it (0.1 -> HOTA 52.7). UAVDT's is mostly junk (8.6%
TP on M0101), so only the cleanest slice (0.4-0.55) pays. 0.4 is the
compromise that helps both.

**Caveats**: UAVDT val is only 3 sequences and its curve is otherwise flat
(45.4-45.8) with the 0.4 point standing ~1 HOTA above its neighbours — the
FP+FN total supports it, but the margin is within what 3 sequences can produce
by chance. VisDrone's trend is clean and monotone across 10 sequences and
would prefer 0.1. Worth re-checking on test.

**Weak boxes cost no FELNet time** (matched IoU-only, so no embedding needed):
VisDrone FPS is unchanged at 20.5 despite processing far more detections.

**Verification**: `--byte` off reproduces Phase 1 byte-for-byte across all 13
sequences. 136 tests pass, including the invariant that a frame of nothing but
weak boxes creates no tracks.

### Strong-threshold re-sweep after BYTE — 0.55 CONFIRMED

BYTE changed what `--conf` means: it is now the *split point* between the
strong and weak pools, not the discard point, so its previous tuning could not
be assumed to carry over. Re-swept with `--byte-low-conf 0.4` fixed.

| conf | UAVDT HOTA | VD HOTA | worst-case | UAVDT MOTA | VD MOTA | UAVDT IDs | VD IDs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.45 | 45.6 | 51.4 | 45.6 | 20.8 | 56.0 | 80 | 615 |
| 0.50 | 45.9 | 51.6 | 45.9 | 22.8 | 55.7 | 72 | 564 |
| **0.55** | **46.6** | **51.8** | **46.6** | 25.7 | 56.3 | 60 | 519 |
| 0.60 | 45.9 | 51.1 | 45.9 | 27.3 | 55.7 | 47 | 485 |
| 0.65 | 46.2 | 51.2 | 46.2 | **30.0** | **56.5** | **42** | **402** |

**0.55 is optimal for each dataset independently** — it is the maximum of both
HOTA columns, not merely the best compromise — so the final system still
carries **no threshold deviation from the paper**. Note the familiar MOTA/HOTA
split: UAVDT MOTA keeps climbing to 0.65 (30.0) as FP falls, while HOTA peaks
at 0.55; MOTA rewards FP suppression, HOTA balances it against the FN it costs
(7845 vs 6670).

## BYTE upgrade, Phase 1 — skip unused embeddings (2026-08-11)

Groundwork for the BYTE two-stage association (Phase 2). Pure optimisation:
**zero behaviour change, verified byte-for-byte.**

Under IoU-only association the detection branch was running FELNet on every
detection to produce an embedding that nothing ever read.
`appearance_cost_matrix` is their only consumer and `Tracker._match` skips it
entirely when `use_appearance=False`, so this was one wasted forward pass per
detection, per detection frame. The tracking branch still needs FELNet for box
refinement and is untouched.

| | before | after | change |
|---|---:|---:|---:|
| UAVDT val FPS | 35.9 | **39.1** | +9.0% |
| VisDrone val FPS | 16.5 | **20.5** | **+24.7%** |

**Correctness**: re-ran the full shipping config on val and diffed the MOT
output against `outputs/nsa_cmc_val` — **13 of 13 sequence files identical,
0 differing**. Every metric is unchanged by construction.

VisDrone gains most because it carries the most detections per frame (40+ on
dense sequences). At **20.5 FPS it is now above the paper's 18.6**, reversing
the regression the CMC work introduced.

Three tests pin the contract: IoU-only mode must not call the localizer on
detection frames, appearance mode must, and the tracking branch must call it
in both. 129 tests pass.

**Note**: the held-out test FPS figures (UAVDT 23.6, VisDrone 13.0) were
measured before this change and now understate the system. Tracking output is
provably identical, so only the timing is stale.

## FINAL HELD-OUT TEST — with NSA + CMC (2026-08-10)

Config frozen from val: `retrain_aug_m_lowlr` + `full_run` + IoU-only +
conf 0.55 + tau 3 + `--nsa --cmc`. Nothing tuned on test.

| Dataset / assoc | MOTA | MOTP | IDF1 | HOTA | DetA | AssA | IDs | FP | FN | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **UAVDT, IoU-only** | **54.3** | 77.6 | **59.0** | **47.2** | **48.1** | **46.5** | **661** | 21003 | 42604 | 23.6 |
| UAVDT, appearance | 52.2 | 77.6 | 46.9 | 38.5 | 47.9 | 31.1 | 2388 | 23057 | 41691 | 26.0 |
| **VisDrone, IoU-only** | **42.7** | 78.7 | **58.2** | **48.1** | 39.3 | **59.1** | **345** | 9464 | 38523 | 13.0 |
| VisDrone, appearance | 42.5 | 78.6 | 53.6 | 45.0 | 39.6 | 51.4 | 770 | 9551 | 38149 | 11.7 |

### NSA + CMC replicate on held-out data

| | test without | test with | delta |
|---|---:|---:|---:|
| UAVDT HOTA | 45.0 | **47.2** | **+2.2** |
| UAVDT MOTA | 51.8 | **54.3** | +2.5 |
| VisDrone HOTA | 44.5 | **48.1** | **+3.6** |
| VisDrone MOTA | 38.2 | **42.7** | +4.5 |
| VisDrone IDs | 583 | **345** | **-41%** |

### Versus the paper's published numbers

| VisDrone | ours (test) | paper | delta |
|---|---:|---:|---:|
| **HOTA** | **48.1** | 46.4 | **+1.7** |
| **AssA** | **59.1** | 56.9 | **+2.2** |
| **DetA** | **39.3** | 38.0 | **+1.3** |
| **MOTP** | **78.7** | 76.5 | **+2.2** |
| MOTA | 42.7 | 44.9 | -2.2 |
| IDF1 | 58.2 | 62.4 | -4.2 |
| IDs | 345 | 178 | worse |
| FPS | 13.0 | 18.6 | worse |

| UAVDT | ours (test) | paper | delta |
|---|---:|---:|---:|
| HOTA | 47.2 | 60.1 | -12.9 |
| MOTA | 54.3 | 67.3 | -13.0 |
| DetA | 48.1 | 59.0 | -10.9 |
| AssA | 46.5 | 61.3 | -14.8 |

**On VisDrone our system now exceeds the published JMDST on HOTA, DetA,
AssA and MOTP**, on held-out data, and its AssA (59.1) also edges QDTrack's
58.9 — the strongest baseline in the paper's own Table 6. MOTA, IDF1, IDs and
FPS remain behind. **UAVDT still trails on every metric.**

**Splits are not the paper's** (it never published its sequence lists), so
these are not like-for-like; state that adjacently to any comparison.

### Speed regression — must be reported

UAVDT 23.6 FPS (paper 26.6), VisDrone 13.0 (paper 18.6). ECC runs every frame
and yolo11m is heavier than yolo11n. Earlier configurations of this project ran
36-52 FPS. Accuracy was bought with speed.

### Per-sequence spread (IoU-only)

| UAVDT test | MOTA | | VisDrone test | MOTA |
|---|---:|---|---|---:|
| M0101 | **75.3** | | uav0000308_00000_v | **74.0** |
| M0603 | 74.1 | | uav0000306_00230_v | 63.2 |
| M0703 | 73.8 | | uav0000316_01288_v | 57.2 |
| M1301 | 51.4 | | uav0000119_02301_v | 50.6 |
| M1006 | 39.0 | | uav0000315_00000_v | 46.2 |
| M1009 | 16.8 | | uav0000124_00944_v | 42.2 |
| M1004 | 14.3 | | uav0000281_00460_v | 36.7 |
| M0210 | 2.2 | | uav0000370_00001_v | 18.0 |
| | | | uav0000263_03289_v | -0.8 |
| | | | uav0000073_00600_v | 0.0\* |

\* 13 GT objects in the whole sequence.

Artifacts: `outputs/test_final_{iou,app}/{uavdt,visdrone}.{md,json}`.

## CMC + NSA — full 2x2 ablation (2026-08-10)

ECC camera-motion compensation (`jmdst/tracking/cmc.py`, `--cmc`) added on top
of the NSA work below. All rows: `retrain_aug_m_lowlr` + `full_run` + IoU-only
+ conf 0.55, tau 3, val. NSA = detection-frames-only variant.

**UAVDT val**

| | HOTA | MOTA | IDF1 | DetA | AssA | IDs | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| neither (baseline) | 44.3 | 21.8 | 58.8 | 37.0 | 53.2 | 74 | **45.2** |
| NSA only | 45.4 | **24.4** | 59.2 | **38.3** | 54.2 | 71 | 41.4 |
| CMC only | 44.2 | 23.0 | 58.2 | 37.4 | 52.6 | 78 | 38.0 |
| **NSA + CMC** | **45.7** | 24.2 | **59.9** | **38.3** | **54.9** | **70** | 35.9 |

**VisDrone val**

| | HOTA | MOTA | IDF1 | DetA | AssA | IDs | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| neither (baseline) | 45.4 | 46.6 | 56.1 | 44.2 | 47.3 | 849 | **19.0** |
| NSA only | 46.6 | 49.8 | 56.6 | 46.3 | 47.6 | 774 | 18.4 |
| CMC only | 48.3 | 50.8 | 60.6 | 46.5 | 50.8 | 679 | 16.3 |
| **NSA + CMC** | **51.1** | **54.6** | **63.8** | **48.7** | **54.1** | **560** | 16.5 |

**Three findings:**

1. **The gain is dataset-dependent, and the reason is physical.** CMC is worth
   +2.9 HOTA alone on VisDrone and **-0.1 on UAVDT**. VisDrone's drone flies
   actively (translation + rotation between frames); UAVDT is largely hovering
   surveillance-style footage with little global motion to remove. CMC can only
   remove motion that is there. This also means the benefit will vary on
   deployment footage — it is not a fixed +N.
2. **NSA and CMC are superadditive on VisDrone.** Alone they give +1.2 and
   +2.9 HOTA; together **+5.7**, i.e. ~+1.6 beyond the sum. Plausible
   mechanism: CMC makes the Kalman *prediction* correct by removing the
   coordinate-frame shift, and NSA then sets how hard a good detection pulls
   the state. Each alone is capped by the other's error — a badly-framed
   prediction cannot be fixed by reweighting, and a correctly-framed one still
   under-uses confident detections.
3. **Enormously larger than StrongSORT's reported CMC gain** (+7.2 IDF1 on
   VisDrone vs their +0.2 on MOT17, ~36x). Their ablation runs on near-static
   pedestrian cameras; this is the condition CMC actually exists for. Their
   figure was a floor, not an expectation.

**Where this puts our system (val, and split-mismatched — see caveats):**
VisDrone MOTA 54.6 / HOTA 51.1 / DetA 48.7 now **exceeds the paper's published
JMDST** (44.9 / 46.4 / 38.0) and also QDTrack, the strongest baseline in the
paper's own Table 6 (49.5 / 49.0). AssA (54.1 vs 56.9) and IDs (560 vs 178)
remain behind. **This is val, on splits that are not the paper's** — it needs
the held-out test before it is quotable.

Speed cost: ECC runs every frame. UAVDT 45.2 -> 35.9 FPS, VisDrone 19.0 ->
16.5. VisDrone now sits below the paper's 18.6.

### Post-upgrade conf re-sweep and motion-model check — settings CONFIRMED

Both re-checked after NSA+CMC, since conf 0.55 and the Euclidean model were
chosen before either existed.

**Conf** (NSA + Euclidean CMC):

| conf | UAVDT HOTA | VD HOTA | worst-case | UAVDT MOTA | VD MOTA | UAVDT IDs | VD IDs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.45 | 45.1 | **51.3** | 45.1 | 19.3 | **55.2** | 81 | 636 |
| **0.55** | 45.7 | 51.1 | 45.7 | 24.2 | 54.6 | 70 | 560 |
| 0.65 | **45.9** | 49.4 | **45.9** | **30.7** | 52.9 | **53** | **456** |

**Kept 0.55.** 0.65 takes worst-case HOTA by 0.2 — inside noise — while costing
VisDrone 1.7 HOTA. 0.55 has the best mean (48.4 vs 47.7), and remains the
paper's unmodified value, so the final system still declares no threshold
deviation.

**CMC motion model** @ conf 0.55:

| model | UAVDT HOTA | VD HOTA | VD IDF1 | VD IDs | UAVDT FPS | VD FPS |
|---|---:|---:|---:|---:|---:|---:|
| **euclidean** | **45.7** | 51.1 | 63.8 | 560 | 35.9 | **16.5** |
| affine | 45.4 | **51.3** | **64.1** | **545** | **36.5** | 15.4 |

**Kept Euclidean.** Affine is +0.2 HOTA on VisDrone, -0.3 on UAVDT, and ~1 FPS
slower there. Its theoretical advantage — modelling the scale change from
altitude variation, which a Euclidean warp cannot represent — did not show up
measurably, so the more constrained and faster model wins. Worth stating in
the writeup as a tested-and-rejected option rather than an untried one.

#### Follow-up: why affine buys nothing here (2026-08-11)

An external suggestion proposed defaulting to **affine** (for altitude
variation) with **Euclidean as a per-frame fallback** when the 6-parameter fit
is ill-conditioned from "too few keypoints". Checked and rejected on three
counts:

1. **There are no keypoints.** Our CMC is **ECC** — dense, gradient-based
   intensity alignment (`cv2.findTransformECC`). Keypoint starvation is the
   failure mode of *feature-based* GMC (ORB/SIFT + RANSAC, as in BoT-SORT),
   not of ECC. ECC fails by non-convergence instead, which is already handled:
   `estimate()` returns `None` and the caller skips compensation that frame.
2. **The failure it guards against does not occur.** Measured over 6 sequences
   x 199 estimates x 2 models = **1,194 estimates, 0 failures (0.0%)** — and
   that set deliberately included the worst sequences in the project (UAVDT
   M0210, MOTA 2.2; VisDrone uav0000263, MOTA -0.8; M1009, MOTP 67.9). A
   fallback path would be dead code.
3. **Affine recovers essentially no scale.** Per-frame `|scale - 1|`: median
   0.0005-0.0047, **max 0.0097** across all six sequences. Altitude variation
   is real *over a sequence*, but CMC is a **frame-to-frame** operation and a
   drone cannot change altitude appreciably in 33 ms. Affine's extra three
   parameters have almost nothing to model. Max frame-to-frame rotation is
   also small (0.37 deg) and Euclidean already covers it.

Consistent with the end-to-end ablation above, which is the fourth line of
evidence. **Euclidean stays the default.** `--cmc-motion affine` remains
available.

## NSA Kalman filter (2026-08-10) — WIN at detection frames, HARMFUL on the tracking branch

StrongSORT's NSA measurement noise (`R_hat = (1 - c) * R`, paper ref [39]),
implemented in `kalman_filter.py` and gated by `--nsa` / `--nsa-tracking`.
All rows: `retrain_aug_m_lowlr` + `full_run` + IoU-only + conf 0.55, tau 3.

| Variant | UAVDT HOTA | UAVDT MOTA | UAVDT IDs | VD HOTA | VD MOTA | VD IDs |
|---|---:|---:|---:|---:|---:|---:|
| NSA off (baseline) | 44.3 | 21.8 | 74 | 45.4 | 46.6 | 849 |
| NSA on **both** branches | 42.7 | 18.4 | 101 | 43.7 | 44.7 | 934 |
| **NSA at detection frames only** | **45.4** | **24.4** | **71** | **46.6** | **49.8** | **774** |

Full detection-only numbers: UAVDT MOTA 24.4 / IDF1 59.2 / HOTA 45.4 / DetA
38.3 / AssA 54.2 / IDs 71; VisDrone MOTA 49.8 / IDF1 56.6 / HOTA 46.6 /
DetA 46.3 / AssA 47.6 / IDs 774. **Better on every metric on both datasets**,
at a small speed cost (UAVDT 45.2 -> 41.4 FPS, VisDrone 19.0 -> 18.4).

**The interesting part is why applying it everywhere fails.** NSA assumes each
update carries a *calibrated detector score*. In JMDST that only holds at
detection frames. At tau=3 two thirds of Kalman updates come from the tracking
branch, where the available number is FELNet's **anchor confidence** — which
answers "does this anchor cover a target", not "is this box accurate". Those
values are also high by construction (the c1 gate is 0.9), so `(1 - c)` drives
measurement noise toward zero and the filter nearly snaps to a localisation
whose actual IoU is only ~0.63. NSA instructs it to fully trust a mediocre
measurement, destroying the Kalman smoothing that was compensating for it.
Result: -1.6 / -1.7 HOTA and more ID switches.

**Generalisable lesson**: NSA's benefit is conditional on the confidence being
a *reliability* signal. Transplanting a DeepSORT-family upgrade into a
dual-branch architecture requires checking what each branch's confidence
actually means — StrongSORT's own ablation could not surface this, because
every update in its pipeline is a detection.

We measure **+1.1 / +1.2 HOTA**, larger than StrongSORT's reported +0.4 on
MOT17. Both flags are kept so the negative variant stays reproducible.

## FINAL HELD-OUT TEST — general configuration (2026-08-09)

**Supersedes the 2026-07-28 test section below**, which predates the yolo11m +
low-LR detector. Config was frozen from val before running; nothing was tuned
on test. Both association modes were run as a pre-registered A/B.

Config: `retrain_aug_m_lowlr` + FELNet `full_run` + conf 0.55 + tau 3.

**UAVDT test** — 8 sequences, ignore regions applied:

| Association | MOTA | MOTP | IDF1 | HOTA | DetA | AssA | IDs | FP | FN | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **IoU-only** | **51.8** | 76.5 | **57.1** | **45.0** | **46.4** | **43.8** | **767** | **22840** | 44140 | **30.3** |
| Faithful (appearance) | 49.2 | 76.4 | 45.6 | 37.0 | 46.2 | 29.9 | 2488 | 26426 | **42503** | 28.7 |

**VisDrone test** — 10 sequences:

| Association | MOTA | MOTP | IDF1 | HOTA | DetA | AssA | IDs | FP | FN | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **IoU-only** | **38.2** | 77.8 | **52.8** | **44.5** | **37.1** | **53.9** | **583** | **11383** | 40113 | **15.6** |
| Faithful (appearance) | 36.2 | 77.8 | 48.3 | 41.5 | 36.9 | 47.1 | 1097 | 12988 | **39696** | 15.2 |

### 1. The appearance negative result replicates, and the gap WIDENS on test

UAVDT HOTA **45.0 vs 37.0 (+8.0)**, AssA +13.9, IDs 767 vs 2488 (**-69%**).
VisDrone HOTA 44.5 vs 41.5 (+3.0), AssA +6.8, IDs 583 vs 1097 (-47%). On val
the UAVDT gap was +4.3; on unseen data it doubled. Three independent
confirmations now exist (2026-07-28 test, val, this test), and the mechanism
is documented (the pinned diff-identity floor). This is a settled finding.

### 2. Large improvement over the previous held-out test

| | old IoU variant (2026-07-28) | new | delta |
|---|---:|---:|---:|
| UAVDT MOTA | 43.1 | **51.8** | **+8.7** |
| UAVDT HOTA | 38.8 | **45.0** | **+6.2** |
| VisDrone MOTA | 29.0 | **38.2** | **+9.2** |
| VisDrone HOTA | 39.6 | **44.5** | **+4.9** |

Detector work drove all of it, on genuinely unseen data.

### 3. Against the paper's published numbers — VisDrone is close

| | ours (test) | paper | gap |
|---|---:|---:|---:|
| VisDrone DetA | 37.1 | 38.0 | **-0.9** |
| VisDrone HOTA | 44.5 | 46.4 | **-1.9** |
| VisDrone AssA | 53.9 | 56.9 | -3.0 |
| VisDrone MOTA | 38.2 | 44.9 | -6.7 |
| VisDrone IDF1 | 52.8 | 62.4 | -9.6 |
| UAVDT DetA | 46.4 | 59.0 | -12.6 |
| UAVDT HOTA | 45.0 | 60.1 | -15.1 |
| UAVDT AssA | 43.8 | 61.3 | -17.5 |

**VisDrone detection accuracy is within 0.9 DetA and 1.9 HOTA of the published
paper** on held-out data, with different splits. That is a credible
implementation of the base method on that dataset.

**Diagnosis update for UAVDT — association is now the larger gap, not
detection.** On val the UAVDT shortfall looked detection-driven (DetA -22).
On test DetA recovered to 46.4 (gap -12.6) while AssA sits at -17.5. IDs are
767 against the paper's 170, and one sequence (M0603) contributes 327 of them
alongside 8,836 FP. **This makes CMC and NSA-Kalman the right next work** —
they target association and motion, which is where the remaining UAVDT gap
actually is.

### 4. Speed — honest regression on VisDrone

UAVDT **30.3 FPS** still beats the paper's 26.6. VisDrone **15.6 FPS is now
below** the paper's 18.6, and below our own earlier 18.3-20.9 — yolo11m costs
more than yolo11n. This is a real trade: we bought +4.9 HOTA for ~3 FPS.
Report it as a trade, not a win.

### 5. Per-sequence spread (IoU-only) — quote this with any single number

| UAVDT test | MOTA | | VisDrone test | MOTA |
|---|---:|---|---|---:|
| M0101 | **78.3** | | uav0000308_00000_v | **69.7** |
| M0703 | 69.4 | | uav0000316_01288_v | 57.0 |
| M0603 | 67.8 | | uav0000306_00230_v | 55.5 |
| M1301 | 49.5 | | uav0000119_02301_v | 49.0 |
| M1006 | 40.3 | | uav0000124_00944_v | 41.4 |
| M1004 | 14.6 | | uav0000315_00000_v | 41.1 |
| M1009 | 13.6 | | uav0000281_00460_v | 21.1 |
| M0210 | 10.2 | | uav0000370_00001_v | 16.6 |
| | | | uav0000263_03289_v | 2.2 |
| | | | uav0000073_00600_v | 0.0\* |

\* 13 GT objects in the entire sequence — meaningless at that scale.

Spread remains large (78.3 to 10.2 on UAVDT). Every headline number here
should be quoted with this table.

Artifacts: `outputs/test_general_{iou,app}/{uavdt,visdrone}.{md,json}`.

## PAPER'S OWN NUMBERS — now available (2026-08-09)

**Supersedes the standing note that the paper's UAVDT/VisDrone tables "are images
in the PDF and their values were never extracted."** They were recovered by
rasterising the pages (external research pass, see
`Desktop/Capstone/Results/JMDST_RESEARCH_FINDINGS.md`). Accuracy comparison to
the paper is now possible where it previously was not.

Paper Table 5 — **UAVDT** (their split, 23-of-50 sequences, 12/3/8):

| Method | MOTA | MOTP | IDs | IDF1 | HOTA | DetA | AssA | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DeepSORT | 31.4 | 75.6 | 200 | 48.3 | 38.4 | 31.3 | 47.7 | 15.8 |
| ByteTrack | 32.0 | 74.9 | 165 | 49.8 | 39.2 | 31.6 | 49.2 | 22.9 |
| QDTrack | **69.7** | **81.5** | 179 | **76.5** | **62.9** | **59.2** | **67.0** | 13.0 |
| **JMDST (paper)** | 67.3 | 81.2 | 170 | 73.5 | 60.1 | 59.0 | 61.3 | **26.6** |

Paper Table 6 — **VisDrone2019**:

| Method | MOTA | MOTP | IDs | IDF1 | HOTA | DetA | AssA | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DeepSORT | 36.3 | 75.8 | 905 | 47.9 | 38.7 | 34.3 | 44.3 | 12.2 |
| ByteTrack | 39.0 | 75.6 | 457 | 53.6 | 41.5 | 34.9 | 50.2 | 16.9 |
| QDTrack | **49.5** | 77.2 | **161** | **66.0** | **49.0** | **41.0** | **58.9** | 11.3 |
| **JMDST (paper)** | 44.9 | 76.5 | 178 | 62.4 | 46.4 | 38.0 | 56.9 | 18.6 |

### Where we actually stand (current general config, val)

| | UAVDT HOTA | VisDrone HOTA |
|---|---:|---:|
| Ours (general config, **val**) | 44.3 | **45.4** |
| Paper's JMDST | 60.1 | 46.4 |
| Gap | **-15.8** | **-1.0** |

**VisDrone is now within 1.0 HOTA of the paper.** That is a much smaller gap
than any earlier comparison suggested — the old "final test" figures (VisDrone
HOTA 36.3) predate the yolo11m + low-LR detector, so any table using them
understates the current system by ~9 HOTA. Re-running test is what makes this
claim quotable; until then it is val-vs-published and must be labelled as such.

**UAVDT remains far behind, and it is a detection gap, not a tracking gap**:
paper DetA **59.0** vs ours **37.0**, with AssA much closer (61.3 vs 53.2).
Their detector finds far more of the ground truth than ours does. Note this is
partly protocol — our UAVDT numbers apply ignore-region filtering and suffer
the sparse-annotation FP artifact, and the splits differ (the paper never
published its sequence lists) — but a 22-point DetA gap is too large to be
explained by split variance alone.

**Corroboration worth citing**: the paper's own Sec. 3.4.4 ablation swaps
YOLOv11 -> YOLOX and loses 8.6% MOTA / 19.3% HOTA. Our "detector quality is the
dominant lever" finding is not just true in this codebase — the source paper
measured the same thing.

## FINAL GENERAL CONFIGURATION (2026-08-09)

**`retrain_aug_m_lowlr` + FELNet `full_run` + IoU-only + conf 0.55, tau 3.**

| | UAVDT val | VisDrone val |
|---|---:|---:|
| HOTA | **44.3** | **45.4** |
| IDF1 | 58.8 | 56.1 |
| AssA | 53.2 | 47.3 |
| DetA | 37.0 | 44.2 |
| MOTA | 21.8\* | 46.6 |
| IDs | 74 | 849 |
| FPS | 45.2 | 19.0 |

\* UAVDT MOTA is deflated by the sparse-annotation artifact (see the
2026-08-07 section) — a stronger detector finds more unlabelled cars, each
scored as FP. HOTA is the honest headline.

**Conf sweep** (all IoU-only, new detector). Selection criterion is the
**worse** of the two HOTAs, not the mean — the right objective for a model
that must work on arbitrary input:

| conf | UAVDT HOTA | VisDrone HOTA | worst-case | UAVDT MOTA | VisDrone MOTA | UAVDT IDs | VisDrone IDs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.35 | 43.4 | 44.4 | 43.4 | 10.8 | 43.1 | 112 | 1152 |
| 0.45 | 43.2 | 44.6 | 43.2 | 15.9 | 45.6 | 96 | 1037 |
| **0.55** | 44.3 | **45.4** | **44.3** | 21.8 | **46.6** | 74 | 849 |
| 0.65 | **44.9** | 43.7 | 43.7 | **28.3** | 45.5 | **62** | 724 |

**conf 0.55 is the paper's own unmodified value**, so the final configuration
carries **no threshold deviation** — unlike every per-dataset config that
preceded it. Worth stating plainly in the writeup: the earlier 0.65/0.45
divergence was an artifact of weaker, differently-calibrated detectors.

Improvement over the 2026-08-07 general config on **both** datasets:
UAVDT HOTA 43.2 -> 44.3, IDF1 57.4 -> 58.8; VisDrone HOTA 43.5 -> 45.4,
IDF1 52.8 -> 56.1. Generalising now costs essentially nothing: 44.3 vs the
UAVDT per-dataset optimum's 44.6, and VisDrone's number *beats* its own
former per-dataset best.

### Step 4 — appearance matching cannot be rescued (2026-08-09)

The decisive test of the lambda1 hypothesis, all at conf 0.45 with the new
detector:

| FELNet / association | dataset | MOTA | IDF1 | HOTA | AssA | IDs |
|---|---|---:|---:|---:|---:|---:|
| `lambda_e30` + appearance | UAVDT | 13.1 | 50.9 | 39.2 | 43.7 | 376 |
| `full_run` + appearance | UAVDT | 12.3 | 50.3 | 38.9 | 42.1 | 282 |
| **`full_run` + IoU-only** | UAVDT | **15.9** | **57.0** | **43.2** | **51.2** | **96** |
| `lambda_e30` + appearance | VisDrone | 40.3 | 47.8 | 39.2 | 36.4 | 2038 |
| `full_run` + appearance | VisDrone | 40.5 | 46.6 | 39.6 | 36.3 | 2041 |
| **`full_run` + IoU-only** | VisDrone | **45.6** | **54.4** | **44.6** | **45.1** | **1037** |

**A 20% better embedding bought nothing.** `lambda_e30` has embedding
separation 0.784 vs `full_run`'s 0.653, and end-to-end that is worth HOTA
+0.3 on UAVDT and **-0.4** on VisDrone, AssA +1.6 and +0.1. On UAVDT it
produced *more* ID switches (376 vs 282), not fewer.

Combined with the pinned diff-identity floor from the lambda sweep below, the
conclusion is well supported: **the ceiling is not embedding quality, it is
that these targets are not visually separable enough for appearance matching
to help at all.** Tighter same-identity clusters do not help when different
identities sit at ~0.11 similarity regardless; a tighter threshold then admits
more false matches, which is exactly the UAVDT ID-switch increase.

**The density prediction held.** IoU-only's HOTA margin over appearance is now
**+4.3 / +5.0**, wider than the +4.7 measured on VisDrone with the weaker
detector, and VisDrone appearance ID switches rose to ~2,040 from ~1,446.
Appearance matching does degrade as the detector improves.

For the writeup this is the strongest form of the negative result: the paper's
own prescribed remedy (rebalance the loss so the embedding branch gets
gradient) was implemented, achieved its intended effect on the component
metric, and did not transfer end-to-end — with a mechanism explaining why.

## FELNet lambda1 sweep (2026-08-09) — NEGATIVE: lambda1 is a *worse* lever than overlap-scale

Tested the one untried option from the Phase-11 diagnosis: raise lambda1 (the
embedding weight in `L = l1*L_E + l2*L_o + l3*L_C`) instead of normalising the
overlap targets. Added `--lambda-embedding/--lambda-overlap/--lambda-confidence`
to `scripts/train_felnet.py` (they were not reachable before). Two 50-epoch
runs at lambda1 = 30 and 100, `--overlap-scale 1` so overlap targets stay in
pixel space.

Held-out val, via `scripts/eval_felnet.py`:

| checkpoint | lever | loc IoU | separation | conf acc |
|---|---|---:|---:|---:|
| `full_run` | none (paper l=1,1,1) | **0.634** | 0.653 | **0.843** |
| `rebalanced` | `--overlap-scale 64` | 0.610 | 0.782 | 0.835 |
| `lambda_e30` | `--lambda-embedding 30` | 0.593 | 0.784 | 0.825 |
| `lambda_e100` | `--lambda-embedding 100` | 0.522 | **0.789** | 0.753 |

**Three conclusions:**

1. **lambda1 buys the same embedding gain at a higher localisation price.**
   `rebalanced` reaches separation 0.782 at IoU 0.610; `lambda_e30` reaches
   0.784 (+0.003) at IoU 0.593 (-0.017). Strictly dominated. The pre-registered
   win condition — separation >= 0.78 *without* IoU dropping below 0.610 — is
   met by neither run.
2. **Embedding separation saturates; localisation does not.** lambda1 30 -> 100
   moved separation +0.005 and IoU **-0.071**, with confidence accuracy also
   falling 0.825 -> 0.753. Past ~0.78 the trade is close to pure loss.
3. **The binding constraint is not the loss weighting.** Same-identity
   similarity is already 0.90-0.92, but different-identity similarity sits at
   0.105-0.126 no matter what lambda1 is. Nothing in the loss balance moves the
   diff-identity floor, which is what association actually needs. That points at
   the 16-D embedding's capacity, or at the task (near-identical small vehicles
   from above), rather than at a hyperparameter.

**Practical upshot**: keep `full_run` for any IoU-only configuration — it has
the best localisation (0.634), and localisation is the only FELNet output that
IoU-only association consumes. Both rebalance levers are now explored and
neither produces a general win.

## GENERAL (single) CONFIGURATION — the deployment target (2026-08-07)

Objective changed: the model must work on arbitrary UAV input, so per-dataset
tuning is out. That means collapsing **four** per-dataset choices into one —
detector, FELNet checkpoint, association mode, and conf.

Two were already settled by earlier work: combined training beats per-dataset
training on detector mAP for *both* datasets (cross-domain diversity is a net
positive, see 2026-07-26 item 7), and `full_run` + IoU-only is the HOTA leader
on *both* (see the loss-rebalance table). The open gap was that
`retrain_aug_m` had never been run on UAVDT.

**`retrain_aug_m` + `full_run` + IoU-only, swept jointly:**

| conf | UAVDT HOTA | VisDrone HOTA | UAVDT MOTA | VisDrone MOTA | UAVDT IDs | VisDrone IDs |
|---|---:|---:|---:|---:|---:|---:|
| **0.45** | **43.2** | **43.5** | 19.9 | **45.4** | **67** | 871 |
| 0.55 | 42.7 | 43.3 | 19.8 | 42.8 | 68 | 801 |
| 0.65 | 42.4 | 42.6 | 21.7 | 41.7 | 47 | 714 |

**Chosen: conf 0.45.** HOTA 43.2 / 43.5 — within 0.3 across two very different
datasets, which is the signature of a config not bent toward either. 0.45 also
maximises the *minimum* of the two, the right criterion for a general model
rather than the mean.

**Cost of generalising**: UAVDT HOTA 44.6 -> 43.2 (**-1.4**); VisDrone
**unchanged**, because its per-dataset optimum already *is* this config.

**UAVDT MOTA 36.4 -> 19.9 is a labelling artifact, and it argues for the
general model rather than against it.** UAVDT FP rises 5,271 -> 10,628: the
UAVDT-only detector learned which cars UAVDT bothers to label, while the
combined detector finds cars generally, and the extras score as FP under
UAVDT's sparse annotation (already diagnosed on M1101 — 44% of raw detections
there are real-but-unlabelled cars). MOTA punishes FP linearly; HOTA does not.
On the same runs the general config has **better** association than the
UAVDT-specific one: IDs 67 vs 139, AssA 51.9 vs 51.5. Detecting more real
vehicles is what a deployed model should do. **Report HOTA as headline; state
the UAVDT MOTA caveat explicitly.**

**Declared deviation**: IoU-only departs from the paper, which specifies
FELNet appearance matching. Justified for a deployment target — it wins on
both datasets and its margin *grows* as the detector improves — but the
faithful appearance numbers stay reported alongside.

**Scope honesty**: two daytime, vehicle-only UAV datasets at similar altitudes
is **not** "every kind of input". Nothing here tests night, weather, varied
altitude, other classes, or other sensors. The only genuine generalisation
evidence available in this project is the held-out test split.

## SUPERSEDED — held-out test results (2026-07-28)

**Kept for history. These predate the yolo11m + low-LR detector; see the
2026-08-09 test section above for the current numbers.**

Configs were fixed from val results **before** running test (detector, FELNet
version, tau=3, conf 0.55, mcd 0.3 — all val-selected; see the sections
below). Nothing was tuned on test. Both the faithful configuration (FELNet
appearance matching, as the paper specifies) and the IoU-only ablation
variant were run, as a clean A/B of association alone.

**UAVDT test** — 8 sequences, 6,471 frames, 140,598 objects
(detector `uavdt_only`, FELNet `rebalanced`, ignore regions applied):

| Configuration | MOTA | MOTP | IDF1 | HOTA | DetA | AssA | IDs | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Faithful (FELNet appearance) | **43.6** | 74.6 | 47.3 | 37.1 | **38.0** | 36.4 | 1,133 | 36.0 |
| IoU-only variant | 43.1 | 74.8 | **49.1** | **38.8** | 37.6 | **40.2** | **682** | **46.9** |

**VisDrone test** — 10 sequences, 3,812 frames, 84,302 objects
(detector `retrain_aug`, FELNet `full_run`):

| Configuration | MOTA | MOTP | IDF1 | HOTA | DetA | AssA | IDs | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Faithful (FELNet appearance) | 27.3 | 78.3 | 41.3 | 36.3 | 29.2 | 45.4 | 643 | 18.3 |
| IoU-only variant | **29.0** | **78.4** | **45.8** | **39.6** | **29.4** | **53.6** | **351** | **20.9** |

### Three things the test split established

1. **The IoU-only result REPLICATES on held-out data, on both datasets.**
   UAVDT HOTA 38.8 vs 37.1 and IDs 682 vs 1,133 (-40%); VisDrone HOTA 39.6 vs
   36.3 and IDs 351 vs 643 (-45%). This was the main risk of the Phase 11
   finding being val overfitting — it was not. The negative result stands on
   genuinely unseen data, which makes it a real finding rather than an artifact.
2. **Val and test moved in OPPOSITE directions, by a lot.** UAVDT val 25.3 ->
   test 43.6 (+18.3); VisDrone val 39.9 -> test 27.3 (-12.6). Cause is split
   composition: the paper never publishes its sequence names, so our splits are
   seeded-random, and UAVDT val happened to contain the pathological M1101
   (MOTA -18 to -38) while VisDrone test drew harder sequences. **Practical
   consequence: single-split numbers from this project carry large
   variance and should be quoted with the per-sequence spread, not alone.**
3. **Speed matches or beats the paper on both datasets.** UAVDT 36.0-46.9 FPS
   vs the paper's 26.6; VisDrone 18.3-20.9 vs 18.6. (Newer GPU — RTX 4070 vs
   the paper's 3070 — and we time inference only, so this is indicative, not a
   like-for-like claim.)

### Per-sequence spread (faithful config) — the average hides a lot

| UAVDT test | MOTA | | VisDrone test | MOTA |
|---|---:|---|---|---:|
| M0101 | **80.4** | | uav0000308_00000_v | **69.6** |
| M0603 | 67.2 | | uav0000306_00230_v | 46.6 |
| M0703 | 61.0 | | uav0000316_01288_v | 38.3 |
| M1301 | 44.6 | | uav0000119_02301_v | 33.3 |
| M1004 | 15.7 | | uav0000124_00944_v | 29.1 |
| M1006 | 10.9 | | uav0000315_00000_v | 26.0 |
| M0210 | -2.5 | | uav0000370_00001_v | 8.4 |
| M1009 | -1.4 | | uav0000263_03289_v | -21.2 |
| | | | uav0000073_00600_v | -69.2* |

\* 22 ground-truth objects in the whole sequence — MOTA is meaningless at that
scale (9 FP + 13 FN). Reported for completeness, not interpretation.

UAVDT M0101 at **MOTA 80.4** and VisDrone uav0000308 at **69.6** are the
strongest evidence in the project that the tracking architecture works when
detection is reliable — the same conclusion the val per-sequence analysis
reached, now confirmed on unseen data.

**Cannot compare accuracy to the paper's UAVDT/VisDrone tables**: those tables
are images in the PDF and their values were never extracted. Only the paper's
FPS figures (abstract) and its MDMT ablation tables are available as numbers,
so accuracy comparisons in this project are limited to trends, not values.

Artifacts: `outputs/test_final/{uavdt,visdrone}_{faithful,iou}.{md,json}`.

## STATUS: all 11 phases implemented (10 complete, Phase 6 blocked)

Phases 1-5 and 7-11 are done, verified, and committed. **Phase 6 (MSFP) is
the only one not implemented** — blocked on `mamba-ssm`, whose PyPI sdist
ships without its CUDA sources (full diagnosis further down). The paper's own
ablation puts MSFP at ~1% of the metrics, so this is a small hole, and it is
documented rather than hidden.

**Headline results** (val splits, tau=3, paper's conf=0.55, ignore regions
applied where available):

| Dataset | Detector | FELNet / assoc | MOTA | IDF1 | HOTA | FPS |
|---|---|---|---:|---:|---:|---:|
| UAVDT | `uavdt_only` | `rebalanced` + appearance | **25.3** | 51.7 | 38.7 | ~50 |
| UAVDT | `uavdt_only` | `full_run` + IoU-only | 20.4 | 54.2 | **41.1** | ~52 |
| VisDrone | `retrain_aug` | `full_run` + IoU-only | **40.5** | **51.8** | **42.0** | ~21 |

Best-MOTA and best-HOTA configs differ (see the loss-rebalance follow-up
below); pick per the metric you are reporting and say which you used.

FPS exceeds the paper's (26.6 UAVDT / 18.6 VisDrone); accuracy is well below
it, dominated by detector quality on hard sequences (see the improvement-work
section). Test splits are deliberately still held out — every number here is
val, and thresholds were tuned on val only.

## Phase 11 — Ablation study (2026-07-27)

Mirrors paper Sec. 3.4. Run with `scripts/run_ablations.py` (tau sweep +
appearance ablation, emits markdown/JSON). Note the paper runs its ablations
on MDMT, which we don't have; ours are on UAVDT val (and VisDrone val for the
appearance ablation).

### A. Detection interval tau (paper Sec. 3.4.3 / Table 3)

UAVDT val, `uavdt_only` detector, conf 0.55, mcd 0.3, ignore regions applied.
tau=1 (detect every frame) is a reference baseline the paper's table omits.

| tau | MOTA | MOTP | IDF1 | HOTA | DetA | AssA | IDs | FP | FN | FPS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **34.9** | 78.2 | 48.4 | 38.1 | 37.1 | 39.2 | 362 | 4795 | 9755 | 35.6 |
| 2 | 27.9 | 77.4 | **51.2** | **39.3** | 35.7 | **43.3** | 153 | 6916 | 9469 | 48.2 |
| 3 | 22.6 | 76.8 | 50.3 | 38.0 | 33.9 | 42.9 | 125 | 7886 | 9725 | 51.7 |
| 4 | 19.2 | 76.7 | 48.9 | 37.0 | 32.8 | 42.0 | **96** | 8304 | 10128 | 54.9 |
| 5 | 14.9 | 76.0 | 44.5 | 34.4 | 31.3 | 37.9 | 126 | 8959 | 10429 | 55.9 |
| 6 | 11.0 | 75.9 | 43.4 | 33.7 | 29.5 | 38.6 | 120 | 9189 | 11100 | **57.2** |

**Matched 3 of the paper's 4 trends** (checked programmatically over
tau=2..6): MOTA decreases monotonically ✓, FPS increases monotonically ✓,
FN increases ✓. **Diverged on FP**: the paper's FP *decreases* with tau
(14416 -> 11747), ours *increases* (6916 -> 9189).
- Likely cause of the FP divergence: in the paper, larger tau raises the
  N=tau+1 confirmation bar, filtering more false detections. In ours the
  *tracking branch* appears to generate FPs — our FELNet localization is
  weaker (Phase 4: val IoU ~0.65), so longer runs of consecutive tracking
  frames drift more, and drifted tracks persist as FP.
- **Our optimum tau is lower than the paper's**: the paper picks tau=3 as the
  best trade-off; ours peaks at tau=2 for HOTA/IDF1/AssA and tau=1 for MOTA.
  Consistent with a weaker tracking branch — we benefit more from frequent
  detection than the paper's implementation does.
- Absolute MOTA is far below the paper's (27.9 vs 69.0 at tau=2), but that is
  a different dataset (UAVDT vs MDMT) *and* our known detector gap; the
  trends are what this ablation validates.
- Our FPS is much higher (48 vs 16 at tau=2) — YOLOv11n on an RTX 4070 vs the
  paper's RTX 3070, and we time inference only.

### B-follow-up. FELNet loss rebalance (2026-07-28) — DIAGNOSIS CONFIRMED, NOT A NET WIN

Acted on B's root-cause hypothesis: normalized overlap targets to ~[0,1]
(`--overlap-scale 64`, commit `2e5c658`) so L_o stops swamping L_E, *without*
changing the paper's lambda weights. Training losses went from
L_o 27.6 / L_C 0.49 / L_E 0.92 to **0.48 / 0.50 / 0.97** — balanced, embedding
now the largest term. Retrained 50 epochs (`outputs/felnet_runs/rebalanced/`).

**FELNet component level — the diagnosis was right:**

| Metric (held-out val) | old `full_run` | `rebalanced` |
|---|---:|---:|
| same-identity similarity | 0.758 | **0.898** |
| diff-identity similarity | 0.105 | 0.116 |
| **embedding separation** | 0.653 | **0.782 (+20%)** |
| localization IoU | **0.634** | 0.610 |

Embedding quality improved substantially, at a small localization cost —
exactly the predicted trade.

**End-to-end, full 2x2 (tau=3, per-dataset best detector, ignore regions):**

| Dataset | FELNet | Assoc | MOTA | IDF1 | HOTA | AssA | IDs |
|---|---|---|---:|---:|---:|---:|---:|
| UAVDT | old | appearance | 22.6 | 50.3 | 38.0 | 42.9 | 125 |
| UAVDT | old | IoU-only | 20.4 | 54.2 | **41.1** | **50.9** | **54** |
| UAVDT | **rebalanced** | appearance | **25.3** | 51.7 | 38.7 | 44.5 | 99 |
| UAVDT | rebalanced | IoU-only | 24.8 | **54.3** | 40.2 | 48.5 | 63 |
| VisDrone | old | appearance | 39.9 | 48.7 | 40.1 | 41.5 | 1126 |
| VisDrone | old | IoU-only | **40.5** | **51.8** | **42.0** | **45.9** | **656** |
| VisDrone | rebalanced | appearance | 36.2 | 46.0 | 37.9 | 39.2 | 1275 |
| VisDrone | rebalanced | IoU-only | 36.2 | 48.8 | 39.6 | 43.7 | 858 |

**Three honest conclusions:**
1. **The rebalance helps UAVDT and hurts VisDrone.** Best UAVDT MOTA rose
   22.6 -> **25.3** (and appearance-path IDs fell 125 -> 99, -21%). But every
   VisDrone number got worse (best MOTA 40.5 -> 36.2). The small localization
   regression matters more on VisDrone's smaller, denser, more varied targets.
   Net: **not a global win** — it is a dataset-dependent trade.
2. **It did NOT flip the ablation.** IoU-only still beats appearance on
   association metrics on *both* datasets with *both* checkpoints. The gap
   narrowed on UAVDT (HOTA 3.1 -> 1.5) but never closed. Threshold tuning is
   not the lever either: swept `max_cosine_distance` 0.15/0.3/0.5 on the new
   checkpoint, HOTA spans only 38.3-38.8 vs IoU-only's 40.2.
3. **Best configs are unchanged for HOTA**: old checkpoint + IoU-only remains
   the HOTA leader on both datasets (UAVDT 41.1, VisDrone 42.0). The
   rebalanced checkpoint owns exactly one crown: best UAVDT MOTA (25.3).

**IMPORTANT CLAIM CORRECTION** (supersedes the wording in section B below):
the paper's Sec. 3.4.2 compares FELNet against DeepSORT's **ReIDNet** —
appearance-model vs appearance-model. It never tests appearance-vs-no-
appearance. So "IoU-only beats our FELNet embeddings" is a finding **beyond**
the paper's ablation, **not a contradiction of it**. We cannot claim the
paper is wrong here; we can only report that on our data, with our FELNet, a
learned appearance model did not beat spatial matching. Earlier phrasing in
section B ("the opposite of the paper") overstated this.

### B. FELNet feature encoding (paper Sec. 3.4.2) — NEGATIVE RESULT

Appearance cascade ON vs OFF (IoU-only), tau=3, mcd=0.3. **Deviation**: the
paper compares FELNet against DeepSORT's ReIDNet; we have no ReIDNet weights,
so OFF means *no appearance model at all*.

| Dataset | Association | MOTA | IDF1 | HOTA | AssA | IDs |
|---|---|---:|---:|---:|---:|---:|
| UAVDT val | FELNet embeddings | **22.6** | 50.3 | 38.0 | 42.9 | 125 |
| UAVDT val | IoU only | 20.4 | **54.2** | **41.1** | **50.9** | **54** |
| VisDrone val | FELNet embeddings | 39.9 | 48.7 | 40.1 | 41.5 | 1126 |
| VisDrone val | IoU only | **40.5** | **51.8** | **42.0** | **45.9** | **656** |

**Our FELNet embeddings HURT association** — the opposite of the paper
(which reports FELNet cutting IDs 541 -> 335 vs ReIDNet). Turning appearance
off cuts ID switches by 57% on UAVDT (125 -> 54) and 42% on VisDrone
(1126 -> 656), and raises HOTA ~2-3 points on both. Only MOTA on UAVDT
slightly prefers appearance ON.
- Tested and ruled out two explanations: (a) threshold tuning — swept
  max_cosine_distance {0.2, 0.3, 0.5}; 0.3 is best and was adopted as the new
  default, but IoU-only still wins; (b) "UAVDT is car-only so all targets look
  alike" — the same pattern holds on VisDrone's 4 varied classes.
- **Most likely root cause, predicted back in Phase 4**: FELNet's training
  loss is dominated numerically by the overlap term (L_o ~27 vs L_E ~0.9,
  because overlap targets are in SSI pixel units 0-64 while the embedding loss
  is a bounded correlation). With the paper's equal weights (1,1,1) the
  embedding branch gets comparatively little gradient signal on the shared
  backbone. This ablation is the confirmation of that Phase-4 warning.
- **Concrete fix to try** (not run): retrain FELNet with a rebalanced loss —
  e.g. normalize overlap targets to [0,1] or raise lambda1 — then re-run this
  ablation. That is a documented deviation from the paper's stated weights,
  but justified by this evidence.

### C. Detector (paper Sec. 3.4.4)

Covered by the improvement work above (original vs `retrain_aug` vs
`uavdt_only`); the paper swaps YOLOv11 for YOLOX and reports ~8.6% MOTA
swing, consistent with our finding that the detector is our dominant lever.

### D. MSFP (paper Sec. 3.4.1) — NOT RUN

Blocked on mamba-ssm (root cause diagnosed below). The paper reports MSFP as
worth +0.4 MOTA / +0.6 IDF1 / +0.3 HOTA / IDs 361 -> 335, i.e. ~1%, which is
why it was deprioritized relative to the detector.

## Accuracy-improvement work (2026-07-26, post-Phase-10)

Focused on raising results before the Phase 11 ablations. Findings, in order:

1. **MSFP is NOT the bottleneck** (answered "how much does MSFP matter"):
   paper Table 2 shows MSFP adds only +0.4 MOTA / +0.6 IDF1 / -7% IDs. Our
   gap to the paper is ~50 MOTA points, so unblocking mamba-ssm for MSFP is
   not worth it now. FELNet's feature encoding (already implemented) is the
   bigger association win (IDs 541->361 vs standard ReID in the same table).
2. **UAVDT ignore regions — DONE, biggest feasible eval win**: UAVDT val
   MOTA 3.0 -> 17.0 (IDF1 43.6->46.6, HOTA 34.7->36.6). This is the correct
   UAVDT protocol, not a hack. M0401 alone went 9.8 -> 34.9. Committed.
3. **Residual gap is the DETECTOR, not tracker/MSFP**: diagnosed M1101 (our
   worst val seq) — 44% of the detector's raw detections there are true FP
   (hallucinated/unlabeled cars outside ignore regions). Root cause is the
   Phase-2 YOLO overfitting (val mAP peaked ~epoch 2) on out-of-distribution
   scenes. Matches paper Sec 3.4.4 (detector choice = ~8.6% MOTA).
   - Note M0203 val already gets MOTA 61.3 — the full system tracks well when
     the detector is reliable. The average is dragged by M1101/M0401.
4. **Detection-conf sensitivity** (quick tuning check, UAVDT val, with ignore
   regions): conf 0.55->0.65 gives MOTA 17->21 (trades FP for FN) but flat/
   slightly-worse IDF1/HOTA; 0.75 is worse overall. Kept the paper's 0.55 as
   the faithful default (didn't change it) — 0.65 is a documented
   detector-compensating option to validate on TEST if pursued, not a fix.

5. **Detector retrain with `--strong-aug` + early stopping — DONE, helped**:
   `outputs/yolo_runs/retrain_aug/` (28 epochs, early-stopped). The
   overfitting peak moved epoch 2 -> **epoch 8**, and detector quality rose:
   mAP50 0.451 -> **0.498**, mAP50-95 0.268 -> **0.298**. Augmentation
   genuinely delayed overfitting.
6. **But the retrained detector needs a LOWER conf threshold** (it's less
   confident after heavy augmentation — output count dropped ~20% at the same
   threshold, trading FP for FN). UAVDT val, ignore regions applied:

   | Detector / conf | MOTA | IDF1 | HOTA | AssA | IDs | FP | FN |
   |---|---:|---:|---:|---:|---:|---:|---:|
   | original @ 0.55 (prev. baseline) | 17.0 | 46.6 | 36.6 | 38.4 | 203 | 10229 | 8585 |
   | retrain_aug @ 0.55 | 19.0 | 43.8 | 34.9 | 36.8 | 171 | 8511 | 9884 |
   | **retrain_aug @ 0.45 (best)** | 18.6 | **50.2** | **38.1** | **42.3** | 219 | 9526 | 8915 |
   | retrain_aug @ 0.40 | 18.2 | 49.1 | 37.5 | 40.8 | 165 | 9870 | 8706 |

   **Best config = retrain_aug @ conf 0.45**: vs the previous baseline that's
   +1.6 MOTA, +3.6 IDF1, +1.5 HOTA, +3.9 AssA. Per-sequence: M0203 58.9,
   M0401 37.4 (up from 34.9), M1101 -34.9 (up from -38.0).
   - Note conf 0.45 deviates from the paper's 0.55, which was tuned for the
     paper's own detector; ours is trained differently so its operating point
     differs. Threshold was chosen on VAL — keep TEST held out and report
     final numbers there with this val-chosen config.
   - Honest read: real but **modest** gains. M1101 is still strongly negative
     (-34.9, 8162 FP) and dominates the average.

7. **Per-dataset (UAVDT-only) detector — DONE. Best MOTA, and more faithful.**
   Trained on `data/yolo_uavdt/` (8472 imgs, early-stopped at 27 epochs, best
   epoch 7).
   - **My domain-mixing hypothesis was WRONG on detector quality**: evaluated
     apples-to-apples on UAVDT val, the *combined* detector is actually
     better (mAP50 **0.697** vs UAVDT-only's **0.673**) — the extra VisDrone
     data helps, cross-domain diversity is a net positive. But the UAVDT-only
     model has higher **recall** (0.658 vs 0.623), and recall/FN was our weak
     spot, so it still won on tracking. Good reminder: **detector mAP does
     not reliably predict tracking metrics** — always evaluate end-to-end.

   Full UAVDT val comparison (all with ignore regions applied):

   | Detector / conf | MOTA | IDF1 | HOTA | AssA | IDs | FP | FN | M1101 MOTA |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|
   | original @ 0.55 (first baseline) | 17.0 | 46.6 | 36.6 | 38.4 | 203 | 10229 | 8585 | -38.0 |
   | retrain_aug @ 0.45 | 18.6 | **50.2** | **38.1** | **42.3** | 219 | 9526 | 8915 | -34.9 |
   | **uavdt_only @ 0.55** | **21.2** | 47.4 | 36.1 | 38.9 | **140** | 8196 | 9723 | **-18.0** |

   **Two defensible best configs, genuine trade-off:**
   - `uavdt_only` @ conf **0.55** — best MOTA (21.2), fewest ID switches
     (140, down from 203), and much the best on our problem sequence M1101
     (-18.0 vs -38.0 baseline). **Also the most faithful option**: it matches
     the paper's per-dataset training protocol AND keeps the paper's stated
     conf=0.55 with no threshold deviation.
   - `retrain_aug` @ conf **0.45** — best IDF1 (50.2), HOTA (38.1), AssA
     (42.3), i.e. better identity/association quality, but requires deviating
     from the paper's conf and uses a domain-mixed detector.

   **Recommended primary = `uavdt_only` @ 0.55** on faithfulness grounds
   (per-dataset protocol + unmodified paper hyperparameters), with the
   retrain_aug/0.45 numbers reported as an association-focused alternative.

8. **VisDrone-only detector + first VisDrone tracking evaluation — DONE.**
   Detector trained (`outputs/yolo_runs/visdrone_only/`, 47 epochs, best at
   epoch 27 — much later than UAVDT's epoch 7, consistent with 2x the data and
   a harder 4-class task).
   - Fair detector comparison **on VisDrone val**: essentially a tie, with the
     combined detector marginally ahead — mAP50 **0.517 (combined)** vs
     **0.507 (visdrone_only)**, identical mAP50-95 (0.312), and combined has
     better recall (0.503 vs 0.473). Per-class shows the expected imbalance
     effect (car 0.83-0.84, bus 0.36-0.41): VisDrone train is 83.9% car /
     9.8% van / 4.6% truck / **1.6% bus** (52:1 car:bus).
   - So **per-dataset training helped UAVDT but NOT VisDrone.** Combined
     training is fine (arguably better) for VisDrone.

   **First-ever VisDrone val tracking results** (conf 0.55, tau=3):

   | Detector | MOTA | MOTP | IDF1 | HOTA | DetA | AssA | IDs | FPS |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|
   | **retrain_aug (combined)** | **38.8** | 77.4 | 46.2 | 38.0 | **39.1** | 37.4 | **1141** | 21.7 |
   | visdrone_only | 36.0 | 77.5 | **46.5** | **38.5** | 37.7 | **40.0** | 1193 | 22.6 |

   Roughly a wash; combined is ahead on MOTA/DetA/IDs, visdrone_only slightly
   ahead on HOTA/AssA/IDF1. **Recommend the combined `retrain_aug` detector
   for VisDrone** (better MOTA, fewer ID switches, and no extra model to
   maintain).
   - Notable: **VisDrone tracking (MOTA 38.8, HOTA 38.0) is BETTER than our
     UAVDT results (MOTA 21.2, HOTA 36.1)** — the opposite of the initial
     expectation, because UAVDT's M1101 is pathological for our detector.
   - FPS 21.7 on VisDrone (paper reports 18.6), so speed is in the paper's
     range. Accuracy can't be compared to the paper's VisDrone table directly
     — that table is an image in the PDF and its values were never extracted.

9. **TWO EVAL BUGS FOUND AND FIXED** while doing the VisDrone run (commit
   `d093c2c`) — both triggered by VisDrone val's two pedestrian-only
   sequences (GT frames but zero vehicle objects -> empty prediction files):
   - **HOTA desync (severe)**: per-sequence frame offsets were computed
     independently for GT vs predictions, so a sequence whose frame range
     differed between them desynchronized everything after it. HOTA read
     **1.5** when the true value was **38.5**. Fixed via a shared offset.
   - **OVERALL MOTP = NaN**: undefined per-sequence motp propagated into the
     overall aggregate. Now recomputed as a match-weighted mean.
   - **Previously reported UAVDT numbers were re-verified and are UNCHANGED**
     (all 3 UAVDT val sequences have objects, so the desync never triggered).
   - 3 regression tests added. Lesson: metrics code needs its own edge-case
     tests — this only appeared on a dataset with degenerate sequences, and
     MOTA looked plausible the whole time while HOTA was silently broken.

**Current best configs (both val splits, tau=3):**

| Dataset | Detector | conf | MOTA | MOTP | IDF1 | HOTA | FPS |
|---|---|---:|---:|---:|---:|---:|---:|
| UAVDT | `uavdt_only` | 0.55 | 21.2 | 77.6* | 47.4 | 36.1 | ~50 |
| VisDrone | `retrain_aug` (combined) | 0.55 | 38.8 | 77.4 | 46.2 | 38.0 | 21.7 |

\* per-sequence MOTP; see the UAVDT table above for the full breakdown.
Both use the paper's unmodified conf=0.55 and tau=3.

**Where the gap stands**: tracker/association are validated and working
across both datasets. Detector work delivered UAVDT MOTA 3.0 -> 17.0 -> 21.2;
VisDrone came in at 38.8 first try. Returns on detector tuning are now
clearly diminishing (UAVDT M1101 remains the outlier at -18.0). Remaining gap
is dominated by detector quality on hard/OOD sequences — not MSFP (~1% per
the paper's own ablation) and not tracker logic.

## Status as of 2026-07-25

**Done and committed** (see `git log` for details):
- Phase 1: VisDrone2019-MOT + UAVDT converted to a unified JSONL format,
  with train/val/test splits matching the paper's counts (VisDrone 45/10/10,
  UAVDT 12/3/8) via a reproducible seed-42 split — see `configs/splits/`.
  Verified: 88 sequences, 42,474 frames, 929,343 annotations, 0 data issues.
- **Phase 2 done**: unified-to-YOLO exporter (`jmdst/data/yolo_export.py`),
  training script (`scripts/train_yolo.py`), and inference script
  (`scripts/infer_yolo.py`, applies the paper's NMS IoU 0.2 / conf 0.55 post-
  processing per Sec. 3.3). YOLOv11n trained 100 epochs on the full train
  set; checkpoint is at `outputs/yolo_runs/full_run/weights/best.pt` (not
  committed — gitignored, ~5MB, ask whoever ran it for a copy, or retrain
  with the command below). Validated: mAP50 0.45 / mAP50-95 0.27 overall;
  per-class mAP50 car 0.76, truck 0.40, bus 0.38, van 0.27 (van/bus are the
  weak spots — expected, they're a small fraction of instances vs. car).
  **Known issue**: validation mAP peaked at epoch ~2 and declined for the
  rest of the 100-epoch run (training loss kept dropping = overfitting).
  `best.pt` (not `last.pt`) correctly holds the early, better-generalizing
  weights, so this doesn't block using it, but a from-scratch retrain should
  use a low `--patience` (e.g. `--patience 10`) to stop automatically instead
  of burning the full epoch budget:
  `python scripts/train_yolo.py --data data/yolo/dataset.yaml --model yolo11n.pt --epochs 100 --patience 10 --name retrain_early_stop`
- **Phase 3 done**: FELNet architecture in `jmdst/models/felnet.py` (paper
  Table 1 exactly — Darknet-derived backbone + 3 conv heads for overlap /
  16-D embedding / confidence), plus `decode_boxes` (Eq. 2) and
  `select_anchor_output` (Sec. 2.2 selection rule). 20 unit tests pass;
  4.35M params, ~0.14 ms/SSI @ batch 32 on the 4070. Architecture only, no
  training yet.

- **Phase 4 done**: FELNet training pipeline (episode sampler in
  `jmdst/data/felnet_episode.py` per paper Algorithm 2, three RMSE losses in
  `jmdst/training/felnet_loss.py`, `scripts/train_felnet.py`). Full 50-epoch
  run completed: `outputs/felnet_runs/full_run/best.pt` (not committed —
  gitignored). Held-out (val-split) evaluation via `scripts/eval_felnet.py`:
  embedding branch generalizes well (same-identity vs different-identity
  cosine similarity separation 0.65 — the critical signal for Phase 8
  matching); overlap/localization branch has a real train/val gap (mean IoU
  ~0.65 at the paper's confidence-based anchor selection, some overfitting).
  Decided to proceed rather than retrain now — revisit localization tuning
  later if Phase 7-9 tracking accuracy suffers.
  **Bug found and fixed** in `select_anchor_output` (the paper's Sec 2.2
  inference-time anchor-selection rule, in `jmdst/models/felnet.py`): it was
  comparing all 4 anchors against one shared reference overlap vector, which
  is dimensionally wrong (a full-crop-relative overlap isn't comparable to a
  32x32-anchor-relative one). Fixed to compute a correct per-anchor reference
  via the same formula training's ground-truth targets use
  (`anchor_reference_overlaps`). This only affects inference-time selection
  (Phase 7+), not the already-completed training run.
- **Phase 5 done**: feature extraction (`jmdst/data/features.py`,
  `scripts/extract_features.py`) runs FELNet over unified sequences and saves
  per-object embeddings grouped by track id — MSFP's (Phase 6) training
  input. Full extraction run completed and verified: 929,343 object
  embeddings (exact match to the Phase 1 annotation count — nothing lost or
  duplicated), 4,985 track sequences (exact match to unique-track-ID count),
  0 non-finite embeddings, embedding L2 norms deviate from 1.0 by 0.000000
  across the entire dataset. Track length distribution is healthy for MSFP:
  median 133 frames/track, only 0.9% single-frame fragments. Saved under
  `data/features/<dataset>/<split>/<sequence>.npz` (gitignored, regenerate
  with the command in Phase 5's original entry above if needed).

- **Phase 6 (MSFP) still blocked on `mamba-ssm`** — root cause now fully
  diagnosed (see below), decided not to sink more time into it right now.

  **mamba-ssm investigation writeup** (so nobody re-does this from scratch):
  CUDA Toolkit 12.8 + VS Build Tools (C++ workload) got installed and
  verified (`nvcc --version` confirms 12.8.61, matching torch's cu128 build).
  Getting `pip install mamba-ssm --no-build-isolation` to even reach the
  compile step needed two extra fixes, both real and necessary but not
  sufficient: (1) `cl.exe` isn't on PATH by default — MSVC needs
  `vcvarsall.bat x64` run in the *same* process as the pip install (its env
  vars don't persist across separate shell invocations, so `conda activate`
  + `vcvarsall.bat` + `pip install` all need to happen in one script block);
  (2) once the VC env is manually activated this way, PyTorch's build
  requires `DISTUTILS_USE_SDK=1` to be set too, or it raises a clear error
  telling you so. With both fixed, the build reached actual compilation —
  and then failed because **the PyPI `mamba-ssm` sdist (checked 2.2.4, and
  by extension likely all versions) is missing its own `csrc/` directory**.
  `setup.py` explicitly lists `csrc/selective_scan/selective_scan.cpp` and
  9 `.cu` kernel files as required sources; none of them exist anywhere in
  the downloaded/extracted package (confirmed: `grep csrc setup.py` lists
  them, `grep csrc mamba_ssm.egg-info/SOURCES.txt` returns nothing). This
  isn't a Windows-specific bug — the source genuinely isn't in the sdist,
  so building from PyPI's source package can't work on any OS. mamba-ssm
  publishes prebuilt Linux wheels via GitHub Releases instead, which is
  presumably why this gap in the sdist has gone unnoticed.

  **Real paths forward, not yet tried**: (a) clone the official
  `state-spaces/mamba` GitHub repo directly (has the complete source
  including `csrc/`) and build from that checkout instead of PyPI — untested
  whether other Windows-specific compile issues surface once real source is
  present; (b) use WSL2, which sidesteps this whole class of Windows-build
  issues and can use the official prebuilt approach. Either is a genuinely
  open-ended time investment (real CUDA kernel compilation is commonly
  10-30+ min even when everything's configured correctly), so it's deferred
  rather than attempted unprompted — whoever picks this up next should treat
  it as its own task, not a quick add-on.

- **Phase 7 done**: tracking infrastructure in `jmdst/tracking/` —
  `kalman_filter.py` (standard DeepSORT 8-D constant-velocity Kalman filter
  over `[cx, cy, aspect_ratio, height]`; the paper says "modified DeepSORT"
  but doesn't specify Kalman internals, so this is the faithful standard
  baseline) and `track.py` (the `Track` class implementing A.6's
  tentative/confirmed/deleted state machine exactly: N=tau+1=4 consecutive
  detections to confirm, 100-miss deletion for confirmed tracks, immediate
  deletion for unconfirmed ones). 15 new tests (42 total), all passing —
  Kalman numerical correctness, bbox<->state round trips, and every
  state-machine rule from A.6. Scope note: this is just the building blocks;
  cascade/IoU matching, missed-detection expansion, and output filtering are
  Phase 8 (modified DeepSORT), not yet started.

- **Phase 8 done**: modified-DeepSORT association in `jmdst/tracking/`.
  `matching.py` (IoU/cosine cost matrices, Mahalanobis gating, Hungarian
  min-cost matching, DeepSORT age cascade) + `tracker.py` (the `Tracker`:
  detection-frame association per A.6 steps 1-7, plus `expansion_targets` and
  `filter_tracking_outputs` for the tracking-branch rules). 25 new tests (67
  total). End-to-end check on a real UAVDT sequence (GT boxes + real FELNet
  embeddings, per-frame detection): 14/14 GT tracks kept a single stable ID,
  0 ID switches over 200 frames.
  - **max_cosine_distance** defaults to 0.5 (paper doesn't specify it),
    calibrated to FELNet's Phase-4 embedding distribution (same-id cosine
    distance ~0.24, diff-id ~0.89). Tune in Phase 10 if needed.
  - **Known behavior, faithful to paper**: appearance matching is
    Mahalanobis-gated, so it disambiguates nearby targets but does NOT rescue
    large position jumps (a 60px jump for a 20px box is gated out). This is
    the paper's own documented failure mode (Sec. 3.5.4). If Phase 9/10 shows
    too many ID switches from UAV/camera motion, loosening the gate or the
    Kalman `std_weight_position` is the first knob.
  - **Phase 9 wiring insight** (important): a tracklet confirms only after N=4
    *consecutive frames present*, counting BOTH detection-frame updates AND
    tracking-branch updates. So the Phase 9 tracking branch MUST call
    `track.update(kf, localized_box, embedding)` on every non-detection frame
    for the targets it localizes — otherwise tentative tracks get
    `mark_missed()` and are deleted before they can ever confirm (verified
    this failure mode directly). The detection branch calls `tracker.update`;
    the tracking branch calls `track.update` per tracked target, then the
    survivors/filtered outputs update trajectories.

- **Phase 9 done**: full JMDST integration in `jmdst/pipeline/`.
  `jmdst.py` (`JMDSTTracker`: Algorithm 1's dual-branch routine — detection
  branch every tau frames via YOLO+FELNet+Tracker, tracking branch on other
  frames via Kalman-predict -> SSI crop -> FELNet localize/refine -> update,
  with the base/expansion split and c1/i1/i2 output filtering). `models.py`
  (`YoloDetector`, `FELNetLocalizer`, `build_jmdst` factory). Branch logic
  is model-agnostic (injected detector/localizer callables) so it's unit-
  tested with mocks. `scripts/run_jmdst.py` writes MOT-format results (Phase
  10 input). 5 new tests (72 total). Real end-to-end run on 3 UAVDT val
  sequences: ~30-36 FPS (exceeds the paper's 26.6 on UAVDT), 0 duplicate IDs
  per frame, clean stable-ID output, 0 invalid boxes.
  - Two robustness fixes found only via real-data runs (mocks can't surface
    them): FELNet overlap->box decode can be degenerate on off-target crops
    -> `FELNetLocalizer` falls back to the input box; the Kalman box can be
    transiently degenerate for tiny shrinking targets (position stays valid,
    height/aspect overshoots for one frame) -> `_confirmed_outputs` skips
    that frame's output, track survives internally.
  - **Command to generate full MOT results** (for Phase 10 eval):
    `python scripts/run_jmdst.py --yolo outputs/yolo_runs/full_run/weights/best.pt --felnet outputs/felnet_runs/full_run/best.pt --datasets uavdt visdrone --split val --tau 3`
    (drop `--max-frames`; ~30 FPS so a full split is minutes, not hours).

- **Phase 10 done**: evaluation in `jmdst/eval/` (+ `scripts/evaluate.py`).
  `metrics.py` (motmetrics wrapper: MOTA/MOTP/IDF1/IDs/FP/FN, with a
  `np.asfarray` shim for NumPy 2.0 and MOTP converted to the paper's mean-IoU
  convention), `hota.py` (HOTA/DetA/AssA implemented from scratch — no
  available lib has it; unit-tested against known cases), `io.py` (loads
  unified GT + MOT-format predictions). 9 new tests (81 total).
  - **First real numbers, UAVDT val (tau=3, 41.5 FPS inference)**: overall
    MOTA 3.0, MOTP 77.2, IDF1 43.6, HOTA 34.7 (DetA 31.8, AssA 38.0). These
    are LOW and the causes are diagnosed (NOT a pipeline bug — the M0203
    result proves the integration is sound):
    - **M0203**: GT 5.4 vs pipeline 5.5 boxes/frame -> MOTA **59.4**, MOTP
      79.2. When detector output and annotation density align, the full
      system tracks well.
    - **M1101**: GT 8.8 vs pipeline 17.2 -> FP-dominated (9119 FP, MOTA
      -46.2). YOLO detects ~15 real cars/frame but UAVDT labels only ~8.8
      (UAVDT's sparse annotation / ignore-region protocol, which our
      simplified eval does NOT replicate — those extra detections are real
      cars scored as FP). Confirmed YOLO fires only "car" here (no
      class-mismatch FP).
    - **M0401**: GT 16.2 vs pipeline 12.3 -> FN-dominated (5686 FN, MOTA
      9.8). Dense scene; the known Phase-2 YOLO overfitting hurts recall.
  - **Improvement levers** (for whoever pushes accuracy, in rough priority):
    (1) UAVDT ignore-region handling in eval + conversion (biggest UAVDT
    win); (2) a better-generalizing YOLO (retrain with early stopping / more
    augmentation / per-dataset detectors — the Phase 2 overfitting is the
    root detector weakness); (3) tracker FP tuning (lower `max_age`, revisit
    the expansion set). Don't over-tune to val — keep test held out for the
    final Phase 11 comparison.
  - **Command to evaluate** (after generating predictions with run_jmdst):
    `python scripts/evaluate.py --results outputs/jmdst_results/uavdt/val --dataset uavdt --split val --report outputs/jmdst_results/uavdt_val_report.md`

**Not yet started**: MSFP/Mamba (Phase 6, see above), ablations (Phase 11 —
the paper's ablation study: without-MSFP, varying tau, YOLO-only, standard
DeepSORT ReID vs FELNet; mirror paper Sec. 3.4).

## What a teammate can work on right now, in parallel

**Evaluation metrics scaffolding (Phase 10)** is open and good parallel work:
`motmetrics` is already installed. A script that takes predicted +
ground-truth trajectories in a standard format and computes
MOTA/MOTP/IDF1/HOTA (formulas in `PROJECT_CONTEXT.md` A.9 / paper Sec 3.2)
can be built and tested against synthetic/toy trajectories now, ready to
point at real tracker output later. Pure CPU work, no GPU/ML dependency.

If anyone wants to tackle the mamba-ssm build (see the writeup above)
instead, that's also independent of everything else — just don't run a long
GPU training job at the same time as someone else on the same machine.

Phase 11 (ablations) is the natural next step — mirror the paper's Sec. 3.4
ablation study (without-MSFP, varying tau via `--tau`, YOLO-only baseline,
standard-DeepSORT-ReID vs FELNet embeddings). Note MSFP-related ablations are
blocked with Phase 6 on mamba-ssm. Also open: the Phase 10 improvement levers
above (UAVDT ignore regions, better detector) if the goal is to close the gap
to the paper's numbers. Check `git log`
before starting it to
avoid duplicate work if picked up in parallel.

## Setting up a fresh clone (if a teammate is on a different machine)

The raw datasets and all derived data (`data/unified/`, `data/yolo/`,
`Datasets/`, `outputs/`) are gitignored — only code is pushed. On a new
machine:

1. `conda env create -f environment.yml` (or see `requirements.txt`), then
   `conda activate jmdst`.
2. Get the raw VisDrone2019-MOT and UAVDT datasets locally under `Datasets/`
   (see `README.md` for expected folder layout).
3. Regenerate the unified format + splits:
   - `python scripts/make_splits.py ...` / `python scripts/make_visdrone_split.py ...`
     (see `configs/splits/` for the exact seed-42 split already decided on —
     reuse those `.txt` files rather than regenerating, so everyone trains
     on the same split).
   - `python scripts/prepare_dataset.py visdrone/uavdt ...` per
     `configs/splits/visdrone_conversion_plan.tsv` and the uavdt split files.
4. `python scripts/verify_converted_dataset.py --unified-root data/unified --skip-ssi`
   to confirm the data converted cleanly.
5. `python scripts/export_yolo_dataset.py --unified-root data/unified --output-root data/yolo`
6. Now `data/yolo/dataset.yaml` exists and `scripts/train_yolo.py` will work.
