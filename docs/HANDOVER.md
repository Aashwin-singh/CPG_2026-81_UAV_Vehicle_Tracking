# Handover: continue this project in a new chat

Written 2026-11-16. Paste this whole file as the first message of a new
Claude session opened in `C:\ML project\UAV_Draft_2`. It is self-contained:
it says what the project is, the rules to work by, exactly where everything
stands, and what to do next. Details behind every number are in
`project_log.md` (newest entry first).

---

## Update, 2026-12-04 (READ THIS FIRST; it supersedes the older sections)

Final evaluation is **5 December 2026**. The work now is finishing the
capstone report, slides, poster and video. No new experiments.

**System frozen and tested.** The configuration in section 5.1 below was
frozen. Its single run on the official test sets (30 Nov, output in
`outputs/official/test_final/`, recorded in `project_log.md`):

| Official test | MOTA | IDF1 | HOTA | IDs | FPS |
|---|---:|---:|---:|---:|---:|
| UAVDT test (20 videos) | 51.4 | 72.5 | 55.3 | 169 | 52.8 |
| VisDrone test-dev, 4 vehicle classes (17 videos) | 49.0 | 65.3 | 51.2 | 258 | 36.2 |

UAVDT is second among published trackers compared (AMOT, AAAI 2026, 55.1 /
74.7 is ahead; MM-Tracker 51.4 / 68.9 equal MOTA, lower IDF1). VisDrone is
numerically above AMOT (46.0 / 61.4) but not comparable: theirs is five
classes with pedestrians. UAVDT test is far below validation (77.4) partly
because the test ground truth leaves many visible vehicles unlabelled (report
Fig. 18, video M1101). The overnight run of 16-17 Nov (agnostic NMS, masked
detector, CMC width) was analysed but **not adopted**; see the log.

**Capstone report** (`capstone_report/`, compile locally with MiKTeX:
pdflatex, bibtex, pdflatex x2; about 84 pages; no red TO FILL left).
Changes made with the professor in this period:
* Layout: left-aligned headings, chapter numbers in headings, ragged-right
  table columns, float placement, fewer headings (empty or duplicate ones
  merged; "Related Work" merged into "Literature Survey"; SRS sub-sub-sections
  turned into bold run-in paragraphs; chapter 5 flattened).
* No word "assumption" anywhere (Section 1.5 is "Operating Conditions and
  Constraints").
* **Present tense throughout** ("the project implements", never "implemented").
  Keep it that way in any new text.
* Every equation has a citation next to it.
* **Objectives:** exactly the professor's four, verbatim, in Section 1.7. Do
  not reword them. Table 26 (validation of objectives) follows them; objective
  4 status is "Met; paper in progress".
* CPG number format: **CPG 2026-81** (`\CPGNo` in `main.tex`).
* Programme line stays "BE Third Year -- BE CoE/CSE" (user's decision).
* SDG and WP mapping are **not** in the report; their printouts come from the
  college portal. The texts written for them are kept at the end of `Meet.md`.
* Appendix B holds pages 1-3 of the Turnitin report
  (`figures/plagiarism_summary.pdf`; 13% overall similarity). The Turnitin
  run was on the 1 Dec version of the report.
* New references: STCMOT, AMOT, RFC 768, RFC 791.

**Other files:** `Meet.md` (briefing for meetings, results to quote, likely
questions, the four-day plan, SDG/WP texts). The research paper is postponed
("we will write it later"); the old draft `report/` is deleted from the tree
but recoverable with `git checkout 355017f -- report`.

**Still open:** update the slides (`presentation/`) and poster (`poster/`)
with the test results and the professor's four objectives (check poster size:
guidelines say A3 landscape, file is A1); record the video (guideline points
in `Meet.md`); attach the portal's SDG/WP mapping printout to the printed
report; rehearsal and backups; push to GitHub only when the user says so.

## Update, 2026-11-16 late evening

* **Committed:** `0bcaab9` and `355017f` on `async-detection` (local, not
  pushed). Section 4 below describes the state before these commits.
* The user now wants **better results than every published tracker** and
  authorised running commands overnight. Honest position: UAVDT looks
  promising (validation 77.4 MOTA / 85.7 IDF1 against the best published
  test figures 55.1 / 74.7, AMOT), VisDrone does not yet (34.7 / 58.5 on four
  classes against 46.0 / 61.4 on five). Nothing can be claimed before the
  single test run. Do not promise an outcome.
* **An overnight run was started at 22:41** (`outputs/official/overnight/`:
  `run_overnight.sh`, `log.txt`, `DONE` when finished). It measures NMS,
  confirm-hits, camera-motion width and input 1280 on validation, trains a
  detector with ignore regions greyed out (`official_m_lowlr_960_masked`) and
  the five-class probe (`official5_m_lowlr_960`). If you are reading this
  after it finished and no later entry in `project_log.md` analyses it, that
  analysis is the first thing to do.
* Speed (machine not fully quiet): 45.7 FPS on UAVDT, 15.5 on the VisDrone
  validation videos, where it falls with the frame size (8.9 FPS on the 4K
  video, 42 to 55 on 1344 x 756).
* New options: `--agnostic-nms`, `--confirm-hits`, `--cmc-max-width`,
  `export_yolo_dataset.py --mask-ignore-splits train`. 349 tests.
* The newest entry of `project_log.md` has the table of published results and
  the list of where VisDrone MOTA is lost.

## 0. Instructions to the assistant reading this

1. Read this file fully before doing anything. Then skim the five newest
   entries of `project_log.md` and `docs/WORKPLAN.md`.
2. Do not re-derive what is recorded here. Do not re-run finished
   experiments. Do not touch the official **test** splits unless the user
   says to do the single final test run.
3. Follow the working rules in section 2 exactly.
4. Start with section 11 ("What to do next").

---

## 1. The project in one paragraph

A capstone project: **our own UAV multi-vehicle tracking system, built on
the JMDST framework** (J. She, Y. Liu, R. Zhou, N. Qi, "Joint multi-target
detection and single-target tracking framework for vehicles tracking based
on UAV", *Aerospace Science and Technology* 171 (2026) 111625). A YOLOv11m
detector runs on every third frame; on the frames in between, tracks are
carried by a Kalman filter and a small crop network (FELNet) only checks
that the target is still there. Around the tracker there is an evaluation
tool set (official UAVDT and VisDrone scoring) and a simulation of deploying
the tracker on a UAV with the detector on a ground station over a lossy
radio link (forward error correction, asynchronous detection).

* **Never call it "a reproduction".** It is our own system built on that
  framework. Always keep the citation. Never commit the paper PDF.
* Repo: `C:\ML project\UAV_Draft_2`, GitHub `Aashwin-singh/UAV_Draft_2_jmdst`.
* College: Thapar Institute of Engineering and Technology (TIET), Patiala,
  CSE department, course UCS794 Capstone Project.
* Team of five. The user did all the work; the other four start from zero
  understanding and must be able to explain everything. The user is new to
  ML projects.
* **Final evaluation: 2026-12-05.** The user wants the work finished around
  2026-11-25 because of exams. The mentor asked (2026-11-12) to keep
  developing the system and write the paper at the same time.

## 2. Working rules (the user's standing instructions)

* The user runs **cmd.exe inside VS Code**. Give **one-line, cmd-compatible
  commands**, each in its own code block. Never prefix with `conda activate`.
* **Long jobs (training, sweeps over about 15 minutes) are given to the user
  as commands**; the user runs them, usually overnight (the laptop is free
  most nights), and comes back with "done". Smoke-test a command before
  handing it over.
* **One change at a time. Measure every change. Tune on validation data
  only. A test split is used once per frozen configuration.**
* **Ask before committing. Never merge or push without explicit approval.**
* **Do not commit the study pack** (`docs/study/`); the user hands it to the
  team separately.
* Timing (FPS) may only be measured on an idle machine on mains power.
* Explain each step in plain words; the user is learning. Lead with the
  result, then the detail.
* Writing style for report, slides and poster: plain, natural prose. The
  user runs Grammarly afterwards. Citations are the plagiarism protection.
  No AI-assistance declaration is to be added.
* Report honestly: state what was not run, not verified or not compiled.
* The user's email address is private; never send it anywhere.

## 3. Environment and tooling facts (they cost time when forgotten)

* Python: `C:\Users\ACER\miniconda3\envs\jmdst\python.exe` (Python 3.11,
  PyTorch 2.11 + CUDA, Ultralytics 8.4, NumPy 2.4). The user's terminal has
  the environment active, so commands for the user start with `python`.
* GPU: RTX 4070 Laptop, **8 GB**. YOLOv11m trains at batch 8 for input 640
  and **batch 4 for input 960**.
* Tests: `python -m unittest discover -s tests` (**339 pass**; pytest is not
  installed; `-m unittest tests.x` does not work, use discover). One
  timing-sensitive test failed once while a GPU job was running and passed
  when re-run.
* **No LaTeX and no LibreOffice on the laptop.** Reports are checked
  statically and compiled on Overleaf. PowerPoint is installed (render and
  export through COM; check `Get-Process POWERPNT` before `Quit`).
* **PDFs:** the Read tool works on a PDF only **without** the `pages`
  argument (page rendering is not installed).
* **Bash heredocs break on apostrophes** in this tool. For any script that
  contains an apostrophe, write the script to a file with the Write tool and
  run the file.
* Zip files: build with Python `zipfile` (PowerShell `Compress-Archive`
  writes backslash paths that Overleaf rejects).
* Before starting any GPU job, check `nvidia-smi`: the user may be training.
* `third_party/TrackEval` is a local clone (gitignored), used only by
  `scripts/crosscheck_trackeval.py`.

## 4. Git state

* Branch `async-detection`. Last commit **`c9a4827`** ("Improve the
  demonstration..."), local only. Origin has the branch at `1161088`.
  `main` is at `6ef5560`, untouched.
* **Everything since 2026-11-12 is uncommitted** (the user said "will commit
  later"): official splits, converter options, official scoring, class
  output, sweep and diagnosis tools, five-class root, all log and plan
  updates. About 25 modified files and these new ones:
  `configs/splits/official/`, `docs/WORKPLAN.md`, `docs/HANDOVER.md`,
  `jmdst/eval/visdrone_official.py`, `scripts/make_official_splits.py`,
  `scripts/score_uavdt_toolkit.py`, `scripts/crosscheck_trackeval.py`,
  `scripts/sweep_official_val.py`, `scripts/val_detector_by_dataset.py`,
  `scripts/diagnose_visdrone_errors.py`, `tests/test_official_splits.py`,
  `tests/test_official_eval_scripts.py`, `tests/test_track_class.py`,
  `tests/test_visdrone_official.py`, `tests/test_five_class_root.py`.
* Untracked on purpose so far: `docs/study/`, `report/`, `presentation/`,
  `poster/`, `capstone_report/`, the two `*_overleaf.zip` files. Ask the user
  which of these (other than the study pack) should be committed.
* A commit is overdue as a safety step. Offer it; do not do it unasked.

## 5. The system as it stands

### 5.1 Current configuration (Phase II, on the official data)

| Item | Value |
|---|---|
| Detector | `outputs/yolo_runs/official_m_lowlr_960/weights/best.pt` (YOLOv11m, trained at 960 on official train of both datasets, 4 classes: car, van, truck, bus; best at epoch 2) |
| FELNet | `outputs/felnet_runs/official_full_run/best.pt` (official train split) |
| Flags | `--conf 0.55 --imgsz 960 --no-appearance --nsa --cmc --byte --byte-low-conf 0.1 --tracking-update predict --write-class`, tau 3 |
| Data root | `--unified-root data/unified_official` |
| Scoring | `--protocol uavdt-official` or `--protocol visdrone-official`, always with `--hota-matching trackeval` |

**Not frozen yet. The official test sets have not been run.**

### 5.2 Fallback: the frozen Phase I system (2026-11-09 / 11)

Detector `outputs/yolo_runs/retrain_aug_m_lowlr/weights/best.pt`, FELNet
`outputs/felnet_runs/full_run/best.pt`, same flags without `--imgsz 960` and
`--write-class`, data root `data/unified` (the default). Held-out test on
our own split: HOTA 61.4 UAVDT / 54.7 VisDrone, MOTA 66.8 / 51.5, IDF1 80.3 /
68.3, IDs 42 / 59, FPS 66.1 / 33.5. That test split must not be run again
for this configuration. The user has a backup of this system; commit
`c9a4827` holds its demo.

### 5.3 What the six adopted changes are

YOLOv11m with a low learning rate (0.0025); matching by box overlap instead
of appearance; confidence-weighted (NSA) Kalman update on detection frames;
ECC camera-motion compensation; a ByteTrack-style second round for weak
detections (0.1 to 0.55); and, the main finding, **on tracking frames keep
the Kalman prediction as the box (`--tracking-update predict`) instead of
fusing FELNet's box (`felnet`, the base method)**.

## 6. Data

| Root | Content |
|---|---|
| `data/unified/` | Phase I: our seeded splits (VisDrone 45/10/10, UAVDT 12/3/8, car only on UAVDT). Its training part contains official test sequences. All results before 2026-11-12 |
| `data/unified_official/` | Phase II: official splits. VisDrone 56 / 7 / 17 (train / val / test-dev). UAVDT 25 / 5 / 20; UAVDT has no official validation set, five training sequences are held out (M0501 M0702 M1002 M1006 M1202). UAVDT ground truth is the official tracking file (`_gt.txt`, cars + trucks + buses, without about 35,000 partly out-of-view boxes). VisDrone ignore regions kept. 130 sequences, 1,522,689 boxes |
| `data/unified5/` | Five classes (pedestrian = class 4), train and validation only. For the pedestrian probe. The tracker, FELNet and the VisDrone scorer are **not** five-class yet |
| `data/yolo_official/` | Detector training set, 45,375 train / 5,815 val images, no test split |
| `data/yolo_official_visdrone/`, `data/yolo_official_uavdt/` | Single-dataset training sets (tried, not better) |
| `data/yolo_official5/` | Five-class training set (probe) |

Split lists: `configs/splits/official/`. Raw data: `Datasets/` (gitignored).

**VisDrone validation has one outlier:** `uav0000268_05773_v` is the only 4K
video in the whole dataset (none in train or test) and holds 27% of the
validation vehicles. Working rule agreed with the user: report VisDrone
validation both ways (all 7 videos, and the 6 that are not 4K); where they
disagree, the six-video number decides a setting. `sweep_official_val.py`
prints both.

## 7. Tools added since 2026-11-12

| Script | Use |
|---|---|
| `scripts/make_official_splits.py` | Writes the official split lists |
| `scripts/prepare_dataset.py` | New options: `uavdt --gt-source mot --all-vehicle-classes`, `visdrone --keep-ignore-regions`, `visdrone --with-pedestrians` |
| `scripts/evaluate.py` | New: `--protocol uavdt-official` or `--protocol visdrone-official`, `--hota-matching trackeval`, `--classes`; VisDrone report has per-class and per-video tables |
| `scripts/run_jmdst.py` | New: `--write-class` (class of each track in the eighth field; boxes and identities unchanged) |
| `scripts/sweep_official_val.py` | Sweeps and ablations on official **validation** data: `--conf`, `--byte-low-conf`, `--imgsz`, `--tau`, `--tracking-update`, `--appearance off on`, `--drop nsa cmc byte`, `--label`; reuses cached results in `--out` |
| `capstone_report/` | The college-format report (see section 11.3) |
| `scripts/val_detector_by_dataset.py` | Detector quality per dataset, per class and class-agnostic (`--export-root`, `--imgsz`) |
| `scripts/diagnose_visdrone_errors.py` | Where VisDrone misses and false positives come from |
| `scripts/score_uavdt_toolkit.py` | Our evaluator against the published UAVDT baseline table |
| `scripts/crosscheck_trackeval.py` | Our evaluator against TrackEval |

## 8. Results to date

### 8.1 Evaluator checks (2026-11-12)

* Reproduces 30 of 32 rows of the UAVDT paper's baseline table: MOTA and IDF1
  within 0.05, FP and FN identical in 18 rows and within 10 boxes otherwise
  (e.g. DeepSORT on Faster R-CNN: MOTA 40.7, IDF1 58.2, FP 44,868, FN
  155,290). The other two rows use shipped files that do not match the paper.
* Against TrackEval: MOTA, IDF1, FP, FN exact. Our old HOTA was 0.01 to 0.11
  low; `--hota-matching trackeval` agrees to three decimals. Phase I numbers
  keep the old matching; all Phase II numbers use `trackeval`.
* The VisDrone official scorer is a port of the MATLAB toolkit, covered by
  26 unit tests, **not validated against MATLAB** (no reference results
  exist, MATLAB not installed). Say so wherever it is used.

### 8.2 Phase II, official validation data (current configuration)

| | MOTA | IDF1 | HOTA | DetA | AssA | IDs | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| UAVDT (class not scored) | 77.4 | 85.7 | 66.0 | 62.4 | 69.8 | 45 | 6,176 | 14,809 |
| VisDrone, 4 classes per class, pooled | 34.7 | 58.5 | 48.3 | 35.7 | 65.8 | 45 | 6,288 | 19,883 |

VisDrone details: MOTA 46.6 on the six non-4K videos; per class MOTA car
40.3, van 14.7, truck 5.8, bus 23.1; with class ignored MOTA 47.6. Vans are
the weak class (25% reported as van, 31% as car).

### 8.3 Ablations on official validation data (`outputs/official/ablations_det960/`)

MOTA / IDF1 / HOTA (IDs).

| Configuration | UAVDT | VisDrone |
|---|---|---|
| Full system | 77.4 / 85.7 / 66.0 (45) | 34.7 / 58.5 / 48.3 (45) |
| tracking update `felnet` (base method) | 68.9 / 65.5 / 52.2 (465) | 21.7 / 47.3 / 40.5 (199) |
| tracking update `display` | 72.6 / 83.3 / 62.4 (101) | 29.8 / 56.0 / 45.4 (81) |
| appearance matching on | 77.0 / 81.0 / 62.9 (289) | 34.8 / 57.9 / 47.7 (72) |
| no NSA | 77.2 / 85.3 / 65.3 (50) | 33.2 / 57.8 / 47.4 (51) |
| no CMC | 77.6 / 85.6 / 65.8 (33) | 24.4 / 45.4 / 38.4 (219) |
| no BYTE | 73.2 / 81.4 / 62.5 (92) | 30.9 / 54.5 / 45.6 (57) |
| tau 1 | 77.7 / 83.4 / 65.2 (115) | 38.4 / 58.7 / 49.3 (76) |
| tau 2 | 78.0 / 85.0 / 65.9 (63) | 36.4 / 59.2 / 49.1 (46) |
| tau 4 | 76.6 / 85.1 / 65.3 (26) | 31.9 / 56.9 / 47.0 (40) |
| tau 6 | 74.7 / 84.0 / 64.2 (25) | 27.4 / 53.5 / 44.5 (26) |

Every Phase I finding repeats on the official data. The headline: predicted
box against FELNet box is +8.5 MOTA, +20.2 IDF1 on UAVDT and +13.0 MOTA on
VisDrone.

### 8.4 Detector findings

* Both official-data detector runs were best at epoch 1 or 2. Scored per
  dataset and class-agnostic, epoch 1 and epoch 21 are almost equal; what
  degrades is the class label. Hence `--patience 5` for detector runs.
* Input size: weights trained at 640 run at 960 gain on both datasets; 1280
  adds nothing; training at 960 is best overall (class-agnostic mAP50 0.727
  VisDrone, 0.913 UAVDT).
* Threshold: 0.55 is best (HOTA) on both datasets; lower thresholds add
  false positives without recovering misses.
* NMS IoU 0.2 (from the base paper) was checked and is not a cause of misses.

### 8.5 Deployment (Phase I networks, Phase I validation split, unchanged)

On time replies at 2% loss: 19% without protection, 100% with 10%
Reed-Solomon parity; HOTA 8.2 against 36.6. Waiting design at 100 ms one-way
delay: HOTA 0; asynchronous: 34.1 / 31.5. Full tables in
`RESULTS_SUMMARY.md` and in the report.

## 9. Tried and rejected (do not repeat)

Appearance matching (twice); re-balancing FELNet's loss; NSA on tracking
frames; affine camera model; choosing detection frames from on-board
signals; lower confidence threshold on official data; input 1280;
single-dataset detectors (VisDrone-only: tie, loses the bus class;
UAVDT-only: 2 MOTA worse); training the detector for many epochs.

## 10. Caveats that must stay honest in every deliverable

* Phase I splits are not the official ones; the comparison with the JMDST
  paper's table is indicative only.
* Phase II numbers so far are **validation**, not test.
* VisDrone numbers are for four vehicle classes; published VisDrone numbers
  are for five classes including pedestrians.
* The VisDrone scorer is not validated against the MATLAB toolkit.
* The "split beats on-board" deployment result compares the final tracker
  with an on-board run made with the August tracker; not like for like.
* Deployment is a simulation on one laptop; its results use Phase I
  networks; the class of a track is not carried over the simulated link.
* The Mamba-based feature predictor of the base paper is not implemented.
* Speed at input 960 has not been measured on an idle machine. The 66 / 33
  FPS figures belong to the Phase I system at 640.
* Known unfixed bug: `edge_node.py --source <video> --realtime --max-frames
  N` crashes (`demo_deployment.py` avoids it).

## 11. What to do next

### 11.1 Decision the user still owes (ask first)

Which path to the final evaluation (from `docs/WORKPLAN.md`):

| Path | What | Risk |
|---|---|---|
| A | Freeze the current system; measure speed; run the official test sets once | Low |
| B | Add pedestrians (five-class protocol) first | High, 6 to 7 days |
| C | Path A plus one or two accuracy experiments first | Medium |

The recommendation given to the user was **A unless a pedestrian probe is
clearly good**. The probe was prepared but the user did not run it. If it is
wanted, the command is (5.5 to 7 hours):

```
python scripts/train_yolo.py --data data/yolo_official5/dataset.yaml --model yolo11m.pt --epochs 150 --patience 5 --imgsz 960 --batch 4 --optimizer MuSGD --lr0 0.0025 --momentum 0.9 --warmup-bias-lr 0.0 --strong-aug --name official5_m_lowlr_960
```

and it is judged with:

```
python scripts/val_detector_by_dataset.py --weights outputs/yolo_runs/official5_m_lowlr_960/weights/best.pt --export-root data/yolo_official5 --imgsz 960 --batch 8
```

Given the date and the amount of deliverable work below, path A is the
realistic one. Say so plainly, and let the user decide.

### 11.2 If path A: freeze and test (once)

1. Speed on an idle machine (close Brave, WhatsApp, PredatorSense; mains
   power), validation split:

```
python scripts/run_jmdst.py --yolo outputs/yolo_runs/official_m_lowlr_960/weights/best.pt --felnet outputs/felnet_runs/official_full_run/best.pt --unified-root data/unified_official --datasets uavdt visdrone --split val --conf 0.55 --imgsz 960 --no-appearance --nsa --cmc --byte --byte-low-conf 0.1 --tracking-update predict --write-class --output-root outputs/official/fps_val
```

   FPS is in `outputs/official/fps_val/<dataset>/val/timing.json`.

2. With the user's explicit go-ahead, the single official test run:

```
python scripts/run_jmdst.py --yolo outputs/yolo_runs/official_m_lowlr_960/weights/best.pt --felnet outputs/felnet_runs/official_full_run/best.pt --unified-root data/unified_official --datasets uavdt visdrone --split test --conf 0.55 --imgsz 960 --no-appearance --nsa --cmc --byte --byte-low-conf 0.1 --tracking-update predict --write-class --output-root outputs/official/test_final
```

```
python scripts/evaluate.py --results outputs/official/test_final/uavdt/test --unified-root data/unified_official --dataset uavdt --split test --protocol uavdt-official --hota-matching trackeval --json outputs/official/test_final/uavdt_test.json --report outputs/official/test_final/uavdt_test.md
```

```
python scripts/evaluate.py --results outputs/official/test_final/visdrone/test --unified-root data/unified_official --dataset visdrone --split test --protocol visdrone-official --hota-matching trackeval --json outputs/official/test_final/visdrone_test.json --report outputs/official/test_final/visdrone_test.md
```

   Expect lower numbers than validation, especially on UAVDT: three quarters
   of the official UAVDT test boxes are smaller than 32 x 32 pixels.
   Published trackers report MOTA about 42 to 55 on UAVDT test and 36 to 46
   on VisDrone test-dev (five classes). Report whatever comes out.

3. Put the test numbers into `capstone_report/chapters/ch5_results.tex`
   (Table "Reference results on the official test sets", and the `\todo`
   there and in Section 5.1), the abstract and the conclusions; then into
   the slides and poster.

### 11.3 Deliverables (all needed by 2026-12-05)

| Deliverable | State | To do |
|---|---|---|
| **Capstone report (college format)** | `capstone_report/`, bundle `capstone_report_overleaf.zip`. Written 2026-11-16, not compiled | User uploads to Overleaf and sends back compile errors to fix. Fill the "Project and team details" block in `main.tex` and the 11 `\todo` items (listed in `capstone_report/README.md`). Verify `references.bib` (35 entries written from memory). Add test numbers. Plagiarism report |
| **Research paper (IEEE format)** | `report/`, bundle `report_overleaf.zip`. First draft of 2026-11-11, Phase I numbers only | Update to Phase II once the test run is done. Lower priority than the college report |
| **Slides** | `presentation/UAV_Tracking_Capstone.pptx`, 21 slides, generator `presentation/build_deck.js` | Redo to the college rules: 10 to 12 minutes, **fewer than 20 slides**, order: title (project, mentor, roll numbers and names), contents, background, scope and utility, objectives, literature survey (2), architecture block diagram, techniques and tools, snapshots, 4 flexible slides, key highlights, professional and technical learning, individual roles and learning outcomes. Update numbers to Phase II |
| **Poster** | `poster/UAV_Tracking_Poster_A1.pptx` (A1 portrait) | Redo: **A3 landscape**, banner top centre (title, names, department), numbered panels left to right, minimum font 18 pt, graphs not tables, little text |
| **Video** | Not made | Rules: student name, project name, university and title on screen for 10 seconds at the start; modules of the project; inputs; how to start, stop and troubleshoot; execution steps; final results |
| **Demonstration** | Works: `demo_package/final_demo.bat`, script `demo_package/DEMO_SCRIPT.md` | Uses Phase I weights. Decide whether to switch it to the Phase II detector (needs `--imgsz 960`); re-render fallback clips on an idle machine (menu option R) |
| **Team study pack** | `docs/study/` (8 files, Phase I numbers), not to be committed | Update file 4 (metrics and experiments) and the result tables for Phase II; add the official protocols |

The college's guideline files are in
`C:\Users\ACER\Desktop\Capstone\Final eval\Guidelines from college\`.

### 11.4 Smaller items, if time allows

* D1: repeat the on-board deployment baseline with the final tracker.
* D2: fix the `edge_node.py` clip crash.
* D3: rebuild the detection cache for the new detector and refresh the
  deployment tables.
* Accuracy candidates not yet tried: grey out ignore regions in detector
  training; input size chosen from the frame size for high-resolution
  video; faster re-acquisition of lost tracks.

## 12. College format, in short

**Report:** A4 portrait; margins 1.5 inch left, 1 inch top, bottom, right;
Times New Roman 12; line spacing 1.5; chapter names 16 bold, headings 14
bold; table content and captions 10; page number bottom centre; references
numbered in square brackets, single spaced, IEEE style. Seven chapters:
1 Introduction (overview with terminology, problem statement, goal,
solution; need analysis; at least five research gaps with references;
problem definition and scope; assumptions and constraints; standards;
objectives; methodology; outcomes and deliverables; novelty), 2 Requirement
Analysis (literature survey with a per-member table; SRS, numbered 2.3
because the template skips 2.2; cost; risk), 3 Methodology Adopted
(investigative technique: ours is Experimental, justified in paragraphs with
no table; proposed solution; work breakdown; tools), 4 Design
Specifications, 5 Implementation and Experimental Results (setup; data;
performance parameters; workflow; algorithms; deployment; screenshots;
testing process with plan, features, strategy, techniques, cases, results;
results with graphs and comparison with the state of the art; inferences;
validation of objectives), 6 Conclusions and Future Directions (conclusions;
environmental, economic and societal benefits; reflections; future work),
7 Project Metrics (challenges; relevant subjects; interdisciplinary
knowledge sharing; peer assessment matrix; roles and schedule; student
outcome mapping; brief analytical assessment). Then Appendix A references,
Appendix B plagiarism report, and an SDG mapping report.

## 13. Documents to read for detail

`project_log.md` (every measurement, newest first), `docs/WORKPLAN.md` (the
staged plan and its revisions), `ARCHITECTURE.md` (module map, data flow,
invariants that fail silently), `RESULTS_SUMMARY.md` (Phase I tables),
`docs/CONTINUATION.md` (the older continuation guide, 2026-11-09; this file
supersedes its status sections), `capstone_report/README.md`,
`demo_package/DEMO_SCRIPT.md`, `handover/MENTOR_BRIEF.md`.

## 14. A good first reply in the new session

Confirm in two or three lines that the handover was read, then ask the user
the one open decision (path A, B or C in section 11.1) and whether to commit
the uncommitted work. Do not start any training, sweep or test run before
that answer.
