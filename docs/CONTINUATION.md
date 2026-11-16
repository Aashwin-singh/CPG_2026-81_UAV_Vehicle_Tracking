# Continuation guide: picking up this project in a new chat

> **Newer handover: `docs/HANDOVER.md` (2026-11-16).** Read that first; it
> supersedes the status sections of this guide (git state, shipping
> configuration, next task). The rules and the document map here still hold.

Written 2026-11-09 at the end of a long working session, so that a fresh
Claude chat (or a teammate) can continue without losing context. Read this
first, then the documents in §2. Everything here is also recorded in more
detail in `project_log.md` (newest first).

---

## 1. The project in one paragraph

Our own UAV multi-vehicle tracking system, with an edge/ground deployment
simulation, **built on** the JMDST framework (J. She, Y. Liu, R. Zhou, N. Qi,
"Joint multi-target detection and single-target tracking framework for
vehicles tracking based on UAV", *Aerospace Science and Technology* 171 (2026)
111625). A YOLOv11m detector runs every τ-th frame; frames in between are
tracked with a light network (FELNet) plus a Kalman filter. Since 2026-10-25
the paper's method is **not a constraint**: we implement our own ideas and
measure each one against the current shipping system. Never call the project
"a reproduction"; always keep the citation and the paper-number comparisons.
Never commit the paper PDF.

## 2. Read these, in order

1. `ARCHITECTURE.md`: module map, data flow, **17 numbered invariants that
   fail silently** (wrong numbers, not crashes), current configuration.
2. `RESULTS_SUMMARY.md`: every result as tables (§1-2 test and paper
   comparison, §6b-6e deployment, FEC, async, the new configuration).
3. `project_log.md`: chronological record, newest first. Every measurement,
   deviation and rejected idea.
4. `docs/framework_adaptive_detection.md` and
   `docs/framework_accuracy_and_datasets.md`: the plans for the next stages.
5. `PROJECT_CONTEXT.md` Section A: the base paper's method (history; no longer
   binding).
6. `handover/MENTOR_BRIEF.md` (integration and testing summary + a verified demo
   script) and `handover/HANDOVER.md` (evaluation snapshots 4.1-4.12).

## 3. Git state

* Local repo: `C:\ML project\UAV_Draft_2`; GitHub:
  `Aashwin-singh/UAV_Draft_2_jmdst`.
* **GitHub `main` is still at `6ef5560`.** All work since then is on the local
  branch **`async-detection`**, *not merged, not pushed*:

  | commit | content |
  |---|---|
  | `25c02b8` | Reed-Solomon FEC on the edge/ground link |
  | `9121012` | sweep_report fix + report test |
  | `a6076f2` | detection-scheduling seam, signal oracle, framework docs, sweep results |
  | `21c9fe6` | flaky CPU-cap test fixed with measured values |
  | `e4cb567` | asynchronous detection (rewind + replay, auto track-tau) |
  | `075d6c6` | `--tracking-update` modes (felnet / display / predict) |
  | `9f13657` | new shipping configuration, demo/preflight fixes, this guide |

* **Rules:** commit only when the user says so; merge to `main` and push only
  on explicit approval, after `git fetch` and comparing with `origin/main`
  (GitHub `main` was once edited directly on the website).

## 4. Shipping configuration (since 2026-11-09)

Checkpoints (gitignored, local only): detector
`outputs/yolo_runs/retrain_aug_m_lowlr/weights/best.pt`, FELNet
`outputs/felnet_runs/full_run/best.pt`.

Flags (both datasets, one configuration):

```
--conf 0.55 --no-appearance --nsa --cmc --byte --byte-low-conf 0.1 --tracking-update predict   (tau 3)
```

| | UAVDT val | VisDrone val | UAVDT test | VisDrone test |
|---|---:|---:|---:|---:|
| HOTA | 50.1 | 60.8 | **61.4** | **54.7** |
| MOTA | 27.6* | 65.8 | 66.8 | 51.5 |
| IDF1 | 66.1 | 76.9 | 80.3 | 68.3 |
| ID switches | 12 | 173 | 42 | 59 |
| FPS (RTX 4070 Laptop) | 64.1 | 39.5 | 66.1 | 33.5 |

\* UAVDT MOTA is deflated by partial labelling; **HOTA is the headline metric.**

* The **test split has been used once for this configuration** (2026-11-09).
  Tune only on val. A new configuration may be tested once, after freezing it
  on val, with the user's OK.
* Previous configuration (2026-08 to 2026-11, without the last two flags and
  with band 0.4): test 47.8 / 49.3 HOTA.
* Against the paper (indicative; splits differ): VisDrone above the paper's
  JMDST and QDTrack on every metric; UAVDT above JMDST on HOTA (61.4 vs 60.1),
  IDF1 and IDs, just below on MOTA (66.8 vs 67.3); QDTrack leads UAVDT on HOTA
  (62.9) and MOTA.
* **Best deployment setting** (edge/ground): add `--async --tau 1 --replay
  coast --track-tau auto --deadline-ms 400` on the edge, plus `--fec 0.1`
  (0.2 for bursty loss) when the link loses packets. Real time on a GPU UAV:
  45.9 / 44.7 HOTA (UAVDT / VisDrone), above running YOLO onboard (42.5 / 40.8).

## 5. What was found in the Oct-Nov 2026 sessions (headlines)

| finding | where |
|---|---|
| FEC (10% parity) makes 0.5-5% random loss nearly free in real time; bursty loss needs 20% | log 2026-10-20 / 22, RESULTS §6c |
| Full 24-config deployment sweep, both datasets: VisDrone (2x larger frames) far more network-fragile | log 2026-10-22, RESULTS §6b |
| With the strong detector, more detection is always better (τ=1 best) | log 2026-10-22 |
| Cheap scheduling signals barely predict which frames need detection (within-video AUC ≤ 0.60) | log 2026-10-22, `scripts/schedule_oracle.py` |
| Async detection: exact rewind + replay; wins once the tracker's rules follow the real gap (`--track-tau auto`) | log 2026-10-25, RESULTS §6d |
| **FELNet's box hurts the motion state**; showing and keeping the Kalman prediction (`predict`) is the biggest gain of the project | log 2026-11-08 / 09, RESULTS §6e |
| Flaky CPU-cap test: Windows lets capped jobs burst; 3 s window / 1.5x limit | log 2026-10-25 |
| **Our seeded splits overlap the official test sets** (VisDrone train holds 7 of 17 test-dev sequences; UAVDT train 5 of 20 official test) | docs/framework_accuracy_and_datasets.md §2 |

## 6. Verification standards (keep them)

* Tests: `python -m unittest discover -s tests` (must use discover; **349 pass**).
* `python scripts/preflight.py --source demo_package/clips/uavdt_M0101.mp4` -> READY.
* `python scripts/calibrate_link.py` -> 29/29.
* **"No behaviour change" must be proven byte-identical** against a reference:
  * the code defaults (`--tracking-update felnet`, band 0.4): `outputs/p6_clamp` (val);
  * the shipping configuration: `outputs/ship_predict_val` (val), `outputs/test_predict` (test).
* Async replay exactness (offline): run `run_jmdst.py` synchronously and with
  `--async --async-latency L`, then `python scripts/check_async_exactness.py`.
* Real-time synchronous runs: `python scripts/verify_realtime_replay.py --run <dir> --dataset uavdt`
  (refuses async runs; not supported yet).
* Real-time sweeps use the **modelled ground** (`--ground-cache`); the cache must
  match the BYTE band: `outputs/sim/detcache/val_jpeg90.npz` (band 0.4) or
  `val_jpeg90_low01.npz` (band 0.1, built 2026-11-09 on a quiet machine).

## 7. Machine and environment (important)

* Conda env `jmdst` (Python 3.11, PyTorch 2.11 + CUDA 12.8, RTX 4070 Laptop 8 GB).
  Interpreter: `C:\Users\ACER\miniconda3\envs\jmdst\python.exe`.
* The user runs **cmd.exe** in VS Code: give cmd-compatible one-line commands,
  never prefixed with `conda activate`. The user is new to ML projects: explain
  each step and why.
* **Timing only on a quiet machine.** Checklist before any FPS / real-time sweep
  / cache build: CPU < 15%; close Brave, WhatsApp and other GPU apps; plugged
  in; PredatorSense in the usual mode; then probe YOLO speed (should be ~15-17 ms
  per UAVDT frame):
  `python scripts/build_detection_cache.py --yolo outputs/yolo_runs/retrain_aug_m_lowlr/weights/best.pt --datasets uavdt --split val --conf 0.55 --byte --byte-low-conf 0.4 --max-frames 250 --output <scratch>.npz`
  On 2026-11-08 desktop apps holding the GPU doubled YOLO time (33 ms).
* A cryptominer disguised as `cmd.exe` (scheduled task "Windows Service Task",
  `AppData\Local\Updates\WindowsService.exe`) was found and removed by the user
  on 2026-10-22; timings measured before then may have been slowed. If a busy
  parentless `cmd.exe` reappears, check for that task again.
* On one laptop a busy CPU edge down-clocks the GPU (invariant 15); use the
  modelled ground for edge-hardware comparisons.
* Long jobs (training, sweeps > 15 min): give the user the command unless they
  ask Claude to run them.
* Tool quirk seen in these sessions: in the Bash tool, `\\n` inside heredoc
  Python became a real newline; write patch scripts to files instead. Files
  have mixed LF/CRLF line endings; git normalises them.

## 8. Next work, in recommended order

### 8.1 Pedestrians (5-class VisDrone protocol), the user's next request

Most UAV MOT papers score VisDrone on **five classes: pedestrian, car, van,
truck, bus** (verify against the official VisDrone MOT toolkit before
relying on it). We track four vehicle classes. Plan:

1. **Combine with the official-split work (§8.2).** Both need a detector and
   FELNet retrain, so do one retrain on the official train splits with
   pedestrians, not two.
2. **Data:** add pedestrian (VisDrone source class 1; decide about class 2
   "people" per the official protocol) in `jmdst/data/schema.py`
   (`CLASS_NAMES`, `VISDRONE_CLASS_MAP`); convert into a **new unified root**
   (e.g. `data/unified5/`) so existing results, splits and caches stay valid;
   re-run `scripts/verify_converted_dataset.py`. UAVDT has no pedestrian labels:
   its images contain unlabelled people, which would teach the detector that
   people are background. Decide (UAVDT vehicle-only head, or accept and
   measure).
3. **Detector:** export with 5 classes (`jmdst/data/yolo_export.py`), retrain
   yolo11m at the low LR (batch 8 on 8 GB VRAM; read `scripts/train_yolo.py`'s
   docstring first). Long job: give the user the command. Check per-class mAP.
4. **Tracker:** association and evaluation are **class-agnostic** today. For the
   5-class protocol, make association class-aware (no pedestrian track takes a
   car box) and add per-class evaluation (the official protocol averages over
   classes). Kalman noise may need tuning for slower, erratic pedestrians.
5. **FELNet:** it now only decides track presence (`predict` mode); test it
   zero-shot on pedestrians (tiny boxes vs the 64x64 crop), retrain with
   pedestrian crops if needed.
6. Re-sweep conf and the BYTE band on val; then test once.

### 8.2 Official splits: needed for like-for-like comparisons

`docs/framework_accuracy_and_datasets.md` §2 and §6 (phase 0). The official
splits are on disk (`Datasets/VisDrone_MOT/VisDrone2019-MOT-{train,val,test-dev}`,
`Datasets/UAVDT/UAV-benchmark-MOTD_v1.0`, whose `RES_MOT` lists the 20 official
UAVDT test sequences and holds baseline tracker results). Steps: new split
files; score the UAVDT toolkit baselines with our evaluator (validates it);
cross-check HOTA with TrackEval; retrain on official train; tune on val; test
once. Then compare with the published UAV trackers tabulated there (AMOT,
MM-Tracker, DroneMOT, ...).

**Status 2026-11-12: the no-training part is done** (`docs/WORKPLAN.md`
Stage 0; log entry of that date). Split lists are in
`configs/splits/official/`, the converted data is in `data/unified_official/`
(the first root, `data/unified/`, is untouched), `scripts/evaluate.py` has
`--protocol uavdt-official` and `--hota-matching trackeval`, and our
evaluator reproduces the UAVDT paper's baseline table and TrackEval. Nothing
has been retrained and no official test sequence has been run through our
system. Stage 1 is under way: the training set is exported
(`data/yolo_official/`), the detector run `official_m_lowlr` is the user's
overnight job, and class-aware output (`run_jmdst.py --write-class`) and the
VisDrone official scoring (`evaluate.py --protocol visdrone-official`) are
built. Results on the official root are run with `--write-class` and scored
with `--hota-matching trackeval` and the dataset's official protocol.

### 8.3 Other open threads

* **Adaptive detection** (`docs/framework_adaptive_detection.md`): phases A-C
  done under the old tracking mode. Re-run the oracle under `predict` (the
  error pattern changed); frame-difference signals are untested. Transport ideas
  not built: space the two reply copies (bursty loss), lower JPEG quality,
  region-of-interest encoding, NACK retransmission.
* **FELNet is now only a presence check:** a cheaper presence test could cut
  edge compute a lot (matters for CPU UAVs).
* **Async:** `verify_realtime_replay.py` does not support async runs; one
  unexplained edge crash (exit -1, no traceback, no leak) on 2026-11-09, not
  reproduced; full replay is exact but coast replay scores better.
* **MDMT**, the paper's own main dataset: converter not written (docs plan §5).
* Small doc debt: MENTOR_BRIEF §5.5 says "~75 packets" per frame; real UAVDT
  frames are 54-124.
* Merge `async-detection` into `main` and push, when the user approves.

## 9. Prompt to start the new chat

Paste this as the first message:

> I'm continuing my capstone project at `C:\ML project\UAV_Draft_2` (GitHub
> Aashwin-singh/UAV_Draft_2_jmdst). Work is on the local branch
> `async-detection` (not merged or pushed; GitHub main is at 6ef5560). Please
> read `docs/CONTINUATION.md` first, then ARCHITECTURE.md, RESULTS_SUMMARY.md
> and the newest entries of project_log.md. It's our own UAV tracking system
> built on JMDST (She et al., 2026): keep the citation, never call it a
> reproduction, and the paper's method is no longer binding. Keep the
> verification standards in §6. I use cmd.exe; one change at a time; ask
> before committing; no merge/push without my approval. Next task: adding
> pedestrians (5-class VisDrone protocol), combined with moving to the official
> splits, as planned in CONTINUATION.md §8.1-8.2. Start by proposing the plan
> and the decisions I need to make.
