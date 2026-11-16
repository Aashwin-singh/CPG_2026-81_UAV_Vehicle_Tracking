# Architecture & handoff guide

Code map and hard-won invariants for making **architecture-level changes** to
this project. Read alongside:

- `PROJECT_CONTEXT.md` — **Section A is the paper spec and is ground truth.**
  Implement against it rather than re-deriving from the PDF.
- `project_log.md` — chronological results, every measurement, all deviations.
- This file — where the code lives, how it fits together, and what will bite you.

**Status**: 10 of 11 phases implemented. Only Phase 6 (MSFP) is missing —
blocked because the PyPI `mamba-ssm` sdist ships without its CUDA sources.
339 tests pass. Final held-out test results are in `project_log.md`.

---

## Environment

conda env `jmdst` (Python 3.11, PyTorch 2.11+cu128, **RTX 4070 Laptop — 8 GB
VRAM**, not the 12 GB desktop card). **Activate it for every command** — shell
state does not persist between tool calls:

```bash
conda activate jmdst
```

The 8 GB budget is a real constraint on detector scale, not a footnote:
YOLOv11m at the batch 16 every existing detector used needs 8.19 GB and OOMs.
Measured per-variant VRAM and the correct `--batch` are in
`scripts/train_yolo.py`'s module docstring — read it before launching any
detector run larger than yolo11n.

CUDA Toolkit 12.8 and VS Build Tools are installed. Building any CUDA
extension additionally needs `vcvarsall.bat x64` run **in the same process**
as pip, plus `DISTUTILS_USE_SDK=1` (see the mamba-ssm writeup in
`project_log.md` before attempting that again).

---

## Data flow

```
Datasets/{VisDrone_MOT,UAVDT}/          raw, gitignored
        │  scripts/prepare_dataset.py  (+ make_splits.py / make_visdrone_split.py)
        ▼
data/unified/<dataset>/<split>/<seq>/   seqinfo.json, annotations.jsonl,
        │                               ignore_regions.jsonl (UAVDT only)
        ├─ scripts/export_yolo_dataset.py ─► data/yolo*/ ─► scripts/train_yolo.py
        ├─ jmdst/data/felnet_episode.py    ─────────────► scripts/train_felnet.py
        └─ scripts/run_jmdst.py  (YOLO + FELNet + tracker)
                 ▼
        outputs/jmdst_results/…/<seq>.txt   MOT format
                 ▼
        scripts/evaluate.py ─► MOTA/MOTP/IDF1/HOTA/FPS
```

Everything under `data/`, `Datasets/`, `outputs/` is gitignored and
regenerable. Only code is committed.

A second data root, `data/unified_official/`, holds the same datasets in the
official benchmark splits (lists in `configs/splits/official/`, written by
`scripts/make_official_splits.py`). It differs from `data/unified/` in three
ways: the split assignment; UAVDT ground truth is the official tracking
ground truth with trucks and buses (`prepare_dataset.py uavdt --gt-source mot
--all-vehicle-classes`); VisDrone keeps its ignore regions
(`--keep-ignore-regions`). Every result up to November 2026 was measured on
`data/unified/`; pass `--unified-root data/unified_official` to use the new
one. Two checking scripts go with it: `scripts/score_uavdt_toolkit.py`
(our evaluator against the UAVDT paper's baseline table) and
`scripts/crosscheck_trackeval.py` (our evaluator against TrackEval, cloned
into the gitignored `third_party/`).

**Class of a track (scoring only).** `run_jmdst.py --write-class` makes the
detector report a class per box; each matched detection votes for its class
on the track with its confidence (`Track.vote_class`), and the leading class
is written as the eighth field of the result row. Association never reads it,
so boxes and identities are the same with or without the flag (checked on the
shipping validation results, all 13 files). It exists for
`evaluate.py --protocol visdrone-official` (`jmdst/eval/visdrone_official.py`),
the VisDrone toolkit's per-class rules. The edge/ground path, the detection
cache and the demos still use two-field detections and carry no class.

---

## Module map

| Module | Responsibility | Paper ref |
|---|---|---|
| `jmdst/data/schema.py` | unified annotation dataclasses, class maps | A.9 |
| `jmdst/data/converters/` | VisDrone + UAVDT → unified; bbox clipping; UAVDT ignore regions | A.9 |
| `jmdst/data/crops.py` | SSI crop geometry, overlap vectors (Eq. 1/2), anchor targets | A.2, A.3 |
| `jmdst/data/datasets.py` | PyTorch datasets (detection / SSI / sequence) | — |
| `jmdst/data/felnet_episode.py` | episode sampler for FELNet training | Algorithm 2 |
| `jmdst/data/yolo_export.py` | unified → YOLO layout (hardlinks images) | A.7 |
| `jmdst/data/features.py` | extract embedding sequences (MSFP input) | A.5 |
| `jmdst/models/felnet.py` | FELNet backbone + 3 heads, decode, anchor selection | A.3, Table 1 |
| `jmdst/training/felnet_loss.py` | overlap / confidence / embedding RMSE losses | Eq. 3-7 |
| `jmdst/tracking/kalman_filter.py` | 8-D constant-velocity KF over `[cx,cy,a,h]` | A.6 |
| `jmdst/tracking/track.py` | tentative→confirmed→deleted lifecycle | A.6 |
| `jmdst/tracking/matching.py` | IoU/cosine costs, gating, Hungarian, cascade | A.6 |
| `jmdst/tracking/tracker.py` | detection-frame association, expansion set, output filter | A.6 |
| `jmdst/pipeline/jmdst.py` | **the dual-branch loop** (`JMDSTTracker`) | Algorithm 1 |
| `jmdst/pipeline/models.py` | YOLO/FELNet adapters + `build_jmdst()` | — |
| `jmdst/eval/` | CLEAR MOT + IDF1 (motmetrics) and HOTA (own impl) | Sec. 3.2 |
| `jmdst/net/link.py` | edge/ground sim: netem-equivalent link model (delay, jitter, rate, buffer, random/GE loss), netem-syntax parser | — |
| `jmdst/net/relay.py` | UDP relay applying one link model per direction, per-packet telemetry, Windows timer handling | — |
| `jmdst/net/protocol.py` | edge<->ground wire format: MTU fragmentation (no retransmission), optional FEC (header version 2), frame codecs, bit-exact detection replies | — |
| `jmdst/net/fec.py` | systematic Reed-Solomon erasure code over GF(2^8) (Cauchy matrix, numpy): any k of k+m datagrams rebuild a frame; block layout for >253 datagrams; survival theory | — |
| `jmdst/net/detcache.py` | modelled ground station: detections + each frame's unloaded compute time, keyed by encoded-frame hash | — |
| `jmdst/net/nodes.py` | `RemoteDetector` (edge: a drop-in `detector` that returns `None` on loss/deadline) and `GroundServer` | — |
| `jmdst/sim/hardware.py` | edge compute limits via one Windows Job Object: CPU hard cap, core affinity, memory; children break away | — |
| `jmdst/sim/camera.py` | real-time camera (own process, shared-memory ring, seqlock) and `latest_finished` streaming scoring | — |
| `jmdst/pipeline/cli.py` | tracker options shared by `run_jmdst.py` and `edge_node.py`, so both build an identical tracker | — |
| `jmdst/pipeline/async_detectors.py` | `FrameDelayedDetector`: offline stand-in for a remote detector, results N processed frames late (deterministic) | — |
| `jmdst/pipeline/schedule.py` | when to run the detection branch: `DetectionScheduler` seam, `FixedInterval(tau)` default (= Algorithm 1), per-frame `FrameContext` signals and trace | Algorithm 1 |

**Asynchronous detection** (`--async`, our extension, 2026-10-25): the
detector becomes an `AsyncDetector` (`submit` / `poll`; `RemoteDetector` and
`FrameDelayedDetector` implement it). A detection frame submits and tracks at
once; the reply is folded in later by rewinding to that frame's snapshot and
replaying the journal (`replay="full"`: exact; `"coast"`: Kalman only).
`--track-tau` sets the gap the tracker's rules assume (confirmation, IoU
gating, expansion set) separately from the request schedule; `auto` measures
the gap between applied detections. Best measured deployment setting:
`--async --tau 1 --replay coast --track-tau auto` (RESULTS_SUMMARY §6d).

**Tracking-frame geometry** (`--tracking-update`, 2026-11-08): FELNet always
decides track bookkeeping on a tracking frame; `felnet` (default) also fuses
its box into the Kalman state, `display` only shows it, `predict` shows and
keeps the Kalman prediction. `predict` measured +3.0 / +8.1 HOTA on val
(project_log.md 2026-11-08).

`jmdst/pipeline/jmdst.py` takes `detector` and `localizer` as **injected
callables**, so the branch logic is unit-testable with mocks and models are
swappable without touching orchestration. Preserve that seam.

The edge/ground simulation uses exactly that seam: the edge's `detector` is a
`RemoteDetector` that ships the frame to the ground. A detector may return
**`None` ("no result for this frame") as distinct from `[]` ("looked, found
nothing")**; on `None` the frame runs the tracking branch instead. Don't
collapse the two -- `[]` at a detection frame unmatches every track.

---

## Invariants that will bite you

Each of these cost real debugging time. Breaking one usually produces
plausible-looking but wrong numbers rather than a crash.

1. **`overlap_scale` — two coordinate spaces.** FELNet may predict overlaps
   normalized (`overlap_scale=64`) or in SSI pixels (`1.0`, the default and
   what old checkpoints use). Training targets are divided by it; **every
   inference path must multiply the model output back to pixels** before
   anchor selection or box decoding. Already handled in
   `pipeline/models.py`, `data/features.py`, `scripts/eval_felnet.py`. Add a
   new inference path and you must do it there too.
2. **Anchor ordering is row-major** and must agree between
   `crops.anchor_boxes()` and FELNet's `flatten(2)`. Reordering either
   silently mismatches predictions to targets.
3. **`select_anchor_output` needs a per-anchor reference overlap**, not one
   shared vector — a full-crop-relative overlap and a 32×32-anchor-relative
   one are different scales. See `anchor_reference_overlaps`.
4. **The tracking branch must call `track.update()`** for every target it
   localizes. Confirmation needs N=τ+1 *consecutive present frames* counting
   **both** branches; skip the update and tentative tracks are deleted before
   they can ever confirm.
5. **Appearance matching is Mahalanobis-gated** (standard DeepSORT). It
   disambiguates nearby targets but will not rescue large position jumps —
   that is the paper's own documented failure mode, not a bug.
6. **HOTA frame offsets must be shared** between GT and predictions
   (`_global_frames_pair`). Computing them independently desynchronizes every
   sequence after a frame-range mismatch — VisDrone's object-free sequences
   made HOTA read 1.5 instead of 38.5 while MOTA still looked fine.
7. **Object-free sequences produce NaN metrics.** OVERALL MOTP is recomputed
   as a match-weighted mean to survive that.
8. **motmetrics 1.4 needs a `np.asfarray` shim** on NumPy 2 — applied at the
   top of `eval/metrics.py` before importing motmetrics.
9. **Degenerate boxes are guarded in two places**: `FELNetLocalizer` falls
   back to the input box when the overlap decode is degenerate, and
   `_confirmed_outputs` skips a frame whose Kalman box is transiently
   invalid. Both were found only by running on real data. A third guard caps
   the box `FELNetLocalizer` crops at the frame size: under heavy packet loss
   a long-coasting track's box grew without bound and the crop raised
   `MemoryError` (found by the edge/ground sweep at 2% loss).
10. **ultralytics nests relative `--project` paths** under its own
    `runs/detect/…`. Always resolve to an absolute path.
11. **`.gitignore` dataset patterns must stay root-anchored** (`/data/`, not
    `data/`). An unanchored `data/` once shadowed `jmdst/data/` and kept the
    entire source package out of git.
12. **Windows ignores a background process's 1 ms timer request after ~2 s.**
    `timeBeginPeriod(1)` alone works in short tests, then a mostly-idle
    windowless process is throttled back to ~15.6 ms wake-ups. Sparse
    traffic then gets released up to ~14 ms late while busy traffic looks
    fine. Any simulation process that sleeps must use
    `jmdst.net.high_resolution_timer`, which also opts out of that throttling.
13. **In real time, the tau schedule counts processed frames, not camera
    frames.** `JMDSTTracker.skip_frame()` coasts tracks (Kalman predict) for a
    frame the edge was too busy for but does not advance `frame_index`.
    Scheduling on camera frames lets a steadily overloaded edge alias onto, or
    straight past, the detection frames.
14. **Real-time results are scored with the streaming-perception rule**
    (`jmdst.sim.latest_finished`): camera frame j shows the newest result
    *finished* by its capture time, so even a fast edge shows the previous
    frame. Compare real-time numbers with real-time numbers. Compare a codec
    with the same codec too: JPEG q90 alone costs 0.8 HOTA on UAVDT val.
15. **On one laptop the nodes are coupled through the power budget.** A busy
    CPU-only edge makes the laptop down-clock the GPU the ground's YOLO runs
    on: 1980 -> 465 MHz measured, YOLO 15 -> 42 ms per frame, with identical
    requests. A real ground station is a separate machine, so CPU-edge runs
    carry a ground-compute penalty that GPU-edge runs do not. Core pinning
    (`--host-cpus`) and EcoQoS opt-out do not remove it. Read
    `ground_compute_ms` in the telemetry before comparing edge configurations.
    Sweeps avoid it with the modelled ground (`--ground-cache`), which replies
    with live-identical detections after each frame's unloaded compute time.
16. **FEC is a wire-format switch, and `--fec 0` must stay version 1.**
    `fragment(..., fec=0)` emits exactly the version-1 datagrams (unit-tested
    byte for byte), so every pre-FEC result and the detection cache remain
    valid. FEC datagrams use header version 2, whose first 12 bytes parse like
    version 1, which is all the link log records. Three behaviours to keep:
    (a) the ground protects its reply with the *request's* overhead, so one
    edge flag configures both directions; (b) a message completes before all
    its datagrams arrive, so the reassembler ignores that message's stragglers
    for `done_ttl_s` (2 s). Without that, unneeded parity reopens a partial
    message that is later reported as an incomplete request; (c) the TTL must
    stay short. A restarted edge numbers its messages from 1 again, and the
    ground must not mistake them for stragglers of the previous run.
    `scripts/fec_analysis.py` predicts frame survival per loss model; under
    bursty loss the two back-to-back reply copies are often lost together.
17. **Async replay needs every journalled image to be a private copy.** The
    journal holds the frames since the oldest pending request and re-runs
    FELNet on them. If a frame source handed out views into a reused buffer,
    replay would silently run on later pixels. `CameraFeed.take_newest`
    copies out of shared memory (`bytes(...)`). Keep it that way, and copy in
    any new source. `verify_realtime_replay.py` refuses `--async` runs: it
    cannot reconstruct when each reply was applied. Async exactness is
    checked offline instead (`run_jmdst.py --async --async-latency L` against
    the synchronous run).

---

## Running things

```bash
python -m unittest discover -s tests          # 339 tests; use discover, not -m unittest tests.x
python scripts/run_jmdst.py --yolo <w> --felnet <c> --datasets uavdt --split val --tau 3
python scripts/evaluate.py --results outputs/jmdst_results/uavdt/val --dataset uavdt --split val
python scripts/run_ablations.py --datasets uavdt --split val
python scripts/make_presentation_figures.py && python scripts/build_report.py
python scripts/demo.py --source <video|frames|seq-dir> --output out.mp4   # live demo
python scripts/calibrate_link.py                # link emulator: configured vs measured, exits 1 on failure
python scripts/run_sim.py --yolo <w> --felnet <c> --e2g "<netem>" --g2e "<netem>" --output-root <dir> <edge args>   # ground + link + edge
python scripts/ground_node.py --yolo <w>        # or run the three nodes in three terminals:
python scripts/link_relay.py --e2g "<netem>" --g2e "<netem>"
python scripts/edge_node.py --felnet <c> <same tracker args as run_jmdst.py>
python scripts/verify_realtime_replay.py --run <run_sim output> --dataset uavdt   # real-time run must replay byte-identically
python scripts/sim_telemetry.py --run <edge output-root>   # per-detection-frame telemetry + run summary (snapshot 4.11)
python scripts/build_detection_cache.py --yolo <w> --datasets uavdt visdrone --split val --conf 0.55 --byte --byte-low-conf 0.1 --output <npz>   # idle machine only; the band must match the runs it serves
python scripts/run_sweep.py --plan configs/sweeps/edge_ground_val.json   # resumable; then scripts/sweep_report.py --results <out>/results.csv
python scripts/link_relay.py --e2g "delay 40ms rate 8mbit loss 1%" --g2e "delay 40ms"   # run the emulator
python scripts/fec_analysis.py                  # predicted frame survival per loss model and FEC overhead
python scripts/run_sweep.py --plan configs/sweeps/fec_val.json --out outputs/sim/sweep_fec   # FEC sweep (~35 min, idle machine)
python scripts/run_jmdst.py ... --schedule-trace   # + <split>/schedule/<seq>.csv: per-frame detection decision and signals
```

`scripts/demo.py` is the presentation path: video/frame in, rendered boxes and
track IDs out. It drives the library through `build_jmdst` + `process_frame`
rather than `run_jmdst.py`, so it cannot affect measured results. Rendering
lives in `scripts/` on purpose — presentation, not pipeline.

Tests import each other by bare module name, so they only work via
`discover`. Long jobs (YOLO/FELNet training, full-split runs) are historically
run by the user, not launched in the background.

---

## Current best configurations

Selected on validation; see `project_log.md` for the full tables and the
held-out test numbers.

### The general configuration (use this)

**One** setting for all inputs — the deployment target, since the model must
handle arbitrary UAV footage rather than a specific benchmark:

| Detector | FELNet | Association | conf | tau | Extras |
|---|---|---|---|---|---|
| `retrain_aug_m_lowlr` (combined yolo11m, low LR) | `full_run` (`overlap_scale=1`) | IoU-only | **0.55** | 3 | `--nsa --cmc --byte --byte-low-conf 0.1 --tracking-update predict` |

**Shipping since 2026-11-09.** `--tracking-update predict`: on tracking
frames the camera-compensated Kalman prediction is shown and kept, and FELNet
only decides which tracks are present. BYTE's weak band re-tuned 0.4 -> 0.1 in
that mode. Earlier shipping configuration (2026-08 to 2026-11): the same
without those two flags (FELNet's box fused into the state, band 0.4); its
byte-identity reference remains `outputs/p6_clamp`. References for the current
configuration: `outputs/ship_predict_val` (val) and `outputs/test_predict`
(test). The code default of `--tracking-update` stays `felnet`, so
old commands reproduce old results; the shipping configuration is the flags
above.

**`--nsa` must stay detection-frames-only.** `--nsa-tracking` also applies it
to tracking-branch updates and costs 1.6 HOTA: FELNet's anchor confidence
reports anchor *coverage*, not localisation accuracy, so it is the wrong
signal to scale measurement noise by. See `project_log.md`.

Val and held-out test, **the shipping configuration** (all flags above;
test run once, 2026-11-09, after freezing on val):

| | UAVDT val | VisDrone val | UAVDT test | VisDrone test |
|---|---:|---:|---:|---:|
| HOTA | **50.1** | **60.8** | **61.4** | **54.7** |
| IDF1 | 66.1 | 76.9 | 80.3 | 68.3 |
| AssA | 61.6 | 66.9 | 68.2 | 67.7 |
| DetA | 41.3 | 55.8 | 55.5 | 44.5 |
| MOTA | 27.6\* | 65.8 | 66.8 | 51.5 |
| IDs | 12 | 173 | 42 | 59 |
| FPS | 64.1 | 39.5 | 66.1 | 33.5 |

Previous shipping configuration, for reference: val 46.6 / 51.8 HOTA, test
47.8 / 49.3 (IDs 637 / 317 on test).

Against the published paper (indicative; splits differ): **VisDrone is above
the paper's JMDST and its strongest baseline QDTrack on every metric** (HOTA
54.7 vs 46.4 / 49.0). **UAVDT is above the paper's JMDST on HOTA (61.4 vs
60.1), IDF1 (80.3 vs 73.5), AssA and ID switches (42 vs 170)**, slightly below
on MOTA (66.8 vs 67.3), DetA and MOTP; QDTrack still leads UAVDT on HOTA
(62.9) and MOTA.

conf 0.55 is, after BYTE, the HOTA maximum of **each** dataset independently
(re-swept 0.45-0.65, `RESULTS_SUMMARY.md` §3.5) — not a compromise between
them. **It is also the paper's unmodified value**, so this configuration
carries no threshold deviation — unlike every per-dataset config that
preceded it.

\* **UAVDT MOTA is deflated by a labelling artifact, not by tracking quality.**
The combined detector finds cars generally; UAVDT labels only some of them, so
the extras score as FP (10,628 vs the UAVDT-only detector's 5,271) and MOTA
punishes FP linearly while HOTA does not. On the same run the general config
has *better* association than the UAVDT-specific one (IDs 67 vs 139, AssA 51.9
vs 51.5). **Report HOTA as the headline and state the UAVDT MOTA caveat.**

### Per-dataset optima (reference only — do not ship these)

| Dataset | Detector | FELNet | Association | HOTA |
|---|---|---|---|---:|
| UAVDT | `uavdt_only_m_lowlr` @ conf 0.65 | `rebalanced` (`overlap_scale=64`) | appearance | 44.6 |
| VisDrone | `retrain_aug_m` @ conf 0.45 | `full_run` | IoU-only | 43.5 |

**Generalising now costs essentially nothing.** The general config reaches
HOTA 44.3 on UAVDT (vs the per-dataset 44.6) and 45.4 on VisDrone — *better*
than VisDrone's own per-dataset optimum, because the low-LR detector landed
after that config was chosen. One configuration is no longer a compromise.

Checkpoints live under `outputs/` and are **gitignored** — retrain or copy
them; they do not come with a fresh clone.

**A detector swap invalidates the confidence threshold**, and so does a
dataset swap. Against the paper's 0.55, the current detectors want **0.65**
(UAVDT) and **0.45** (VisDrone) — opposite directions. `uavdt_only_m` reads as
a 7-point MOTA *regression* at 0.55 and a 3.4-point *gain* at 0.75, from
identical weights. Always re-sweep on val, and bracket until the metric turns
over: both datasets' optima were initially missed by sweeping too narrow a
range.

**Judge a detector on the association mode you actually ship.** On VisDrone,
`retrain_aug_m` looks like a *reject* under appearance matching (HOTA -1.3,
AssA -5.1) and a clear *adopt* under IoU-only (HOTA +1.3, AssA +0.1) — same
weights, same sweep. yolo11m's extra detections overwhelm FELNet's appearance
matching but not IoU matching, so the appearance model degrades exactly as the
detector improves.

---

## Open threads

- **Phase 6 / MSFP** — not implemented. Build from the `state-spaces/mamba`
  GitHub source (has `csrc/`, unlike the PyPI sdist) or use WSL2. Worth ~1%
  by the paper's own ablation, so low priority.
- **Detector quality is the dominant accuracy lever**, not the tracker. The
  per-sequence spread (MOTA 80.4 down to negative on the same split) is the
  evidence — and acting on it delivered the project's largest single gain:
  yolo11n -> yolo11m at a corrected LR took UAVDT val MOTA 25.3 -> 36.4
  (HOTA 38.7 -> 44.6). See `project_log.md`.
- **ultralytics' `optimizer='auto'` discards `lr0`** and picks the optimizer by
  iteration count, so `--epochs` alone can switch MuSGD <-> AdamW. Pinning the
  optimizer in turn changes `momentum` and `warmup_bias_lr` away from what
  `auto` sets. `scripts/train_yolo.py` guards the first case and documents all
  three; read its docstring before any comparative training run.
- **Appearance matching underperforms IoU-only** on both datasets, and it
  replicated on held-out test. The loss-rebalance fix confirmed the diagnosed
  mechanism but was a dataset-dependent trade, not a general win.
- **Split variance is large** — val and test disagreed by ±13-18 MOTA in
  opposite directions. Quote per-sequence spread with any single number.
