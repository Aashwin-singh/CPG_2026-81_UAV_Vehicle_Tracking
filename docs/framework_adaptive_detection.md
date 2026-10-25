# Framework: content-driven detection scheduling and sending logic

**Goal.** Today the UAV sends every 3rd processed frame to the ground for YOLO
(Algorithm 1's fixed `t = k·τ`, τ = 3), whatever is happening in the scene.
We want the UAV to decide *from the frames themselves* when a detection is
needed, and to send nothing when tracking alone is enough. That saves uplink
bandwidth and edge waiting time, and it puts detections where they matter
(new objects, fast camera motion, failing tracks) instead of on a timer.

This document is the plan: what already exists, what the literature does, the
candidate policies, how they are compared, and the phases. **Implementing a
policy is phase D**. Phases B and C first build the evidence for choosing one.

Two questions, kept separate so each can be measured on its own:

| | Question | Lever | Where in the code |
|---|---|---|---|
| **When** | Which frames get a detection? | scheduling policy | `jmdst/pipeline/schedule.py` → `JMDSTTracker` |
| **How** | How does a chosen frame reach the ground? | transport: FEC, quality, ROI, retries, async results | `jmdst/net/` (`RemoteDetector`, `protocol.py`, `fec.py`) |

---

## 1. What exists now

**The scheduling seam** (`jmdst/pipeline/schedule.py`):

* `FrameContext`: what the tracker knows at the start of each processed frame,
  before either branch runs. It holds frames since the last detection request
  and since the last *successful* detection, track counts, confirmed tracks
  missed on the previous frame, this frame's camera-motion translation from
  CMC, and the FELNet confidence of the last tracking frame.
* `DetectionScheduler`: a policy, `should_detect(ctx, image) -> bool`.
* `FixedInterval(τ)`: Algorithm 1, the default. With it the pipeline is
  byte-for-byte unchanged (verified, see `project_log.md`).
* **Trace:** with `--schedule-trace`, `run_jmdst.py` writes one row per frame
  (decision, branch actually run, every context signal) to
  `<split>/schedule/<sequence>.csv`. This is the raw material for phase C.

**The transport so far:** UDP fragments, no retransmission, and now optional
Reed-Solomon FEC (`--fec`). It moves a 2%-loss link from ~22% to 100% of
detection frames delivered (`project_log.md`, 2026-10-20).

**Constraints any policy inherits** (from `ARCHITECTURE.md` and the module
docstring):

1. Schedule on **processed** frames, not camera frames (invariant 13).
2. The tracker's nominal τ still drives confirmation (N = τ+1 consecutive
   present frames) and IoU-stage gating (time since update ≤ τ+1). Policies
   with long gaps change how these behave. Measure that, or co-design them.
3. A detection is a *request*. The reply can be lost or late (`None`), so a
   policy should use `frames_since_result`, not only `frames_since_request`.
4. New objects can only appear through detection. The tracking branch never
   creates tracks. **Every policy needs a maximum gap**, or objects entering
   the frame are never picked up.

---

## 2. Literature: how others decide when to detect

✓ = read in this session (abstract or proceedings page); ○ = from prior
knowledge, **verify before citing**.

| Work | Decision signal | Decision rule | What we take from it |
|---|---|---|---|
| JMDST (She et al., *Aerosp. Sci. Technol.* 171, 2026) ✓ | none | fixed τ | our baseline; paper's τ ablation (Sec. 3.4.3) |
| Detect or Track (Luo, Xie, Wang, Zeng, AAAI 2019) ✓ | Siamese features: current frame vs keyframe | learned scheduler network | fixed frame-skipping is a weak baseline; the decision should depend on tracking quality |
| Glimpse (Chen, Ravindranath, Deng, Bahl, Balakrishnan, SenSys 2015) ✓ | pixel change vs last trigger frame | threshold; only *trigger frames* go to the server | the edge/server split we have; **active cache**: replay late server results through cached frames (§4, T5) |
| Reducto (Li, Padmanabhan, Zhao, Wang, Xu, Netravali, SIGCOMM 2020) ✓ | low-level frame differences (pixel, edge, …) | per-feature threshold, re-tuned online with a lightweight model | cheap on-camera filtering removes 51–97% of frames at target accuracy |
| Chen et al., arXiv 2402.18927 (2024) ✓ | network state | DDQN for offload-or-track, contextual bandit for resolution | RL formulation; joint when + how |
| LTED-Ada (Guo et al., arXiv 2511.20716, 2025) ✓ | frame rate, accuracy/delay targets, temporal correlation, network | deep RL | long-term objective; hardware-in-the-loop on Raspberry Pi |
| Low-latency video segmentation (Li, Shi, Lin, CVPR 2018) ○ | predicted deviation from low-level features | threshold on a learned predictor | predict the *error* of propagating, then refresh |
| DVSNet (Xu et al., CVPR 2018) ○ | expected confidence of propagated output | decision network | same idea, learned |
| MARLIN (Apicharttrisorn et al., SenSys 2019) ○ | tracker-reported change | run the DNN only when the tracker flags change | tracker-driven triggers |
| Edge-assisted detection for mobile AR (Liu, Li, Gruteser, MobiCom 2019) ○ | — | dynamic RoI encoding, pipelined send/infer, local motion-vector tracking | "how to send": RoI encoding, parallelism |
| Streaming perception (Li, Wang, Ramanan, ECCV 2020) ✓ | — | — | how we score real time (already used) |

Pattern across these: (a) cheap change signals capture most of the benefit;
(b) a learned policy is a later refinement; (c) late results are still useful
if replayed (Glimpse).

---

## 3. Candidate policies (to evaluate, not yet built)

Ordered from cheapest to most complex. Each one keeps a **maximum gap**
`G_max` and a **minimum gap** `G_min`, and is free in between.

| ID | Policy | Triggers a detection when | Edge cost | Risk |
|---|---|---|---|---|
| P0 | `FixedInterval(τ)` | `frame_index % τ == 0` | none | baseline |
| P1 | **Tracker-state trigger** | `frames_since_result ≥ G_max`, or a confirmed track was *newly* missed, or the min FELNet confidence < c, or camera motion > m px | none (signals already computed) | FELNet confidence measures anchor coverage, not accuracy (log 2026-08-10), so it may be a weak signal |
| P2 | **Frame-difference trigger** (Reducto/Glimpse) | mean abs. difference of a downscaled grey frame vs the last *detected* frame > θ, with extra weight on a border band (where new objects enter) | ~1 ms | camera motion makes every pixel change; difference *after* CMC alignment |
| P3 | **P1 ∪ P2** | either fires | ~1 ms | more parameters |
| P4 | **Network-aware** P3 | as P3, but at most one outstanding request, and `G_min` grows when replies are lost or late | none | interacts with FEC and the deadline |
| P5 | **Learned** (DorT-style) | classifier on `FrameContext` + difference features, trained on phase-C oracle labels | ~1 ms | only if P1–P4 leave headroom |

Our own evidence that these signals matter:

* 94% (UAVDT) and 82% (VisDrone) of ID switches follow a **detection gap**,
  not an association error (`RESULTS_SUMMARY.md` §4.2). Tracks get lost
  between detections, so "a confirmed track was missed" is a direct symptom.
* ECC camera-motion compensation was worth +4.5 HOTA on VisDrone
  (`RESULTS_SUMMARY.md` §3.3). Camera motion is where the motion model
  breaks, so camera motion is a plausible trigger.
* The paper's own failure mode is UAV manoeuvres (Sec. 3.5.4).

First look at the signals (phase A trace, val, fixed τ = 3, 6,449 frames):
**"some confirmed track is missed" is true at 86% of frames**, because
unmatched confirmed tracks linger for up to 100 frames before deletion. As a
raw trigger it would fire almost always, so the context also carries
`newly_missed` (first miss on the previous frame), which fires on 26% of
frames, close to fixed τ = 3's 33% detection rate. CMC translation: median
1.4 px, p90 6.3 px, p99 53 px per frame, so a camera-motion trigger has a long
tail to aim at.

---

## 4. How a chosen frame is sent: transport techniques

| ID | Technique | Status | Expected effect |
|---|---|---|---|
| T1 | Reed-Solomon FEC on requests, reply sent twice | **done** (`--fec`) | random loss ≤2%: ~100% of frames delivered; bursty loss: 44% → 85% at 10% parity |
| T2 | Space the two reply copies in time | idea | under bursty loss, 26 of 124 lost frames lost *both* back-to-back reply copies (run D) |
| T3 | Lower JPEG quality | flag exists (`--jpeg-quality`); needs a detection cache per quality (idle machine) | fewer packets, so fewer losses and less queueing; costs detector accuracy (JPEG q90 already costs 0.8 HOTA) |
| T4 | Region-of-interest encoding | idea (Liu et al. 2019; DDS, SIGCOMM 2020 ○) | send full quality only around predicted tracks and the border band |
| T5 | Use late replies asynchronously (Glimpse active cache) | idea; **departure from Algorithm 1** | apply a late detection to the frame it was taken on, then re-run the tracking branch forward over cached frames |
| T6 | Selective retransmission (NACK) within the deadline | idea | compare against FEC: costs a round trip, but no parity bytes |

---

## 5. Analysis method (phase C): oracle labels

Before building any policy, measure which frames *needed* a detection:

1. Run the shipping config at **τ = 1** (detect every frame) with
   `--schedule-trace`. At every frame t, also record what the tracking branch
   alone would have produced (shadow mode: localise all tracks with FELNet,
   do not apply).
2. Label frame t **"detection needed"** if the detections there would change
   the state the tracking branch would have reached:
   (a) a detection unmatched by any track (a new or re-appearing object);
   (b) a track whose tracking-branch box has IoU < 0.5 with its matched detection (drift);
   (c) a confirmed track the tracking branch would have dropped.
3. Score every candidate trigger as a classifier of those labels
   (precision/recall per signal and threshold). This takes seconds per
   policy, not a full run, and tells us which signals carry information
   before anything is built.

Tool to write in phase C: `scripts/schedule_oracle.py` (shadow mode needs a
small switch in `JMDSTTracker`; it must not change outputs).

---

## 6. Evaluation protocol

**Metric pair:** HOTA against the **detection rate**, the fraction of
processed frames that requested detection (in deployment: uplink MB per
minute). A policy is better only if it sits **above the fixed-τ curve**: higher
HOTA at the same detection rate, or the same HOTA at a lower one.

| Level | Setting | Measures | Machine |
|---|---|---|---|
| Offline | `run_jmdst.py`, every frame processed | HOTA vs detection rate (Pareto curve) | any; accuracy only |
| Deployment | `run_sweep.py` real time, modelled ground, link conditions | HOTA, uplink bytes, replies on time, frames processed, latency | **idle machine only** |

Rules carried over from the project:

* Tune on **val** only; the held-out split is touched once, at the end.
* `FixedInterval` must stay byte-identical to the shipping output (diff
  against `outputs/p6_clamp`).
* Report the policy's own edge cost (ms per frame) and its parameters.
* Real-time runs must replay byte-identically
  (`verify_realtime_replay.py`); a content-driven policy is deterministic
  given the frames it processed, so the replay still applies.

---

## 7. Phases

| Phase | Work | Done when |
|---|---|---|
| A | Seam + `FixedInterval` + trace | **done**: byte-identical on val, tests pass |
| B | Baseline curve: shipping config at τ = 1…6 on val (offline) | **done** (2026-10-22): HOTA rises monotonically to τ = 1 (UAVDT 51.2, VisDrone 60.6 vs 46.6 / 51.8 at τ = 3) |
| C | Oracle labels + signal analysis (`schedule_oracle.py`) | **first pass done**: detection helps on 60–69% of tracking frames; within one video every trace signal has AUC ≤ 0.60. Frame-difference signals not yet tested. See `project_log.md` 2026-10-22 |
| D | Implement the chosen policies (P1–P3 first) | offline Pareto plot vs fixed τ |
| E | Deployment sweep: best policy × link conditions, with FEC | sweep report; one policy chosen, frozen |
| F | Held-out test once; write-up | results tables + log entry |

Phase B commands (offline; accuracy is valid on a busy machine, FPS is not):

```bat
for %t in (1 2 3 4 5 6) do python scripts/run_jmdst.py --yolo outputs/yolo_runs/retrain_aug_m_lowlr/weights/best.pt --felnet outputs/felnet_runs/full_run/best.pt --datasets uavdt visdrone --split val --conf 0.55 --no-appearance --nsa --cmc --byte --byte-low-conf 0.4 --tau %t --output-root outputs/sched/tau%t
```

(`%t` is for typing at the cmd prompt; inside a `.bat` file write `%%t`.)
