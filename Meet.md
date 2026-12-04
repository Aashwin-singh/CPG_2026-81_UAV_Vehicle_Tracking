# Meet: briefing before meeting the professor (30 November 2026)

Final evaluation: **5 December 2026**. Days left: **1, 2, 3 and 4 December**.

Contents

1. The project in one minute
2. How the system works
3. What we changed from the base paper, and why
4. Data and how we measure
5. Results to quote
6. Where we stand against published trackers
7. New since the report draft: the overnight experiments
8. How the final work matches the March proposal
9. What is still left
10. Questions to ask the professor
11. Questions the professor may ask, with short answers
12. The four-day plan

---

## 1. The project in one minute

Drones (UAVs) are a cheap way to watch road traffic, but turning their video
into useful numbers needs **multi-object tracking**: finding every vehicle in
every frame and keeping the same identity number on it from frame to frame.
Aerial video makes this hard: vehicles are tiny (often 20 pixels wide), the
camera itself moves, and the computer on a drone is weak.

We built **our own UAV multi-vehicle tracking system on the JMDST framework**
(She *et al.*, *Aerospace Science and Technology*, 2026, our main reference).
The key idea of that framework: run the expensive object detector (YOLO) only
on **every third frame**, and follow the vehicles cheaply on the two frames in
between.

We implemented it ourselves, then improved it **one measured change at a
time**. Our main finding: on the frames without the detector, the simple
**Kalman-filter prediction** is a better position than the small crop
network's box that the base method uses. Keeping the prediction cuts identity
switches by about ten times on UAVDT.

Around the tracker we built:

* an **evaluation tool set** that follows the official rules of both
  benchmarks (UAVDT and VisDrone), checked against published numbers;
* a **deployment simulation**: tracker on the drone, detector on a ground
  station, joined by an emulated radio link with delay and packet loss, plus
  two fixes that keep it working (error correction and asynchronous
  detection);
* a **demonstration** program with a one-key menu, 349 automated tests, a
  study guide for the team, the report, slides and poster.

Always say: "our own system built on the JMDST framework", never "a
reproduction".

---

## 2. How the system works

### 2.1 The loop, one frame at a time

Every frame first goes through **camera-motion compensation**: we estimate how
the whole image shifted and rotated since the last frame (ECC image
alignment) and move every track by that amount. Without this, a turning drone
makes every vehicle look like it jumped.

Then the frame takes one of two branches:

**Detection frame (frame 0, 3, 6, ... one in three):**

1. YOLOv11m finds the vehicles (car, van, truck, bus) with a confidence score.
2. Boxes are split into **strong** (confidence 0.55 or more) and **weak**
   (0.1 to 0.55).
3. Every existing track is **predicted** forward by its Kalman filter.
4. Predictions are **matched** to strong boxes by overlap (IoU) using the
   Hungarian algorithm (the best one-to-one pairing).
5. Tracks still unmatched get a **second chance with the weak boxes** (idea
   from ByteTrack). Weak boxes can continue a track but never start one.
6. Matched tracks are **updated**; a confident box moves the track more than a
   doubtful one (confidence-weighted "NSA" update, from StrongSORT).
7. Unmatched strong boxes **start new tentative tracks**.

**Tracking frame (the other two in three), no detector:**

1. Every track is predicted forward by its Kalman filter.
2. For tracks the detector missed last time, **FELNet** (a small network that
   looks only at a 64 x 64 crop) checks whether the vehicle is still there.
3. The box we report, and keep, is **the Kalman prediction itself**. This is
   our key change (Section 3).

### 2.2 Life of a track

* A new track is **tentative**. If it is not seen again it is deleted at once
  (this removes one-off false detections).
* After being present for **4 frames** it becomes **confirmed** and is
  reported.
* A confirmed track survives up to **100 frames without a match**, so a car
  passing under a bridge keeps its number.

### 2.3 What the parts are

| Part | What it is, in plain words |
|---|---|
| YOLOv11m | The detector. A neural network that draws boxes around objects in one pass. "m" = medium size, the largest that trains on our 8 GB GPU. |
| Kalman filter | Keeps each vehicle's position and speed, predicts where it will be next frame, corrects itself when a detection arrives. |
| Hungarian algorithm | Pairs predictions with detections so the total mismatch is as small as possible. |
| ECC alignment | Estimates the camera's own motion between two frames. |
| FELNet | The base paper's small crop network. In our final system it only answers "is the vehicle still there?". |
| IoU | Intersection over union: how much two boxes overlap, 0 to 1. |

### 2.4 The deployment simulation (drone + ground station)

* Four processes on one laptop: **camera** (30 frames per second, does not
  wait), **edge** = the drone (runs the whole tracker, with limited CPU),
  **link** (emulates the radio: delay, jitter, bandwidth, packet loss, same
  model as Linux NetEm), **ground** (runs YOLO).
* Only detection frames are sent to the ground, as JPEG cut into about 54 to
  124 UDP packets. If **any** packet is lost, the whole frame is lost.
* **Problem 1, packet loss:** at just 0.5% loss, about 30% of frames fail.
  **Fix: Reed-Solomon error correction.** We send 10% extra "parity" packets;
  any lost packets up to that number can be rebuilt. Random loss up to 5% then
  costs almost nothing.
* **Problem 2, delay:** if the drone waits for each reply, at 100 ms delay no
  reply ever arrives in time and tracking stops completely. **Fix:
  asynchronous detection.** The drone keeps tracking while the request is in
  flight; when the reply arrives it **rewinds** to that frame, applies the
  detections and **replays** the frames since (idea from Glimpse). We also had
  to make the tracker's timing rules follow the real gap between detections,
  otherwise it got worse, not better.

---

## 3. What we changed from the base paper, and why

Six changes were kept, each measured on validation data alone:

1. **Bigger, better-trained detector** (YOLOv11n to YOLOv11m, lower learning
   rate 0.0025, input 960 pixels in Phase II). Biggest single gain.
2. **Match by box overlap, not appearance features.** A 16-number feature from
   a tiny crop cannot tell one car from another; overlap matching gave +7.2
   HOTA on UAVDT and less than half the identity switches.
3. **Confidence-weighted Kalman update** (NSA, from StrongSORT).
4. **Camera-motion compensation** (from StrongSORT). Worth 10 MOTA points on
   VisDrone.
5. **Second matching round for weak detections** (from ByteTrack).
6. **Keep the Kalman prediction on tracking frames** instead of fusing
   FELNet's box. Our analysis showed 94% of identity switches came from tracks
   drifting off their vehicle between detections, not from matching mistakes.
   FELNet's box (mean IoU 0.63) is less accurate than the prediction over two
   frames, and fusing it disturbs the velocity.

Also tried and **rejected** (negative results are in the report): appearance
matching, re-balancing FELNet's loss, weighted update on tracking frames,
affine camera model, choosing detection frames from on-board signals,
input 1280, one detector per dataset.

The Mamba feature predictor of the base paper could not be built on our
platform; it only serves appearance matching, which we do not use.

---

## 4. Data and how we measure

**Datasets:** UAVDT (50 videos, 1024 x 540, cars/trucks/buses) and
VisDrone2019-MOT (videos up to 4K, we use car/van/truck/bus).

**Two phases:**

* **Phase I (July to early November):** our own random split, following the
  base paper's counts. We later found that our training part contained some
  official test videos, so Phase I numbers are valid but not comparable with
  published results.
* **Phase II (mid November):** the **official** benchmark splits and the
  **official scoring rules**, detector and FELNet retrained. The official test
  sets are kept for **one single run** of the frozen system (not done yet).

**Rule we kept throughout:** tune only on validation data; touch a test set
once, after freezing.

**Metrics (say them simply):**

* **MOTA**: overall accuracy. Starts at 100% and loses points for every
  missed vehicle, false box and identity switch.
* **IDF1**: how long the correct identity is kept.
* **HOTA**: a balanced score of detection and identity quality.
* **IDs**: number of identity switches (lower is better).
* **FPS**: frames per second for the whole pipeline.
* For deployment: real-time HOTA scored against the camera clock, and the
  share of detection replies that arrive on time.

**Evaluator checked:** our scoring reproduces 30 of the 32 rows of the UAVDT
benchmark's own published table, and agrees with TrackEval (the reference
tool) to three decimals.

---

## 5. Results to quote

### Official TEST sets, single run on 30 November (the headline numbers)

| | MOTA | IDF1 | HOTA | ID switches | FPS |
|---|---:|---:|---:|---:|---:|
| UAVDT test (20 videos) | **51.4** | **72.5** | **55.3** | 169 | 52.8 |
| VisDrone test-dev (17 videos, 4 vehicle classes) | **49.0** | **65.3** | **51.2** | 258 | 36.2 |

UAVDT test is much lower than validation (77.4) because the 20 test videos
are harder (more tiny vehicles, night scenes) and the test ground truth leaves
many visible vehicles unlabelled, which count as false alarms (report
Figure 18: 10 of 22 boxes in one night frame). VisDrone test-dev is higher
than validation because it has no 4K video.

### Phase II, official validation data, official rules

| | MOTA | IDF1 | HOTA | ID switches |
|---|---:|---:|---:|---:|
| UAVDT | **77.4** | **85.7** | **66.0** | 45 |
| VisDrone (4 vehicle classes, scored per class) | **34.7** | **58.5** | **48.3** | 45 |

Why VisDrone is lower: one validation video is 4K and holds 27% of the
vehicles (without it MOTA is 46.6); vans are often reported as cars (scored
without class, MOTA would be 47.6); only 7 validation videos.

### The central finding (official validation)

| Tracking frames | UAVDT MOTA / IDF1 / IDs | VisDrone MOTA / IDF1 / IDs |
|---|---|---|
| Base method: FELNet box fused | 68.9 / 65.5 / 465 | 21.7 / 47.3 / 199 |
| Ours: Kalman prediction kept | 77.4 / 85.7 / 45 | 34.7 / 58.5 / 45 |

### Phase I held-out test (our own split)

HOTA **61.4** UAVDT and **54.7** VisDrone (42 and 59 identity switches). On
VisDrone this is above all six methods in the JMDST paper's table (different
splits, so indicative only).

### Deployment (Phase I networks)

* 0.5% packet loss, no protection: only 71% of replies on time, HOTA falls
  from 36.3 to 25.1. With 10% error correction: 100% on time, HOTA 36.6.
* 100 ms delay each way: waiting design scores **0**; asynchronous design
  still gets **34.1 / 31.5** HOTA (UAVDT / VisDrone).
* A drone without a GPU gains greatly from putting the detector on the
  ground (37.5 against 20.4 HOTA with 4 CPU cores).

### Speed

* Phase I system (input 640): 66 FPS on UAVDT, 33 on VisDrone.
* Phase II system (input 960): about 46 FPS UAVDT, 16 VisDrone (measured with
  other apps open; to be re-measured on an idle machine). VisDrone is slower
  because of its very large frames, not because of the number of vehicles.

---

## 6. Where we stand against published trackers

Published results on the **official test sets** (MOTA / IDF1, as reported by
their authors):

| Method | UAVDT test | VisDrone test |
|---|---|---|
| ByteTrack | 41.6 / 59.1 | 35.7 / 37.0 |
| OC-SORT | 47.5 / 64.9 | 39.6 / 50.4 |
| MM-Tracker | 51.4 / 68.9 | 44.7 / 58.3 |
| AMOT (2025), best we found | 55.1 / 74.7 | 46.0 / 61.4 |
| STCMOT | 49.2 / 69.8 | 41.2 / 52.0 |
| **Ours, official test (30 Nov)** | **51.4 / 72.5** | **49.0 / 65.3** (4 vehicle classes) |

(AMOT's numbers checked against its own paper, AAAI 2026.)

Say it honestly:

* **UAVDT: second among these trackers.** Same MOTA as MM-Tracker (51.4)
  with higher IDF1 (72.5 vs 68.9); only AMOT is ahead (55.1 / 74.7).
* **VisDrone: numerically highest, but not comparable.** Published numbers
  are for five classes including pedestrians; ours are four vehicle classes.
* Do not claim we beat every tracker.

---

## 7. New since the report draft: the overnight experiments (16-17 Nov)

Run on **validation data only**, not yet in the report, not yet adopted.
Baseline = the current system (UAVDT 77.4 / 85.7 / 66.0, VisDrone
34.7 / 58.5 / 48.3; MOTA / IDF1 / HOTA).

| Experiment | UAVDT MOTA / IDF1 / HOTA | VisDrone MOTA / IDF1 / HOTA | Verdict |
|---|---|---|---|
| Suppression across classes, NMS IoU 0.45 | 77.9 / 87.0 / 66.7 (IDs 19) | 35.5 / 60.0 / 49.3 | **Small win on both** |
| Report tracks after 2 or 3 frames (not 4) | 77.0-77.1 / ~84 / ~65.1 | 31.6-31.7 / ~57.7 / ~48 | Worse; keep 4 |
| Camera-motion image limited to 480 px wide | 77.4 / 85.7 / 66.0 | 34.7 / 58.3 / 48.2 | **Same accuracy, VisDrone 16 to 22 FPS** |
| Detector input 1280 | 78.3 / 86.0 / 66.8 | 30.7 / 57.0 / 48.2 | Worse on VisDrone; reject |
| Detector trained with ignore regions greyed out, conf 0.55 | 79.5 / 85.5 / 65.9 | 34.5 / 61.2 / 49.2 | Mixed |
| Same detector, conf 0.65 | 78.8 / 86.7 / 66.0 | **37.3** / 61.5 / 49.4 | **Better on both** |
| Five-class detector (with pedestrians) | stopped after 3 epochs | | Not finished |

In plain words: three small improvements are available (greyed-out
detector at 0.65, suppression across classes, smaller camera-motion image).
They were measured one at a time, **never together**. Together they might add
about 1 to 3 MOTA points on VisDrone. They do not change the overall picture
against published trackers.

---

## 8. How the final work matches the March proposal

| Proposal objective (March) | Where it is now |
|---|---|
| 1. Hybrid UAV-ground architecture that splits detection and tracking | Deployment simulation: tracker on the drone, detector on the ground, radio link emulator |
| 2. Deep-learning detection and tracking models for UAV imagery | YOLOv11m + our tracker, trained and evaluated on UAVDT and VisDrone |
| 3. Accuracy, latency and real-time efficiency in simulation | Official-rule accuracy, real-time scoring, FPS, replies on time |
| 4. Deploy the best system and document in a research paper | Demo program and report done; paper draft exists (see Section 9) |

Proposal's "relevant frame selection on the UAV" = detecting on one frame in
three (and we tested choosing frames from on-board signals: it did not help).
Proposal's "simulated WiFi/4G/5G streaming" = the link emulator.

Differences the professor may notice: the **title** changed (proposal:
"Object and Motion Detection System using Unmanned Aerial Vehicle"); the
**objectives are reworded**; roles and subjects differ (we did not know the
exact implementation in March); DOTA was not used (it has still images, no
video for tracking).

---

## 9. What is still left

| # | Item | Needs | Who |
|---|---|---|---|
| 1 | ~~Decide the final configuration~~ | Done: frozen as reported | |
| 2 | ~~Official test run, once~~ | Done 30 Nov: UAVDT 51.4 / 72.5, VisDrone 49.0 / 65.3 | |
| 3 | ~~Speed~~ | Done: 52.8 FPS UAVDT, 36.2 VisDrone (from the test run) | |
| 4 | ~~Test numbers and FPS into the report~~ | Done 30 Nov | |
| 5 | SDG and WP mapping: professor marks; then add the significance of each to the report; attach the "Project Mapping & Compliance" printout | Professor's marks | You forward, I write |
| 6 | Report data from the team: **course codes** (Table 26), **peer ratings** (Table 27), confirm Pranshu's roll number (proposal shows 102303376 and 102303379) | Team | Team |
| 7 | **Plagiarism report** (Appendix B) | Final PDF through the department's tool | You |
| 8 | **Slides** and **poster**: update with final numbers; check the poster size (the guidelines say A3 landscape, our file is A1) | Final numbers | Me, you check |
| 9 | **Video** (guidelines: names, project, university and title on screen for 10 s; modules; inputs; how to start, stop and troubleshoot; execution; final results). Not made yet | Recording | You, I write the script |
| 10 | Demo: run the preflight; re-render the fallback videos if the configuration changes | Quiet machine | You |
| 11 | Team preparation: study guide (`docs/study/`, especially `07_viva_questions.md`), one rehearsal | Team | Team |
| 12 | **Paper draft** (`report/` folder) shows as deleted in the working folder. It is safe in git (commit 355017f). Decide: restore and update, or drop | Your decision | You |
| 13 | Commit the report changes and push to GitHub | Your approval | Me |

---

## 10. Questions to ask the professor

1. **Final configuration:** freeze the system as reported now and run the test
   sets, or first add the small overnight improvements (one more day of
   validation runs and table updates)?
2. **Title:** is the new title acceptable, or must it stay as in the proposal?
3. ~~Objectives~~ Answered 1 Dec: keep the four approved objectives. The
   report now has exactly four (Section 1.7), in the proposal's order, with a
   note on where the extra work belongs.
4. **Research paper:** should we submit the paper somewhere, and is a draft
   enough for the evaluation?
5. **Poster size and format:** A3 landscape (guidelines) or A1?
6. **Results on the test sets:** is it fine to present validation numbers if
   the test numbers arrive only a day before the evaluation?
7. Anything the panel especially looks for (live demo, video, printed copies)?

---

## 11. Questions the professor may ask, with short answers

**Why detect on only one frame in three?** The detector is by far the most
expensive part. Between two detections a vehicle moves almost in a straight
line, so a motion model can carry it. On UAVDT, one in three is as accurate as
every frame (HOTA 66.0 against 65.2).

**Why is the Kalman prediction better than FELNet's box?** Over two frames
the prediction is very accurate once camera motion is removed. FELNet's box
from a 64 x 64 crop has mean IoU 0.63, so fusing it adds error and disturbs
the velocity; the track drifts and the next detection starts a new identity.

**Why not appearance features?** A tiny crop of a car gives a 16-number
feature that cannot separate similar cars. Measured: overlap matching beats
it by 7.2 HOTA on UAVDT with less than half the identity switches.

**What is new in your work?** (1) The predicted-box result with an ablation
that separates its two effects, on two datasets and two protocols. (2) A
measured set of changes to JMDST, including negative results. (3) A
deployment simulation for a periodic-detection tracker with error correction
and asynchronous detection. (4) A checked evaluator under official rules.

**Is it running on a real drone?** No. The drone, radio and ground station
are simulated on one laptop with real UDP traffic and CPU limits. Real
hardware is future work.

**Why is VisDrone so much lower?** Per-class scoring (vans called cars), one
4K video with tiny vehicles, very large frames. Without class, MOTA is 47.6;
without the 4K video, 46.6.

**How do you know your evaluation is correct?** It reproduces 30 of 32 rows
of the UAVDT benchmark's published table and matches TrackEval.

**Why simulation and not just offline numbers?** Offline numbers ignore that
the camera does not wait and the radio loses packets. Half a percent of loss
removes more accuracy than replacing the GPU with 4 CPU cores.

**What are the limits?** Vehicles only (no pedestrians), van/car confusion
on VisDrone, simulation instead of hardware, single test run still pending.

**How did the team work?** Each member took one area; a dated project log,
a staged plan, one Git repository, a study guide and explanation sessions.

---

## 12. The four-day plan (1 to 4 December, evaluation on 5 December)

The **critical path** is: decide configuration -> official test run -> put the
numbers into report, slides, poster and video. Everything else runs in
parallel.

```
Today (30 Nov)   Meet professor -> decide configuration
                        |
Day 1 (1 Dec)    [freeze] -> test run (45 min) -> idle-machine FPS (15 min)
                        |                 \
                        |                  team: course codes, peer ratings, roll no.
Day 2 (2 Dec)    numbers into report -> slides -> poster
                        |                 \
                        |                  demo preflight, fallback videos
Day 3 (3 Dec)    video recording -> final report PDF -> plagiarism check
                        |
Day 4 (4 Dec)    full rehearsal x2 -> print / backup copies -> commit and push
                        |
Eval  (5 Dec)    presentation, demo, viva
```

### Today, after the meeting (30 Nov, evening)

* Tell me the professor's decision on the configuration and the title.
* **If freezing now (recommended, safest with four days):** I prepare and
  smoke-test the test-run command tonight; you run it (about 45 minutes).
* **If adding the overnight improvements:** I prepare one validation run with
  all of them together (about 15 minutes). Adopt only if it is at least as
  good as each one alone. Then the re-run of the validation tables runs
  overnight (about 2 hours), and the test run moves to Day 1 evening.

### Day 1 (1 Dec): freeze and test

* Run the official test sets **once** with the frozen configuration.
* Measure FPS on an idle machine on mains power.
* I score the results under the official rules and write them into the log.
* Team: send course codes, peer ratings, confirm Pranshu's roll number.
* Done when: test numbers and FPS are recorded.

### Day 2 (2 Dec): report, slides, poster

* I put the test numbers, FPS and team data into the report; recompile and
  check every changed page.
* I update the slides and the poster with the final numbers (you check the
  poster size from the guidelines).
* You run the demo preflight; re-render fallback videos if the configuration
  changed.
* Done when: report has no red "TO FILL" except the plagiarism report;
  slides and poster show the final numbers.

### Day 3 (3 Dec): video and final documents

* I write a video script that follows the college guidelines; you record it
  (screen recording of the demo plus voice).
* Final report PDF; run it through the department's plagiarism tool; add the
  report to Appendix B.
* Team study session with `docs/study/` and the viva questions.
* Done when: video file, final PDF with plagiarism report.

### Day 4 (4 Dec): rehearsal and safety

* Two full rehearsals: 10 to 12 minute talk, live demo, questions.
* Backups: report PDF, slides, poster, video, demo package on a USB drive and
  in the cloud.
* Commit everything and push to GitHub (with your approval).
* Charge the laptop; run the preflight once more in the evening.
* Done when: everything is in two places and the demo has run end to end.

### If something goes wrong

* **Test run fails or is very late:** present the official validation
  numbers, clearly labelled as validation, and the Phase I held-out test.
* **Live demo fails:** menu key F plays the pre-rendered videos and shows the
  saved deployment table.
* **No time for the video:** record only the demo menu run with a short voice
  explanation; it still covers the guideline points.

---

## Appendix: SDG and WP significance (as pasted on the capstone portal, removed from the report on 3 Dec)

**SDG 9 – Industry, Innovation and Infrastructure (targets 9.1 and 9.5)**

Target 9.1 asks for reliable and resilient infrastructure, and target 9.5 for
stronger research and technological capability. The project contributes to
both. It builds a tool for monitoring road infrastructure from the air that
needs little hardware on the aircraft: the detector runs on one frame in
three, and it can be moved to a ground station while the UAV keeps tracking.
Forward error correction and asynchronous detection keep the system working
over a radio link with packet loss and delay, so the monitoring stays
reliable in poor conditions. On the official UAVDT test set the system
reaches a MOTA of 51.4 and an IDF1 of 72.5, second among the published
trackers we compared with, and all code, tests and measurements are
documented so that others can build on them.

**SDG 11 – Sustainable Cities and Communities (target 11.2)**

Target 11.2 calls for safe and sustainable transport systems and better road
safety. Managing city traffic needs measurements: vehicle counts, flows,
speeds and the paths vehicles take through junctions. Our tracker produces
exactly these, as a box and a stable identity for every vehicle in every
frame of UAV video. A UAV can be sent to a festival route, a junction under
repair or a town without a camera network, where fixed sensors do not exist.
Because the system keeps identities stable (169 identity switches over 16,592
frames of the UAVDT test set), counts and paths taken from its output are
dependable inputs for traffic planning and for making congested roads safer.

**SDG 3 – Good Health and Well-Being (target 3.6)**

Target 3.6 aims to halve deaths and injuries from road traffic accidents.
Stable vehicle tracks make it possible to notice a vehicle that has stopped
on a carriageway, a vehicle moving against the flow, or a queue building up
behind an incident, and to send help sooner. A UAV can reach the scene of an
accident faster than fixed infrastructure can be installed, and our system
lets it track every vehicle in view in real time, at 52.8 frames per second
on the UAVDT test set. The project does not build the incident alarms
themselves; it provides the reliable tracking on which such road-safety tools
depend.

**SDG 4 – Quality Education (target 4.4)**

Target 4.4 seeks more young people with relevant technical skills. The project
required the team to learn and combine fields that are usually taught
separately: deep learning and computer vision for detection, state estimation
for the Kalman filter, communication engineering for the radio link and
erasure coding, and software engineering for testing and evaluation. This
knowledge was written up in an eight-part study guide with worked examples
and shared through explanation sessions, so that every member can explain the
whole system. The work also built practical skills in Python, PyTorch, Git,
automated testing and \LaTeX that are used directly in industry.

**Technologies Used**

Deep learning for object detection (YOLOv11m), a convolutional crop network
(FELNet), Kalman filtering, the Hungarian assignment, image alignment (ECC),
UDP networking, Reed–Solomon forward error correction, network emulation,
Python, PyTorch and OpenCV.
**WP1 – Depth of knowledge required**

The problem could not be solved without in-depth knowledge from several
fields. Detecting small vehicles needed a deep convolutional detector
(YOLOv11m) trained with a corrected learning rate and strong augmentation.
Following them between detections needed state estimation: a Kalman filter
with confidence-weighted measurement noise and camera-motion compensation by
image alignment. Linking detections to tracks needed optimal assignment by
the Hungarian algorithm. Protecting the radio link needed Reed–Solomon
erasure coding over the finite field GF(2^8). Scoring needed the
definitions of the CLEAR MOT, IDF1 and HOTA metrics and the official rules of
two benchmarks, which we implemented from their definitions and checked
against published results.

**WP2 – Range of conflicting requirements**

The system had to satisfy requirements that pull against each other. Accuracy
improves when the detector runs on more frames and at a larger input size,
but each extra detection costs computing power that a small UAV does not
have, and on the ground it costs bandwidth and adds delay. Error correction
protects against packet loss but adds overhead and round-trip time. We
resolved these trade-offs by measurement: detecting on one frame in three
loses no accuracy on UAVDT (HOTA 66.0 against 65.2 for every frame), 10\%
parity removes almost all of the damage from random loss of up to 5\% at a
cost of 0.3 HOTA, and an input of 960 pixels was kept because 1280 gave
nothing more.

**WP3 – Depth of analysis required**

There was no obvious solution, and the base method's published design did not
work best on our data. Every design question was stated as a hypothesis and
tested on validation data, one change at a time, against the same system
without it. An analysis of all identity switches showed that 94\% followed
the loss of a target rather than a confusion between vehicles. This led to
the project's central finding: the camera-compensated Kalman prediction is a
better box between detections than the crop network's. Ablations then
separated the effect of fusing that box from the effect of reporting it, and
the result was confirmed on two datasets and under two scoring protocols.

**WP4 – Familiarity of issues**

The project dealt with issues that are rarely met in the tracking literature.
Most trackers run a detector on every frame, so what to do on the frames
without one had not been measured. Placing the detector on a ground station
raised new problems: a detection frame split into many UDP packets is lost if
any one packet is lost, and a reply that arrives late describes an old frame.
The tracker's own timing rules, which expect a detection every third frame,
made asynchronous detection worse until we made them follow the measured gap
between detections. None of these issues had a ready solution to copy.

**WP5 – Extent of applicable codes**

No standard or code of practice covers a multi-vehicle tracker whose detector
sits on a ground station behind a lossy radio link. Where standards exist, we
followed them: the MOTChallenge result format, the official UAVDT and
VisDrone evaluation protocols, the JPEG standard for frame compression, UDP
over IPv4 for transport, IEEE 830 for the requirements specification and
IEEE 829 for the test documentation. Everything outside them, including the
link protocol, the error-correction scheme, the asynchronous rewind-and-replay
design and the timing rules of the tracker, had to be designed by us and
justified by measurement rather than by reference to a code.

**WP6 – Extent of stakeholder involvement and conflicting requirements**

The project drew on several engineering disciplines and had to respect the
needs of different groups. Computer vision supplied the detector, control and
estimation theory the Kalman filter, communication engineering the link model
and the erasure code, and software engineering the testing discipline; the
base paper itself comes from an aerospace journal. The intended users are
traffic authorities and emergency services, who need dependable counts and
fast incident detection, while the public needs privacy: the system tracks
vehicles as numbered boxes and does not read number plates or identify
people. No external stakeholders were involved directly, so this attribute is
met only in part.

**WP7 – Interdependence**

The system is a set of interdependent parts that only work together. The
detector's errors pass into the tracker; the motion model depends on
camera-motion compensation; the matching depends on both; FELNet's role was
set by what the motion model could do; and in the split deployment the
tracker's timing rules depend on the link's delay and loss, which in turn
depend on the error-correction overhead. A change in one part could improve
or harm another, so the project was managed as a system: one change at a
time, identical output after every refactoring, and 349 automated tests
covering all parts.
