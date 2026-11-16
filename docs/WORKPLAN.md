# Workplan: continuing the project alongside the paper

Drafted 2026-11-12, after the mentor asked us to keep developing the system
while writing. Final evaluation: 2026-12-05 (23 days).

**Fallback.** The system as frozen on 2026-11-11 is backed up and committed
(`c9a4827`, shipping configuration of 2026-11-09). The report, slides, poster
and demo already describe it. Every stage below ends at a gate; if a gate is
missed, we stop there and present what is already finished.

---

## 1. What we want to add, and why

| # | Work | Why it matters |
|---|---|---|
| A | **Official benchmark splits** for VisDrone and UAVDT | Our largest stated limitation. Today our results cannot be placed beside any published tracker, because our training data contains official test sequences |
| B | **Validate our evaluation** (TrackEval cross-check; score the UAVDT toolkit's baseline trackers) | Our HOTA is our own code. A reviewer or examiner will ask whether it agrees with the standard tool |
| C | **Pedestrians** (five-class VisDrone protocol: pedestrian, car, van, truck, bus) | The protocol most UAV tracking papers report. Makes the VisDrone comparison like-for-like |
| D | **Small fixes and missing measurements** | Each closes a caveat that is now written in the report |
| E | **Accuracy improvements**, only if time remains | Raise the numbers after the protocol is settled |

A, B and C need one retraining of the detector and FELNet. They are planned
together so that we retrain once, not twice.

---

## 2. The work in stages

### Stage 0: evaluation on solid ground (no training)

| Step | What is done | Done when |
|---|---|---|
| 0.1 | Split files for the official splits: VisDrone train 56 / val 7 / test-dev 17; UAVDT train 30 / test 20, with a seeded subset of UAVDT train held out as validation | Lists written and checked against the folders on disk |
| 0.2 | Convert into a **new** data root (`data/unified_official/`), so every existing result, cache and reference stays valid | `verify_converted_dataset.py` passes |
| 0.3 | Install TrackEval; score one of our existing result folders with both tools | HOTA, DetA, AssA agree, or the difference is explained and fixed |
| 0.4 | Score the UAVDT toolkit's baseline results (SORT and others on the 20 official test sequences) with our evaluator | Our numbers match the UAVDT paper's published ones |
| 0.5 | Read the official VisDrone MOT protocol: which classes, how classes are averaged, how ignored regions are treated | One paragraph in the log, with the source |

Effort: 2 to 3 days. Risk: low. No model changes.

**Status: done on 2026-11-12** (details and numbers in `project_log.md`).

| Step | Outcome |
|---|---|
| 0.1 | Lists in `configs/splits/official/`. VisDrone 56 / 7 / 17; UAVDT 25 train, 5 held out for validation (M0501 M0702 M1002 M1006 M1202), 20 test |
| 0.2 | `data/unified_official/`: 130 sequences, 1,522,689 boxes, verification passes. `data/unified/` untouched |
| 0.3 | MOTA, IDF1, FP, FN agree with TrackEval exactly. Our HOTA was 0.01 to 0.11 too low; a second matching mode (`--hota-matching trackeval`) now agrees to three decimals. Old numbers stay as they are |
| 0.4 | 30 of the 32 published baseline rows reproduced: MOTA and IDF1 within 0.05, FP and FN within 10 boxes. The other two rows use shipped files that do not match the paper |
| 0.5 | Protocol read from the toolkit source and written down |

**What Stage 0 found that changes the stages below:**

1. **VisDrone is scored per class, and a class mistake costs twice.** A van
   reported as a car is a false positive for cars and a miss for vans. Our
   evaluator ignores class and our result files carry none. So class-aware
   output and per-class scoring (steps 2.3 and 2.4) are needed for the
   VisDrone comparison in Stage 1 already. They move to Stage 1 as steps 1.6
   and 1.7.
2. **The overall VisDrone score pools counts over classes**; it is not a mean
   of per-class scores. Cars dominate the vehicle count, so rare classes
   weigh little. On test-dev there are as many pedestrian boxes as car boxes
   (106,184 and 99,727), so adding pedestrians will weigh a lot.
3. **UAVDT's official ground truth includes trucks and buses** and leaves out
   about 35,000 partly out-of-view boxes. Our detector was trained car-only
   on UAVDT. The official root is converted with all three classes.
4. There is nothing to check a VisDrone scorer against (no shipped results,
   no MATLAB). It will be written from the toolkit source and unit-tested
   on hand-made cases; say so in the paper.

### Stage 1: retrain on the official training data, vehicles only

| Step | What is done | Notes |
|---|---|---|
| 1.1 | Export the YOLO dataset from the official train split | **Done 2026-11-12:** `data/yolo_official/`, 45,375 training and 5,815 validation images, no test split in it |
| 1.2 | Retrain YOLOv11m with the same recipe (lr0 0.0025, batch 8, strong augmentation, early stopping) | Long job, run by you overnight as `official_m_lowlr`. Night 1 of the training order below |
| 1.3 | Retrain FELNet on the official train split (50 epochs, as before) | Second overnight job |
| 1.4 | Re-sweep the confidence threshold and the BYTE band on the official validation data, one at a time | A new detector invalidates the old threshold (ARCHITECTURE.md) |
| 1.5 | Record validation results for the final configuration | **Do not touch the official test sets yet** |
| 1.6 | Write the class of each track into the result files (majority vote over the track's detections) | **Done 2026-11-12:** `run_jmdst.py --write-class`. Boxes and identities unchanged on all 13 shipping validation files |
| 1.7 | VisDrone official scoring in the evaluator: per class, ignore regions, pooled counts (`--protocol visdrone-official`) | **Done 2026-11-12.** Vehicles only for now: four of the five official classes. Checked by unit tests, not against the MATLAB toolkit |

**First measurement with the official scoring** (current detector, shipping
configuration, our old VisDrone validation split, so only a guide):

| Scoring | MOTA | IDF1 | HOTA |
|---|---:|---:|---:|
| Official rules, class ignored | 67.3 | 77.6 | 61.5 |
| Official rules, per class | 59.2 | 73.7 | 58.7 |

Class mistakes cost 8.1 MOTA. Almost all of it is vans: 40% of van boxes are
reported as cars and 31% as vans. This is the thing to watch in the night 1
detector, and a reason the class question (one detector for both datasets, or
one per dataset) may need an experiment of its own.

Effort: 3 to 4 days, mostly waiting for training. Risk: medium.

**Training order (agreed 2026-11-12; the laptop is free most nights).** One
change per night, each judged on the official validation data.

| Night | Run | Purpose |
|---|---|---|
| 1 | Detector, current recipe, input 640 (`official_m_lowlr`) | The reference point on the official data |
| 2 | FELNet on the official training split | Completes the Stage 1 system |
| 3 | Detector at input 960 or 1024 | 75% of the official UAVDT test boxes are under 32 x 32 px and a UAVDT frame is shrunk from 1024 to 640 wide. Keep only if the validation gain is worth the speed |
| 4 | Detector with UAVDT ignore regions greyed out in the training images | Vehicles inside ignore regions are visible but unlabelled, so training teaches them as background |

Night 3 was candidate E1; it moves up because of what Stage 0 showed about
object sizes. Nights 3 and 4 are skipped if nights 1 and 2 need repeating.

**Revised after night 1 (2026-11-14).** The detector was best at epoch 1 and
its 20 further epochs changed class-agnostic detection very little, so
detector runs now stop after 5 epochs without improvement instead of 20
(about a quarter of the time). FELNet trains in about an hour, not a night.
The same weights score clearly better at input 960 without retraining, and
1280 adds nothing over 960. So night 2 chains three jobs:

| Order | Job | About |
|---|---|---|
| 1 | FELNet on the official training split (`official_full_run`) | 1 h |
| 2 | Validation sweep of the night 1 detector with the new FELNet: confidence 0.25 to 0.55, input 640 and 960 (`scripts/sweep_official_val.py`) | 1.5 h |
| 3 | Detector trained at input 960 (`official_m_lowlr_960`, batch 4, patience 5) | 5 h or more |

Still open after that: ignore regions greyed out in training (old night 4),
and the class question on VisDrone (see the log entry of 2026-11-14).

**After night 2 (2026-11-15).** Gate 1 is met in substance: detector and
FELNet trained on the official data, validation numbers under the official
protocols (UAVDT MOTA 76 to 79; VisDrone per class 33 to 35, and 43 to 47 on
the six videos that are not 4K). The 960-trained detector is the current
best on VisDrone. Night 3:

| Order | Job | About |
|---|---|---|
| 1 | Threshold sweep for the 960 detector (conf 0.35, 0.45, 0.65, 0.75) | 45 min |
| 2 | Detector on VisDrone only at 960 (`official_visdrone_m_960`) | 4 to 7 h |
| 3 | Detector on UAVDT only at 960 (`official_uavdt_m_960`) | 3 h |

Job 2 tests whether the labelling of UAVDT (no van class) is what makes the
joint detector call vans cars. It also decides how pedestrians would be
added: a VisDrone-only detector can take a fifth class without the
unlabelled people in UAVDT teaching it that people are background
(decision 3 in section 5).

**VisDrone validation is reported two ways** from now on: all seven videos,
and the six that are not 4K. One 4K video holds 27% of the validation
vehicles and nothing like it is in the training or test data; where the two
numbers disagree, the six-video one decides a setting.

**After night 3 (2026-11-16): Stage 1 is complete.** Configuration: joint
detector trained at 960 (`official_m_lowlr_960`), FELNet `official_full_run`,
input 960, conf 0.55, the rest as shipped. Official validation: UAVDT MOTA
77.4, IDF1 85.7, HOTA 66.0; VisDrone, four vehicle classes scored per class,
34.7 / 58.5 / 48.3 (46.6 MOTA on the six ordinary videos). Single-dataset
detectors were tried and are not better. The predicted-box result repeats:
+8.5 MOTA and +20 IDF1 on UAVDT, +13 MOTA on VisDrone, against FELNet's box.

**The choice from here** (decision 2 of section 5 is now due):

| Path | What | Days of model work | Risk | What the paper can say |
|---|---|---|---|---|
| A | Freeze this system. Ablations, speed, then the official test sets once | 2 | Low | UAVDT like-for-like with published trackers. VisDrone on four vehicle classes, which is not the published five-class number |
| B | Add pedestrians (Stage 2), then test | 6 to 7 | High | Both benchmarks like-for-like. The VisDrone number will be lower than the four-class one |
| C | Path A, plus one or two accuracy experiments first (ignore regions greyed out, input size by frame resolution) | 4 | Medium | As A, perhaps slightly higher numbers |

Night 4 keeps A and B both open: the ablations are needed by every path, and
one five-class detector run (`official5_m_lowlr_960`) shows whether
pedestrians can be found at all and what a fifth class costs the vehicles.
The decision is taken on 17 Nov with that evidence. If B is chosen it must
start that day to reach Gate 2 on 25 Nov.

**Gate 1 (target 19 Nov).** We have a retrained system with validation
numbers on the official validation data. If not, stop and present the
frozen system; Stage 0 still improves the report (evaluation validated).

### Stage 2: pedestrians (five classes)

| Step | What is done | Notes |
|---|---|---|
| 2.1 | Add `pedestrian` to the class list and the VisDrone class map (decision on VisDrone's separate "people" class follows step 0.5) | In a third data root, `data/unified5/` |
| 2.2 | Retrain YOLOv11m with five classes | Third overnight job |
| 2.3 | **Class-aware matching**: a pedestrian track may not take a car's box | Change in `jmdst/tracking/`; unit tests first; vehicles-only output must stay byte-identical to Stage 1 when only vehicles are present |
| 2.4 | **Per-class evaluation** extended to the fifth class | Mostly done in step 1.7 |
| 2.5 | Test FELNet on pedestrians as it is; retrain with pedestrian crops only if its presence check fails on them | Pedestrian boxes are tiny for a 64 x 64 crop |
| 2.6 | Re-sweep threshold and BYTE band; check per-class detector accuracy | Vehicle accuracy must not fall noticeably |

Effort: 5 to 6 days. Risk: high. See section 4.

**Gate 2 (target 25 Nov).** Five-class validation results exist and vehicle
accuracy has not dropped by more than about one HOTA point. If not,
pedestrians go back to future work and the Stage 1 system is the final one.

### Stage 3: freeze and test once

Freeze the configuration, then run the official test sets **once**
(VisDrone test-dev, UAVDT test). Build the comparison table against trackers
published on those test sets (ByteTrack, UAVMOT, OC-SORT, FOLT, DroneMOT,
MM-Tracker, AMOT and others; each number to be checked against its own
paper before it goes into ours).

**Gate 3 (target 27 Nov).** Test numbers exist. After this date no model
work; only writing.

### Stage D: small items, done in the gaps while training runs

| Item | What | Effort |
|---|---|---|
| D1 | Repeat the on-board baseline (YOLO on the UAV) with the final tracker, so "split against on-board" becomes a like-for-like statement | One real-time run on a quiet machine |
| D2 | Fix the `edge_node.py` crash for shortened video clips | A few lines and a test |
| D3 | Rebuild the detection cache for the retrained detector, then re-run the short deployment sweep (FEC and asynchronous tables) | Half a day, quiet machine |

### Stage E: accuracy candidates, only if Gate 2 is passed early

One at a time, on validation data only, as before.

| Candidate | Idea | Expected effect |
|---|---|---|
| E1 | Detector input size 960 instead of 640 | Small vehicles and pedestrians are the main detection loss; likely the largest gain, at a clear cost in speed |
| E2 | Faster re-acquisition of a lost track (revive by overlap instead of waiting four frames) | Targets the 4 to 5 frame gap seen in the identity-switch analysis |
| E3 | Detection interval 2 as an "accuracy mode" | Known +1.4 HOTA on VisDrone validation, at 50% more detector calls |

---

## 3. Schedule

| Dates | Stage | Paper work in parallel |
|---|---|---|
| 12 to 15 Nov | Stage 0; D2 | Compile the draft on Overleaf; fix errors; fill in authors; check references |
| 15 to 19 Nov | Stage 1; D1 | Method and deployment sections are unaffected: polish them now |
| **19 Nov** | **Gate 1** | |
| 19 to 25 Nov | Stage 2 | Write the new method paragraphs (class-aware matching, per-class scoring) |
| **25 Nov** | **Gate 2** | |
| 25 to 27 Nov | Stage 3; D3 | |
| **27 Nov** | **Gate 3: model work ends** | |
| 27 Nov to 1 Dec | | Replace numbers in report, slides, poster; re-render demo clips |
| 2 to 4 Dec | | Team rehearsals, mock viva |
| 5 Dec | Final evaluation | |

This is tight. It assumes three overnight training runs go right the first
time and that sessionals do not take whole days away. Stage E is the first
thing to drop, then Stage 2.

---

## 4. Impact on the model and the project

### On the model

| Change | What changes inside the system |
|---|---|
| Official splits | Nothing in the code path. New weights for the detector and FELNet, trained on different (and more) sequences. Thresholds may move |
| Evaluation check | Possibly a small correction to our HOTA code. If so, every HOTA number we have shifts slightly, old ones included |
| Pedestrians | Detector has five outputs. Matching becomes class-aware. Evaluation becomes per-class. The Kalman noise settings, tuned for vehicles, may suit pedestrians badly. FELNet may need retraining |
| Input size 960 (if adopted) | Slower detector; the "66 / 33 FPS" figures fall |

### On the results (honest expectations, not promises)

* **The headline numbers will probably go down.** Our current 61.4 / 54.7
  HOTA are on our own split. The official test sets are harder, and trackers
  published on them report MOTA around 36 to 46 on VisDrone test-dev and 42
  to 55 on UAVDT test. Our current MOTA values (51.5 and 66.8) are unlikely
  to carry over unchanged.
* **Lower but comparable is the better position.** A smaller number that
  sits in the same table as published trackers is worth more in a paper than
  a larger number that sits alone.
* **Pedestrians will pull the VisDrone average down further.** Pedestrians
  are the hardest class (tiny, dense, erratic). The five-class score will be
  below the vehicles-only score. We can report both.
* **The findings should survive.** Overlap matching against appearance, the
  predicted box against FELNet's box, error correction and asynchronous
  detection are relative comparisons. They do not depend on which sequences
  are in the test set. The most valuable check Stage 1 can give is whether
  the predicted-box gain repeats on the official validation data.
* **A possible bad outcome:** the retrained detector is weaker on official
  validation data than expected, or pedestrians cost vehicle accuracy. The
  gates and the backup exist for this.

### On the paper

| Report section | Effect |
|---|---|
| Abstract, introduction | Headline numbers and the closing caveat change |
| Related work | Add the UAV trackers we now compare with |
| Method | Unchanged for Stage 1. For Stage 2: two short additions (class-aware matching, classes) |
| Deployment | Text unchanged; tables refreshed only if D3 is done |
| Experimental setup | Datasets and splits rewritten; metrics paragraph gains the TrackEval statement |
| Results | Test table replaced by a like-for-like one; ablations either re-run on the new validation data or kept and labelled as measured on the earlier split |
| Limitations | Three of the six items can be removed (splits, classes, metric check); a fourth (on-board baseline) with D1 |

Roughly a third of the report changes, almost all of it numbers and the
setup section. The slides and poster need the same number changes. The demo
needs the new weights and re-rendered clips; its scripts do not change.

One point to settle before writing: ablations measured on the old
validation split (Tables II to IV of the draft) stay valid as experiments,
but mixing two protocols in one paper needs care. The clean option is to
re-run the three key ablations on the official validation data during
Stage 1, which costs a few hours of offline runs and no training.

### On the project

* Three or more overnight training runs on the project laptop; no timing
  measurements can be made while they run.
* The team's study pack stays valid; file 4 (metrics and experiments) and
  the results tables need updating at the end.
* The test split discipline continues: official test sets are used once.

---

## 5. Decisions needed before starting

1. **Go or no-go on this plan.**
2. **Pedestrians: attempt Stage 2, or stop at Stage 1?** Recommendation:
   plan for it, decide at Gate 1. Stage 1 alone already removes the main
   limitation.
3. **UAVDT and pedestrians.** UAVDT has no pedestrian labels, so its images
   would teach a five-class detector that people are background. Options:
   train pedestrians from VisDrone only and mask the loss on UAVDT images, or
   accept it and measure the effect. To be decided at step 2.1.
4. **Ablations:** re-run the three key ones on the official validation data
   (recommended), or keep the existing ones with a label.
5. **Who runs the overnight training,** and on which nights the laptop is
   free.
