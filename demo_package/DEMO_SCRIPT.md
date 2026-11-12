# Demonstration script (final evaluation)

Everything is started from one menu, so nobody types a command in front of
the panel:

```
demo_package\final_demo.bat
```

Double-click it, or run it from cmd.exe. Press the key shown for each step.

The full demonstration takes about **10 minutes**. A **5-minute version** is
marked below: do the steps marked [5] and skip the rest.

---

## Before the panel arrives (15 minutes earlier)

| Check | Why |
|---|---|
| Laptop on mains power | On battery the GPU is throttled and everything runs at half speed |
| Close Brave, WhatsApp and other apps that use the GPU | They roughly halve the speed (measured: 55 FPS drops to 27) |
| Run menu option **0** (preflight) and read **READY** | Checks the GPU build, both model files, the clips and the power state |
| Run option **3** once and close it with `q` | Loads everything from disk once, so the real run starts quickly |
| Leave the menu open on the screen | The demo starts from here |
| Open `demo_package\prerendered\` in File Explorer in the background | The fallback, one click away |

Projector: the side-by-side window is 1808 pixels wide. If the projector is
narrower, maximise the window (it is resizable).

---

## The demonstration

Suggested speakers follow the areas of ownership in `docs/study/README.md`.
Change them to suit the team. One person operates the laptop throughout;
the others speak.

### Step 1 [5]: the tests. Menu key 1, about 20 seconds

**Speaker: member 4 (metrics and experiments)**

Expected last lines: `Ran 251 tests` and `OK`.

Say:

> Before showing results we show why they can be trusted. This runs our 251
> automated tests: the tracker, the Kalman filter, the metrics, the network
> code and the data pipeline. They run without a GPU in about 20 seconds.
> Beyond these, whenever we changed code for speed, we required the tracking
> output to stay byte-identical to a saved reference.

### Step 2: link calibration. Menu key 2, about 20 seconds

**Speaker: member 5 (deployment)**

Expected last line: `29/29 checks passed`.

Say:

> Our deployment study uses a software model of a radio link. This check
> configures the link, then measures what it actually does: delay, jitter,
> loss rate, burst length, throughput and buffer. All 29 measurements match
> their settings, so the link model can be trusted.

### Step 3 [5]: the tracker. Menu key 3, 13 seconds of video

**Speaker: member 1 (whole system)**

A window opens with a UAVDT junction. Let it play for a few seconds, then
press **space** to pause while you talk.

Point at, in this order:

1. **The second line of the panel.** It alternates between `DETECT: YOLO +
   overlap match` in amber and `TRACK: Kalman prediction` in white.
   > The detector runs on one frame in three. On the other two, each box is
   > the motion model's prediction. Press `n` a few times to step frame by
   > frame and watch the line change.
2. **The numbers on the boxes and the coloured lines behind them.**
   > Each vehicle has an identity number. The line behind it is its recent
   > path. One unbroken line in one colour is one vehicle that kept its
   > identity.
3. **The last panel line, the speed.**
   > This is the processing speed. The window plays at the video's own 30
   > frames per second; the system itself is about twice as fast.

If asked why no boxes appear in the first frames:

> A track is shown only after it has been present for four frames. That rule
> keeps one-frame false alarms off the screen.

Press **space** to resume, **q** to close.

### Step 4: a second dataset. Menu key 4, 14 seconds

**Speaker: member 2 (datasets and detector)**

> The same system with the same settings on a VisDrone street: a different
> city, a lower altitude and a moving camera. Nothing was changed between
> the two clips. The detector is YOLOv11m, trained by us on both datasets.

Press **q** to close.

### Step 5 [5]: base against ours. Menu key 5, 13 seconds of video

**Speaker: member 3 (FELNet) or member 1**

This is the most important step. Two panels show the same clip. Let it run
to about frame 200, then pause with **space**.

> Both sides get exactly the same detections and use the same matching. One
> thing differs. On the left, the small network's box is fused into the
> track on every tracking frame, as in the base framework. On the right,
> our system keeps the motion prediction.

Point at **"identities so far"** above each panel.

> Both sides are watching the same vehicles. The left side has handed out
> many more identity numbers, because it keeps losing vehicles and picking
> them up again as new ones. At the end of this clip it is 53 identities on
> the left against 31 on the right.

Point at one vehicle that has a small number on the right and a large one on
the left.

> This car still has its original low number on the right. On the left it
> has already been re-numbered. On our full test set this change cut
> identity switches from 637 to 42.

Press **q** to close.

### Step 6 [5, key 7 only]: deployment. Menu key 6, about 80 seconds

**Speaker: member 5 (deployment)**

Key 6 runs all four conditions. In the 5-minute version press **7** (the
packet-loss pair only, about 45 seconds).

While it runs, explain what is happening. Do not wait in silence.

> Now the tracker runs as it would on a drone. Three separate programs are
> exchanging real network packets: the UAV with the tracker, a link
> emulator, and a ground station with the detector. The camera delivers 30
> frames per second whether the UAV is ready or not.

When the lines `sent N (ok, lost)` scroll past during run 1:

> This link loses 2% of packets. A frame is about 150 packets and needs all
> of them, so almost every frame is lost. Look at "ok 0".

During run 2:

> The same link, but now we add 10% parity packets with a Reed-Solomon code.
> Any lost packets are rebuilt. Every reply now arrives.

During runs 3 and 4 (key 6 only):

> Here the link is slow instead: 100 milliseconds each way. When the UAV
> waits for each reply, every reply misses the deadline. In the last run the
> UAV does not wait. It keeps tracking, and when the reply arrives it
> rewinds, applies it to the right frame and replays.

When the table appears, read two columns:

| Link condition | on time | camera frames processed |
|---|---|---|
| 2% packet loss, no protection | about 0% | about 50% |
| 2% packet loss, 10% error correction | 100% | about 65% |
| 100 ms delay each way, UAV waits | 0% | 50% |
| 100 ms delay each way, asynchronous | about 98% | 100% |

> Error correction takes replies on time from nothing to all of them.
> Asynchronous detection does the same for a slow link, and the UAV no
> longer misses any camera frame.

Be exact if asked about accuracy:

> This clip has no ground truth, so this live run shows delivery, not
> accuracy. The accuracy effect is in our report: at 100 milliseconds the
> waiting design scores HOTA 0 and the asynchronous one 34.

### Step 7: close

**Speaker: member 1**

> That is the system: tracking at twice real-time speed, identities kept,
> and a deployment design that survives packet loss and delay. We are happy
> to take questions.

---

## Timing

| Step | Menu key | 10-minute version | 5-minute version |
|---|---|---|---|
| 1. Tests | 1 | 1:00 | 0:45 |
| 2. Link calibration | 2 | 1:00 | skip |
| 3. Tracker view | 3 | 2:00 | 1:15 |
| 4. Second dataset | 4 | 1:00 | skip |
| 5. Base against ours | 5 | 2:00 | 1:30 |
| 6. Deployment | 6, or 7 for short | 2:30 | 1:15 |
| 7. Close | | 0:30 | 0:15 |
| **Total** | | **10:00** | **5:00** |

Rehearse with a stopwatch at least twice. The talking takes longer than the
running.

---

## If something goes wrong

| What happens | What to do | What to say |
|---|---|---|
| A video window is very slow or jerky | Press `q`, press **F** | "We will show the same run recorded earlier." |
| The deployment run stops or hangs | Press Ctrl+C once, press **F** | "Here is the table from the same run this morning." |
| The menu itself will not start | Open `demo_package\prerendered\` and play `compare_uavdt_M0101.mp4` | The same words as step 5 |
| Tests show a failure | Do not debug. Move on to step 3 | "We will look at that afterwards; the tracker itself is next." |

Menu option **F** plays the pre-rendered side-by-side video and tracker video
and prints the saved deployment table. Never debug in front of the panel.

The pre-rendered videos show a speed of about 27 FPS in their panel, because
they were rendered while other apps were using the GPU. To render them again
at full speed, close those apps and use menu option **R** (about 2 minutes).

---

## Questions this demo tends to raise

Short answers; the full ones are in `docs/study/07_viva_questions.md`.

| Question | Answer |
|---|---|
| Is the left panel the base paper's system? | It is our implementation of the base framework's tracking-frame rule, with everything else identical to our final system. It isolates that one change. |
| Why count identities and not identity switches? | Counting switches needs ground-truth labels, which a demo clip does not have. The count of identities shown is the visible stand-in. The real numbers, 637 to 42, come from the labelled test set. |
| Is this a real drone link? | No. It is a calibrated software model on one laptop. The packets and the three programs are real; the radio is simulated. |
| Why does the UAV process only half the frames when it waits? | Each lost or late reply stalls it for the 150 ms deadline, and the camera moves on four or five frames in that time. |
| Does asynchronous detection change the result? | With full replay it gives exactly the state a zero-delay detector would have produced; we verified that offline. In the demo it uses the cheaper "coast" replay, which scored slightly better in real time. |
