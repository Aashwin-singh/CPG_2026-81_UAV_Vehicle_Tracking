# UAV vehicle tracking — demonstration package

Self-contained. Needs no datasets, no training, no network.

## Contents

| Path | What |
|---|---|
| `clips/*.mp4` | Raw UAV footage to run inference on live |
| `prerendered/*_tracked.mp4` | Same clips already tracked — the backup (not in the repository; menu option **R** records them) |
| `../models/` | The two trained models the demo loads: `detector_yolo11m_960.pt` (39 MB) and `felnet.pt` (17 MB) |

## One-time setup on the presentation machine

```powershell
conda env create -f environment.yml
conda activate jmdst
```

**CUDA matters.** PyPI's default `torch` is a CPU build and the demo is
unusable on it. `environment.yml` and `requirements.txt` both carry the
`--extra-index-url` that forces the GPU build. Confirm with preflight below.

## Before you present

```powershell
python scripts/preflight.py --source demo_package/clips/uavdt_M0101.mp4
```

Exits 0 only when nothing is blocking. It checks Python, the CUDA build, GPU
memory, both checkpoints, that the footage actually decodes, mains power
(a laptop on battery throttles the GPU hard), and runs 8 real frames
end-to-end.

## Running it

Start everything from the menu and follow the timed script:

```
demo_packageinal_demo.bat
```

| File | What it is |
|---|---|
| `final_demo.bat` | Numbered menu: system check, tests, link calibration, the three demos, backup |
| `DEMO_SCRIPT.md` | Who shows what, what to say, 10-minute and 5-minute versions, what to do if something fails |

The three demos behind the menu:

```powershell
python scripts/demo.py --source demo_package/clips/uavdt_M0101.mp4 --show          # tracker view
python scripts/demo_compare.py --source demo_package/clips/uavdt_M0101.mp4 --show  # base vs ours, side by side
python scripts/demo_deployment.py                                                  # four link conditions, one table
```

Keys in a video window: space = pause, `n` = next frame, `s` = slow motion,
`q` = close. The window plays at the video's own 30 frames per second
(`--speed 1`); the status box shows the real processing speed, about 53
frames per second on UAVDT on an idle machine.

| Clip | Resolution | Frames | Length |
|---|---|---:|---:|
| `uavdt_M0101.mp4` | 1024x540 | 400 | 13 s |
| `visdrone_uav0000306.mp4` | 680x382 | 420 | 14 s |
| `visdrone_uav0000308.mp4` | 1280x720 | 230 | 8 s |

Open with **uavdt_M0101**: cleanest tracking, and the clearest side-by-side
(41 identities shown by the base mode against 22 by ours).

## What the status box in the window says

* Line 2 alternates `DETECT: YOLO + overlap match` (amber) and
  `TRACK: Kalman prediction`. The detector runs on 1 frame in 3; on the other
  two the box is the motion model's prediction.
* `identities so far` counts the different track numbers shown since the
  start. A clip has no ground truth, so this is the visible stand-in for
  identity switches.
* Each box is labelled with its identity and its class (car, van, truck,
  bus); `--no-class` shows the identity only.
* The coloured line behind each vehicle is its recent path (`--trail`).
* No boxes appear for the first ~4 frames: a track is shown only once it has
  been present for N = tau + 1 = 4 frames. That is the rule, not a defect.

## If the GPU misbehaves

Menu option **F**, or play the files in `prerendered/` in any media player
and keep talking. No debugging during the demonstration.

| Fallback file | Replaces |
|---|---|
| `prerendered/uavdt_M0101_tracked.mp4`, `visdrone_*_tracked.mp4` | the tracker view |
| `prerendered/compare_uavdt_M0101.mp4` | the side-by-side |
| `prerendered/deployment_comparison.txt` | the deployment table |

They were recorded on 2026-12-04 with the final system. Menu option **R**
records them again; do that on an idle machine, because the speed shown in
the videos is measured while recording. Earlier recordings are kept in
`prerendered/old_phase1_networks/` (first-phase networks, 2026-11-11) and
`prerendered/old_august_config/` (August configuration).

## Configuration on display

The final, frozen system: YOLOv11m trained on the official training data of
both datasets at input 960 (lr0 0.0025), FELNet trained on the official
training data, IoU-only association, BYTE two-stage matching (weak band 0.1),
NSA Kalman, ECC camera-motion compensation, Kalman prediction on tracking
frames (FELNet checks presence), conf 0.55, tau 3. One configuration, both
datasets. Results: the capstone report, Chapter 5.

`--appearance`, `--no-nsa`, `--no-cmc`, `--tracking-update felnet` switch the
ablations back on if someone asks to see one live.
