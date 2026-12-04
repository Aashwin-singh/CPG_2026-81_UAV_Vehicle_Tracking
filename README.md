# Multi-Vehicle Tracking from UAV Video with Periodic Detection and Motion-Predicted Tracking Frames

Capstone project (CPG 2026-81), Department of Computer Science and Engineering,
Thapar Institute of Engineering and Technology, Patiala. December 2026.

| Team | Roll number |
|---|---|
| Aashwin Singh | 102303976 |
| Amogh Singh | 102303929 |
| Arpit Gupta | 102303659 |
| Nitin Garg | 102319105 |
| Pranshu Jain | 102303379 |

**Mentor:** Dr. Manpreet Singh, Assistant Professor

---

## What this project is

The system finds every vehicle (car, van, truck, bus) in drone video and keeps
the same identity number on it from frame to frame. It is our own tracking
system, built on the **JMDST** framework of She et al. (2026): the expensive
detector runs on only **one frame in three**, and the frames in between are
handled by a motion model and a small crop network.

Around the tracker the project adds:

* **Measured improvements to the base framework.** Box-overlap matching, a
  confidence-weighted Kalman update, camera-motion compensation, a second
  matching round for weak detections, and, the main finding, keeping the
  Kalman prediction on the frames without a detector instead of fusing the
  crop network's box. That one change cuts identity switches tenfold.
* **Evaluation under the official protocols** of the two standard UAV
  benchmarks, UAVDT and VisDrone2019-MOT, with an evaluator checked against the
  published UAVDT results and against TrackEval.
* **A deployment simulation**: the tracker on the UAV, the detector on a ground
  station, joined by an emulated radio link with delay and packet loss, plus
  Reed–Solomon error correction and asynchronous detection that keep the split
  design working.

![Base framework (left) against our system (right) on the same video and the same detections](assets/base_vs_ours.jpg)

*Same video, same detections. Left: the base framework's rule (the crop
network's box is fused into the track). Right: our system (the motion
prediction is kept). By frame 300 the left side has handed out 37 identities,
ours 21, for the same vehicles.*

The full method, every experiment and all results are in
[`deliverables/Capstone_Report.pdf`](deliverables/Capstone_Report.pdf).

## Results on the official test sets

The configuration was frozen on validation data and run once on the official
test sets, scored under each benchmark's official rules.

| Test set | MOTA | IDF1 | HOTA | ID switches | Speed |
|---|---:|---:|---:|---:|---:|
| UAVDT test (20 videos) | 51.4 | 72.5 | 55.3 | 169 | 52.8 FPS |
| VisDrone2019-MOT test-dev (17 videos, four vehicle classes) | 49.0 | 65.3 | 51.2 | 258 | 36.2 FPS |

Speed is for the whole system on one NVIDIA RTX 4070 Laptop GPU. On UAVDT the
system is second among the published trackers we compare with (Table 22 of the
report). Published VisDrone results include pedestrians, so the VisDrone
figure is not ranked against them.

## How it works

```
camera frame k ──> camera-motion compensation (ECC image alignment)
                         │
            detection frame? (k = 0, 3, 6, ...)
             │ yes                                │ no
   YOLOv11m detector                    Kalman filter predicts every track
   match boxes to tracks by overlap     FELNet checks a 64x64 crop: still there?
   (second round for weak boxes)        keep the predicted box
   update tracks; start / end tracks
             └──────────────┬─────────────────────┘
          box, identity and class of every vehicle
```

In the deployment design the whole tracker runs on the UAV and only the
detector runs on the ground station. A detection frame is compressed, sent as
UDP datagrams protected by Reed–Solomon parity packets, and the UAV keeps
tracking while it waits; when the boxes return, it rewinds to the frame they
belong to, applies them and replays.

`ARCHITECTURE.md` maps the code in detail.

## Repository layout

| Path | Contents |
|---|---|
| `jmdst/` | The system as a Python package: data formats, detector and FELNet wrappers, Kalman filter, matching, camera-motion compensation, the tracker loop, metrics (MOTA, IDF1, HOTA, official UAVDT and VisDrone rules), the link emulator, error correction and the UAV/ground nodes |
| `scripts/` | Command-line tools: data preparation, training, tracking, evaluation, the deployment simulation and the demonstration |
| `tests/` | 349 automated tests |
| `configs/` | Sequence lists of the data splits (`splits/official/` are the official ones) and sweep settings |
| `models/` | The two trained models of the final system: `detector_yolo11m_960.pt` (YOLOv11m, 39 MB) and `felnet.pt` (17 MB) |
| `demo_package/` | One-key demonstration menu (`final_demo.bat`), its script, and three short UAV clips |
| `deliverables/` | Capstone report, presentation and poster |
| `assets/` | Images for this README |

The datasets are not in the repository (see below).

## Quick start: run the demonstration

Needs an NVIDIA GPU with CUDA. Tested on Windows 11 with an RTX 4070 Laptop
GPU (8 GB). No dataset is needed for the demonstration.

1. Install the environment (Conda):

   ```
   conda env create -f environment.yml
   conda activate jmdst
   ```

   or with pip: `pip install -r requirements.txt` (the file pulls the CUDA
   build of PyTorch; the default CPU build is far too slow).

2. Check the machine:

   ```
   python scripts/preflight.py
   ```

   It checks Python, CUDA, both models, the demo clip and the power supply,
   runs a few frames end to end, and ends with `READY`.

3. Start the menu (Windows): double-click `demo_package\final_demo.bat`, or
   run it from `cmd.exe`. Every step is one key:

   | Key | Step |
   |---|---|
   | 0 | System check |
   | 1 | Automated tests |
   | 2 | Link emulator calibration |
   | 3, 4 | Live tracking on a UAVDT and a VisDrone clip |
   | 5 | Base method and ours, side by side |
   | 6, 7, 8 | Deployment over the emulated link: packet loss and delay |

   Keys in a video window: space pause, `n` next frame, `s` slow motion,
   `q` close.

   The same steps on any platform:

   ```
   python scripts/demo.py --source demo_package/clips/uavdt_M0101.mp4 --show
   python scripts/demo_compare.py --source demo_package/clips/uavdt_M0101.mp4 --show
   python scripts/demo_deployment.py
   ```

`demo_package/DEMO_SCRIPT.md` explains what each step shows.

## Reproducing the results

### 1. Get the datasets

* **VisDrone2019-MOT**: <https://github.com/VisDrone/VisDrone-Dataset>,
  "Task 4: Multi-Object Tracking": train, val and test-dev.
* **UAVDT**: <https://sites.google.com/view/grli-uavdt>,
  "UAVDT-Benchmark-M": the dataset and the DET/MOT toolkit (it holds the
  tracking ground truth).

Place them as:

```
Datasets/VisDrone_MOT/VisDrone2019-MOT-train/
Datasets/VisDrone_MOT/VisDrone2019-MOT-val/
Datasets/VisDrone_MOT/VisDrone2019-MOT-test-dev/
Datasets/UAVDT/UAV-benchmark-M/
Datasets/UAVDT/UAV-benchmark-MOTD_v1.0/
```

### 2. Convert to the common format, on the official splits

UAVDT (repeat with `--split train` and `--split val`, using `uavdt_train.txt`
and `uavdt_val.txt`):

```
python scripts/prepare_dataset.py uavdt --source-root Datasets/UAVDT --output-root data/unified_official --split test --sequence-list configs/splits/official/uavdt_test.txt --gt-source mot --all-vehicle-classes
```

VisDrone (repeat for `--split train --source-split train` and
`--split val --source-split val` with the matching lists):

```
python scripts/prepare_dataset.py visdrone --source-root Datasets/VisDrone_MOT --output-root data/unified_official --split test --source-split test-dev --sequence-list configs/splits/official/visdrone_test.txt --keep-ignore-regions
```

UAVDT has no official validation set; five training videos are held out for
validation (`configs/splits/official/uavdt_val.txt`).

### 3. Train the detector and FELNet (optional: the trained models are in `models/`)

```
python scripts/export_yolo_dataset.py --unified-root data/unified_official --output-root data/yolo_official --splits train val
python scripts/train_yolo.py --data data/yolo_official/dataset.yaml --model yolo11m.pt --epochs 150 --patience 5 --imgsz 960 --batch 4 --optimizer MuSGD --lr0 0.0025 --momentum 0.9 --warmup-bias-lr 0.0 --strong-aug --name official_m_lowlr_960
python scripts/train_felnet.py --unified-root data/unified_official --epochs 50 --steps-per-epoch 500 --name official_full_run
```

The detector takes several hours on an 8 GB GPU (batch 4 at input 960);
FELNet about an hour.

### 4. Track the test sets with the final configuration

```
python scripts/run_jmdst.py --yolo models/detector_yolo11m_960.pt --felnet models/felnet.pt --unified-root data/unified_official --datasets uavdt visdrone --split test --conf 0.55 --imgsz 960 --no-appearance --nsa --cmc --byte --byte-low-conf 0.1 --tracking-update predict --write-class --output-root outputs/official/test_final
```

### 5. Score them under the official rules

```
python scripts/evaluate.py --results outputs/official/test_final/uavdt/test --unified-root data/unified_official --dataset uavdt --split test --protocol uavdt-official --hota-matching trackeval
python scripts/evaluate.py --results outputs/official/test_final/visdrone/test --unified-root data/unified_official --dataset visdrone --split test --protocol visdrone-official --hota-matching trackeval
```

### 6. Ablations and the deployment simulation

* `scripts/sweep_official_val.py` runs the ablations on the official
  validation data (for example `--tracking-update felnet predict`, or
  `--drop nsa cmc byte`).
* `scripts/calibrate_link.py` checks the link emulator against its settings.
* `scripts/run_sim.py` runs the UAV, link and ground processes for one link
  condition; `scripts/run_sweep.py` with a file from `configs/sweeps/` runs a
  series of them.

## Tests

```
python -m unittest discover -s tests
```

349 tests: the tracker, the Kalman filter, the metrics and the official
scoring rules, the link emulator and error correction, the deployment nodes,
the data pipeline and the demonstration tools. They need no GPU and no dataset.

## Acknowledgements and sources

The tracker builds on the JMDST framework:

> J. She, Y. Liu, R. Zhou, N. Qi, "Joint multi-target detection and
> single-target tracking framework for vehicles tracking based on UAV,"
> *Aerospace Science and Technology*, vol. 171, 111625, 2026.

The datasets are UAVDT (D. Du et al., ECCV 2018) and VisDrone (P. Zhu et al.,
IEEE TPAMI 2022), used for research only under their own terms. The detector
is trained with Ultralytics YOLO11. All other sources are listed in the
report's references.

We thank our mentor, Dr. Manpreet Singh, and the Department of Computer
Science and Engineering, Thapar Institute of Engineering and Technology.
