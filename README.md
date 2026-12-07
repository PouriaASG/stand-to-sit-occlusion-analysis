# How Knee Occlusion Affects Video-Based Stand-to-Sit Analysis

This two-recording case study uses MediaPipe Pose Landmarker Lite on the CPU to compare projected left knee angles and landmark visibility between the original frames and versions with synthetic knee occlusion. During the occlusion window, the mean absolute difference between the two angle estimates was **7.63°** on `adl-07` and **7.86°** on `adl-08`. All three tested visibility cutoffs (0.3, 0.5, 0.7) retained all 39 frames in each run.

See the [comparison figure](results/comparison.png), [coverage table](results/coverage.csv), [paired measurements](results/paired.csv), and [full report](REPORT.md).

## Download the dataset

Open the [official UR Fall Detection Dataset download page](https://fenix.ur.edu.pl/~mkepski/ds/uf.html). In the **Activities of Daily Living** table, use rows **07** and **08** and download these four files:

| Row | RGB data, camera 0 | Synchronization data |
|---|---|---|
| 07 | `adl-07-cam0-rgb.zip` | `adl-07-data.csv` |
| 08 | `adl-08-cam0-rgb.zip` | `adl-08-data.csv` |

Create a `data/` directory in the project root and place all four files there. Keep the RGB archives zipped so the script can read them directly. The synchronization CSVs supply frame timestamps in milliseconds. The repository includes summary results, and the original recordings are available from the dataset provider under CC BY-NC-SA 4.0.

## Set up the environment

Use Python 3.12. Run these commands in PowerShell from the project root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
```

Download [MediaPipe Pose Landmarker Lite](https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Lite/resolve/main/pose_landmarker_lite.task) and save it as `model/pose_landmarker_lite.task`. Expected SHA-256: `59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a`.

## Run

```powershell
.\.venv\Scripts\python.exe experiment.py --output outputs/experiment
```

The [experiment configuration](experiment.json) records the inclusive frame ranges, body side, intervention window, and rectangle margin. The script runs both conditions on both recordings, reads source timestamps from the dataset CSVs, and saves coverage, paired comparisons, and the intervention coordinates. Per-frame data and visual review sheets are written under `outputs/` for local inspection.

The angle is measured in image pixels at the knee, using the hip and ankle on the same side. At each threshold, all three landmarks must meet the visibility cutoff and yield a finite angle. Coverage uses every frame in the selected interval, including frames without a detected pose. The camera view is largely frontal, so the angles describe the image projection. The clean and occluded estimates are compared against each other; measuring anatomical angle error would require an independent reference.
