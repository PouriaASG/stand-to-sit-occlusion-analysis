# Knee occlusion and visibility thresholds during stand-to-sit

## Question

Does a landmark visibility cutoff flag frames whose projected knee angle changes when the knee area is partially covered?

## Data and method

We used camera 0 of two activities of daily living recordings from the [UR Fall Detection Dataset](https://fenix.ur.edu.pl/~mkepski/ds/uf.html). Manual review marked the descent and settling intervals: frames 102–140 (3.354–4.617 s) for `adl-07` and 113–151 (3.713–4.992 s) for `adl-08`. The two recordings are analyzed as two trials, without assuming independent participants.

On Windows x64, MediaPipe Pose Landmarker Lite 1.3.0 ran in video mode on a CPU with Python 3.12.8. For each clip, we processed the original frames and replayed the same frame sequence and timestamps with a fixed gray rectangle applied from 40% to 70% of the selected interval. The rectangle encloses the trajectory of the left knee predicted in the clean run during that interval, with a 12-pixel margin. Review frames confirmed that the rectangle covered the visible knee area. Each model run began with fresh tracking state.

The angle is calculated in image pixels at the left knee using the left hip and ankle. A frame passes a cutoff if the angle is finite and all three landmarks meet the minimum visibility. Coverage uses all frames in the relevant interval. Paired differences use frames that pass the same cutoff in both conditions.

## Results

The model detected a pose in all 39 frames of each run. All three cutoffs (0.3, 0.5, 0.7) retained all 39 frames per run and all 11 frames per intervention window. The longest gap was zero frames in every case.

| Clip | Covered frames | Mean visibility change during occlusion | Mean absolute projected angle change during occlusion |
|---|---:|---:|---:|
| adl-07 | 118–128 | −0.0024 | 7.63° |
| adl-08 | 129–139 | −0.0028 | 7.86° |

Visibility change is occluded minus clean, using the minimum of the hip, knee and ankle visibility scores. A second complete run reproduced the result tables and comparison plot byte for byte. The [coverage table](results/coverage.csv), [paired measurements](results/paired.csv), and [intervention coordinates](results/interventions.json) provide the full breakdown.

![Clean and occluded projected knee angles and visibility for both clips](results/comparison.png)

## Interpretation and limitations

In these trials the visibility score remained high enough for every tested cutoff, even though the angle estimate shifted. Threshold coverage therefore missed the measured sensitivity to occlusion. The clean estimate is only a comparison reference, so the shifts do not measure error against the true angle. The frontal view can hide anatomical flexion in the image projection. The synthetic rectangle, shared camera setup, and small sample limit generalization to natural occlusions and other recordings.
