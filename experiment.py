"""Compare matched clean and knee-occluded frames from two URFD recordings."""

import argparse
import csv
import json
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from analyze import JOINTS, THRESHOLDS, frame_index, run_pose, write_csv


def make_occlusion(rows, frames_file, landmarks_file, side, window, margin):
    start, end = rows[0][1], rows[-1][1]
    frames = [frame for frame, timestamp, _ in rows
              if window[0] * (end - start) <= timestamp - start <= window[1] * (end - start)]
    with frames_file.open(newline="") as stream:
        shapes = {(int(row["width"]), int(row["height"])) for row in csv.DictReader(stream)
                  if int(row["frame"]) in frames}
    if not frames or len(shapes) != 1:
        raise ValueError("The intervention requires a nonempty window with a fixed image size")
    width, height = shapes.pop()
    with landmarks_file.open(newline="") as stream:
        points = {int(row["frame"]): (float(row["x_norm"]) * width, float(row["y_norm"]) * height)
                  for row in csv.DictReader(stream)
                  if int(row["frame"]) in frames and int(row["landmark"]) == JOINTS[side][1]}
    if set(points) != set(frames) or not np.isfinite(list(points.values())).all():
        raise ValueError("The clean run must locate the selected knee throughout the intervention window")
    x, y = zip(*points.values())
    bounds = [max(0, int(np.floor(min(x))) - margin), max(0, int(np.floor(min(y))) - margin),
              min(width - 1, int(np.ceil(max(x))) + margin),
              min(height - 1, int(np.ceil(max(y))) + margin)]
    if bounds[0] > bounds[2] or bounds[1] > bounds[3]:
        raise ValueError("The measured knee position is outside the frame")
    return {"frames": frames, "rectangle_xyxy": bounds}


def summarize(clean, occluded, affected):
    if [row[:2] for row in clean] != [row[:2] for row in occluded]:
        raise ValueError("Conditions must have identical frames and timestamps")
    affected = set(affected)
    coverage, comparisons = [], []
    for window in ("full", "intervention"):
        keep = [i for i, row in enumerate(clean) if window == "full" or row[0] in affected]
        a = np.asarray([clean[i][2:] for i in keep])
        b = np.asarray([occluded[i][2:] for i in keep])
        for threshold in THRESHOLDS:
            valid_a = np.isfinite(a[:, 0]) & (a[:, 1] >= threshold)
            valid_b = np.isfinite(b[:, 0]) & (b[:, 1] >= threshold)
            paired = valid_a & valid_b
            for condition, valid in (("clean", valid_a), ("occluded", valid_b)):
                gap = max((sum(1 for _ in group) for ok, group in groupby(valid) if not ok), default=0)
                count = int(valid.sum())
                coverage.append((window, threshold, condition, count, len(valid), 100 * count / len(valid), gap))
            comparisons.append((window, threshold, int(paired.sum()),
                                float(np.mean(b[paired, 1] - a[paired, 1])) if paired.any() else "",
                                float(np.mean(np.abs(b[paired, 0] - a[paired, 0]))) if paired.any() else ""))
    return coverage, comparisons


def plot_comparison(path, series):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(series), 2, squeeze=False, figsize=(9, 6), layout="constrained")
    for (clip, clean, occluded, mask), (angle_axis, visibility_axis) in zip(series, axes):
        marked = set(mask["frames"])
        times = [row[1] / 1000 for row in clean if row[0] in marked]
        for axis, column, label in ((angle_axis, 2, "Projected angle (°)"),
                                    (visibility_axis, 3, "Minimum visibility")):
            axis.axvspan(min(times), max(times), color="0.9", label="Intervention")
            for condition, records in (("Clean", clean), ("Occluded", occluded)):
                axis.plot([row[1] / 1000 for row in records], [row[column] for row in records],
                          label=condition, linewidth=1.5)
            axis.set(title=f"{clip} · {label}", xlabel="Clip time (s)")
            axis.grid(alpha=0.25)
        angle_axis.set_ylim(0, 185)
        visibility_axis.set_ylim(0, 1.04)
    axes[0, 0].legend(loc="lower left")
    fig.savefig(path, dpi=150, metadata={"Software": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("experiment.json"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--model", type=Path, default=Path("model/pose_landmarker_lite.task"))
    parser.add_argument("--output", type=Path, default=Path("outputs/experiment"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    coverage, paired, series = [], [], []
    interventions = {}
    for clip, settings in config["clips"].items():
        print(clip, flush=True)
        with ZipFile(args.data / f"{clip}-cam0-rgb.zip") as archive:
            rows = frame_index(archive, args.data / f"{clip}-data.csv")
            start, end = settings["start"], settings["end"]
            rows = [row for row in rows if start <= row[0] <= end]
            if [r[0] for r in rows] != list(range(start, end + 1)) or len(rows) < 2:
                raise ValueError(f"{clip}: the configured frame range is incomplete")
            options = SimpleNamespace(side=settings["side"], model=args.model)
            options.output = args.output / clip / "clean"
            options.output.mkdir(parents=True, exist_ok=True)
            print("  clean", flush=True)
            clean = run_pose(options, archive, rows)
            mask = make_occlusion(rows, options.output / "frames.csv", options.output / "landmarks.csv",
                                  options.side, config["window_fraction"], config["margin_px"])
            interventions[clip] = mask
            options.output = args.output / clip / "occluded"
            options.output.mkdir(parents=True, exist_ok=True)
            print("  occluded", flush=True)
            occluded = run_pose(options, archive, rows, mask)
        clip_coverage, clip_paired = summarize(clean, occluded, mask["frames"])
        coverage.extend((clip, *row) for row in clip_coverage)
        paired.extend((clip, *row) for row in clip_paired)
        series.append((clip, clean, occluded, mask))
    write_csv(args.output / "coverage.csv",
              ("clip", "window", "threshold", "condition", "valid_frames", "total_frames",
               "coverage_pct", "longest_gap_frames"), coverage)
    write_csv(args.output / "paired.csv",
              ("clip", "window", "threshold", "paired_frames", "mean_visibility_change",
               "mean_absolute_projected_angle_change_deg"), paired)
    (args.output / "interventions.json").write_text(json.dumps(interventions, indent=2) + "\n", encoding="utf-8")
    plot_comparison(args.output / "comparison.png", series)


if __name__ == "__main__":
    main()
