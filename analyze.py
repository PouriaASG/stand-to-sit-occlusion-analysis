"""Inspect URFD recordings and measure knee angle during a seated transition."""

import argparse
import csv
import io
import re
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw


THRESHOLDS = (0.3, 0.5, 0.7)
JOINTS = {"left": (23, 25, 27), "right": (24, 26, 28)}


def frame_index(archive, timestamps_file):
    with timestamps_file.open(newline="") as stream:
        rows = [tuple(map(int, row)) for row in csv.reader(stream)]
    images = {}
    for name in archive.namelist():
        match = re.search(r"(\d+)\.png$", name, flags=re.IGNORECASE)
        if match:
            frame = int(match[1])
            if frame in images:
                raise ValueError(f"Duplicate PNG frame {frame}")
            images[frame] = name
    numbers = [frame for frame, _ in rows]
    if not rows or numbers != sorted(images):
        raise ValueError("CSV frame numbers must match the PNG frame numbers in order")
    if any(b <= a for (_, a), (_, b) in zip(rows, rows[1:])):
        raise ValueError("CSV timestamps must strictly increase")
    return [(frame, timestamp, images[frame]) for frame, timestamp in rows]


def read_image(archive, filename):
    with Image.open(io.BytesIO(archive.read(filename))) as image:
        return image.convert("RGB")


def contact_sheet(images, path):
    tile_width, tile_height = 256, 218
    sheet = Image.new("RGB", (4 * tile_width, ((len(images) + 3) // 4) * tile_height), "white")
    draw = ImageDraw.Draw(sheet)
    for index, (frame, image) in enumerate(images):
        image.thumbnail((tile_width, tile_height - 22))
        x, y = index % 4 * tile_width, index // 4 * tile_height
        sheet.paste(image, (x, y + 22))
        draw.text((x + 5, y + 4), f"Frame {frame}", fill="black")
    sheet.save(path)


def knee_angle(points):
    points = np.asarray(points, dtype=float)
    if not np.isfinite(points).all():
        return np.nan
    thigh = points[0] - points[1]
    shin = points[2] - points[1]
    norm = np.linalg.norm(thigh) * np.linalg.norm(shin)
    if norm == 0:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(thigh @ shin / norm, -1.0, 1.0))))


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def apply_occlusion(image, frame, occlusion):
    if occlusion is not None and frame in occlusion["frames"]:
        ImageDraw.Draw(image).rectangle(occlusion["rectangle_xyxy"], fill=(128, 128, 128))


def run_pose(args, archive, rows, occlusion=None):
    import mediapipe as mp

    joints = JOINTS[args.side]
    frame_rows, landmark_rows, records, preview = [], [], [], []
    preview_indices = set(np.linspace(0, len(rows) - 1, min(8, len(rows)), dtype=int))
    if occlusion is not None:
        preview_indices.update(i for i, row in enumerate(rows) if row[0] in occlusion["frames"])
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(args.model.resolve()),
            delegate=mp.tasks.BaseOptions.Delegate.CPU,
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
    )
    started = time.perf_counter()
    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as model:
        for i, (frame, timestamp, filename) in enumerate(rows):
            image = read_image(archive, filename)
            apply_occlusion(image, frame, occlusion)
            rgb = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(image))
            result = model.detect_for_video(rgb, timestamp)
            landmarks = result.pose_landmarks[0] if result.pose_landmarks else []
            frame_rows.append((frame, timestamp, image.width, image.height, bool(landmarks)))
            angle, score = np.nan, np.nan
            if landmarks:
                for index, point in enumerate(landmarks):
                    landmark_rows.append((frame, timestamp, index, point.x, point.y, point.z,
                                          point.visibility, point.presence))
                points = [(landmarks[j].x * image.width, landmarks[j].y * image.height) for j in joints]
                angle = knee_angle(points)
                visibility = [landmarks[j].visibility for j in joints]
                if all(value is not None and np.isfinite(value) for value in visibility):
                    score = min(visibility)
            records.append((frame, timestamp, angle, score))
            if i in preview_indices:
                if landmarks and np.isfinite(points).all():
                    draw = ImageDraw.Draw(image)
                    draw.line(points, fill="gold", width=4)
                    for x, y in points:
                        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill="red")
                preview.append((frame, image))
    elapsed = time.perf_counter() - started
    write_csv(args.output / "frames.csv", ("frame", "timestamp_ms", "width", "height", "pose_detected"), frame_rows)
    write_csv(args.output / "landmarks.csv",
              ("frame", "timestamp_ms", "landmark", "x_norm", "y_norm", "z_model", "visibility", "presence"),
              landmark_rows)
    contact_sheet(preview, args.output / "pose_review.png")
    print(f"Frames: {len(rows)}, detected: {sum(row[-1] for row in frame_rows)}, elapsed: {elapsed:.2f} s")
    if not landmark_rows and occlusion is None:
        raise SystemExit("No pose detected. Check the local review images and clip selection.")
    write_analysis(args.output, records)
    return records


def write_analysis(output, records):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames, timestamps, angles, scores = map(np.asarray, zip(*records))
    masks = [np.isfinite(angles) & (scores >= threshold) for threshold in THRESHOLDS]
    write_csv(output / "knee_angle.csv",
              ("frame", "timestamp_ms", "angle_deg", "min_visibility", "valid_03", "valid_05", "valid_07"),
              zip(frames, timestamps, angles, scores, *masks))
    fig, axes = plt.subplots(3, 1, sharex=True, sharey=True, figsize=(7, 6), layout="constrained")
    coverage = []
    for axis, threshold, valid in zip(axes, THRESHOLDS, masks):
        count = int(valid.sum())
        coverage.append((threshold, count, len(valid), 100 * count / len(valid)))
        axis.plot(timestamps / 1000, np.where(valid, angles, np.nan), ".-", markersize=3)
        axis.set_title(f"Visibility ≥ {threshold:.1f} ({count}/{len(valid)} frames)", loc="left")
        axis.set_ylim(0, 185)
        axis.grid(alpha=0.25)
    fig.suptitle("Knee angle during stand-to-sit")
    fig.supylabel("Projected knee angle (degrees)")
    axes[-1].set_xlabel("Time from clip start (seconds)")
    fig.savefig(output / "knee_angle.png", dpi=150)
    plt.close(fig)
    write_csv(output / "coverage.csv", ("threshold", "valid_frames", "total_frames", "coverage_pct"), coverage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", choices=["adl-07", "adl-08"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--model", type=Path, default=Path("model/pose_landmarker_lite.task"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--start", type=int)
    parser.add_argument("--end", type=int)
    parser.add_argument("--side", choices=JOINTS)
    args = parser.parse_args()
    if not args.preview and (
        args.start is None or args.end is None or args.start > args.end or args.side is None
    ):
        parser.error("analysis requires --start, --end and --side")
    args.output.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.data / f"{args.clip}-cam0-rgb.zip") as archive:
        rows = frame_index(archive, args.data / f"{args.clip}-data.csv")
        if args.preview:
            indices = np.linspace(0, len(rows) - 1, min(24, len(rows)), dtype=int)
            contact_sheet([(rows[i][0], read_image(archive, rows[i][2])) for i in indices],
                          args.output / f"{args.clip}_review.png")
        else:
            selected = [row for row in rows if args.start <= row[0] <= args.end]
            if not selected or (selected[0][0], selected[-1][0]) != (args.start, args.end):
                parser.error("the requested frame range is outside the clip")
            run_pose(args, archive, selected)


if __name__ == "__main__":
    main()
