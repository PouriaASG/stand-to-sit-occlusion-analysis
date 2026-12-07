import csv
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from analyze import apply_occlusion, frame_index, knee_angle, write_analysis
from experiment import make_occlusion, summarize


class AnalysisTests(unittest.TestCase):
    def test_occlusion_only_changes_selected_pixels_and_frames(self):
        image = Image.new("RGB", (4, 4), "white")
        occlusion = {"frames": [2], "rectangle_xyxy": [1, 1, 2, 2]}
        apply_occlusion(image, 1, occlusion)
        self.assertTrue(np.all(np.asarray(image) == 255))
        apply_occlusion(image, 2, occlusion)
        expected = np.full((4, 4, 3), 255)
        expected[1:3, 1:3] = 128
        np.testing.assert_array_equal(np.asarray(image), expected)

    def test_occlusion_uses_timestamp_fraction_and_knee_bounds(self):
        rows = [(1, 0, ""), (2, 400, ""), (3, 700, ""), (4, 1000, "")]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frames, points = root / "frames.csv", root / "landmarks.csv"
            frames.write_text("frame,width,height\n2,100,100\n3,100,100\n")
            points.write_text("frame,landmark,x_norm,y_norm\n2,25,0.10,0.30\n3,25,0.20,0.40\n")
            self.assertEqual(make_occlusion(rows, frames, points, "left", [0.4, 0.7], 12),
                             {"frames": [2, 3], "rectangle_xyxy": [0, 18, 32, 52]})

    def test_paired_conditions_preserve_timestamps_and_count_missing_frames(self):
        clean = [(1, 0, 90, 0.9), (2, 33, 95, 0.9), (3, 66, 100, 0.9)]
        masked = [(1, 0, 90, 0.9), (2, 33, np.nan, np.nan), (3, 66, 80, 0.6)]
        coverage, paired = summarize(clean, masked, [2, 3])
        self.assertIn(("intervention", 0.7, "occluded", 0, 2, 0, 2), coverage)
        self.assertIn(("intervention", 0.5, 1, 0.6 - 0.9, 20), paired)
        with self.assertRaisesRegex(ValueError, "identical frames and timestamps"):
            summarize(clean, [(1, 1, 90, 0.9), *masked[1:]], [2, 3])

    def test_knee_angle_geometry(self):
        self.assertAlmostEqual(knee_angle([(1, 0), (0, 0), (0, 1)]), 90)
        self.assertAlmostEqual(knee_angle([(1, 0), (0, 0), (-1, 0)]), 180)
        self.assertTrue(np.isnan(knee_angle([(0, 0), (0, 0), (-1, 0)])))
        self.assertTrue(np.isnan(knee_angle([(np.nan, 0), (0, 0), (-1, 0)])))

    def test_csv_timestamps_match_frame_numbers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            timestamps = root / "times.csv"
            timestamps.write_text("1,0\n2,33\n")
            with ZipFile(root / "images.zip", "w") as archive:
                archive.writestr("frame-002.png", b"")
                archive.writestr("frame-001.png", b"")
                self.assertEqual(frame_index(archive, timestamps),
                                 [(1, 0, "frame-001.png"), (2, 33, "frame-002.png")])
                timestamps.write_text("1,33\n2,33\n")
                with self.assertRaisesRegex(ValueError, "strictly increase"):
                    frame_index(archive, timestamps)

    def test_coverage_counts_missing_frames_in_denominator(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_analysis(root, [(1, 0, 90, 0.9), (2, 33, np.nan, np.nan), (3, 66, 60, 0.5)])
            with (root / "coverage.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(row["valid_frames"]) for row in rows], [2, 2, 1])
            self.assertEqual([int(row["total_frames"]) for row in rows], [3, 3, 3])
            self.assertTrue((root / "knee_angle.png").is_file())


if __name__ == "__main__":
    unittest.main()
