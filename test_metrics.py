"""CPU-only regression checks. Synthetic landmark data, never experimental results."""

import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from pipeline import dump, table, save
from evaluate import measures, evaluate
from summary import summarize
from ex_all_kb import ROOT, parse, settings, maps_for


class EvalTests(unittest.TestCase):
    def test_observed_positions(self):
        # A measured 252 mm span must not be scaled to 250.
        q, _, drift = measures(
            {0: (10, 0), 1: (21, 0), 10: (111, 0), 250: (2530, 0)}, 250, 0.1
        )
        self.assertAlmostEqual(q["relative_pct"], 0.8)
        self.assertAlmostEqual(q["10mm"]["mae"], 0.1)
        self.assertEqual(q["1mm"]["n"], 1)
        self.assertAlmostEqual(drift[-1]["error_mm"], 2)

    def test_missing_endpoint_and_break(self):
        for pts in ({0: (2, 0), 1: (12, 0), 3: (32, 0)}, {0: (2, 0), 250: (2502, 1)}):
            q, _, _ = measures(pts, 250, 0.1)
            self.assertIsNone(q["length_mm"])
            self.assertIsNone(q["10mm"]["mae"])

    def test_geometry_and_center(self):
        a = parse(
            ["file.mp4", "--metric", "--speed", "60", "--center-rc", "522", "951"]
        )
        model, angle, ev, lo = settings(a)
        self.assertEqual(a.center, [951, 522])
        maps, info = maps_for(a, (1080, 1920, 3), np.array(a.center), 30, angle, lo)
        self.assertEqual(set(maps), {"legacy", "matched_band", "gmcr_kb"})
        self.assertEqual(maps["gmcr_kb"][0].shape, (1000, 36))
        self.assertAlmostEqual(info["delta_mm"] * info["columns"], 2.0)

    def test_auto_and_common(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            cfg = dict(
                eval=json.loads((ROOT / "ruler.json").read_text()),
                theta_start_turn=0,
                diameter_mm=17.73,
            )
            # A ruler with 251 ticks spaced 10 pixels apart.
            img = np.zeros((1000, 2540, 3), np.uint8)
            for i in range(251):
                img[350 if i % 5 == 0 else 390 : 520, 20 + i * 10] = 240
            for method in ("gmcr_kb", "legacy"):
                d = root / method
                d.mkdir()
                save(d / "panorama.png", img)
                dump(d / "config.json", cfg)
                meta = dict(
                    file="synthetic",
                    scale_status="test",
                    method=method,
                    mode="gmcr_metric",
                    speed=30,
                    segments=1,
                    mm_px=0.1,
                    input_frames=255,
                    fps=30,
                    frames=[0, 255],
                    center_rc=[522, 951],
                    width=1000,
                    metrics=dict(
                        total_ms=1.0, fps_equiv=1000.0, p95_ms=1.2, std_ms=0.2
                    ),
                )
                dump(d / "meta.json", meta)
                table(
                    d / "offsets.csv",
                    [
                        dict(
                            frame=i,
                            slit_gray=0,
                            x=10 * i,
                            segment=0,
                            reset=0,
                            total_ms=1,
                        )
                        for i in range(255)
                    ],
                )
                table(d / "ownership.csv", [dict(begin=0, end=2540, roll=0, segment=0)])
                q = evaluate(d)
                self.assertEqual(q["length_mm"], 250.0)
                self.assertEqual(q["1mm"]["n"], 250)
                self.assertEqual(q["10mm"]["n"], 25)
                self.assertEqual(q["1mm"]["mae"], 0.0)
            manual = root / "corrected.csv"
            table(
                manual, [dict(id_mm=i, x_px=20 + 10 * i) for i in range(251) if i != 1]
            )
            evaluate(root / "legacy", manual)
            rows = summarize([root], root)
            self.assertEqual(len(rows), 2)
            from evaluate import read

            for r in read(root / "common_intervals.csv"):
                self.assertEqual(int(r["n"]), 248 if r["pitch_mm"] == "1" else 25)
            self.assertTrue((root / "summary.xlsx").exists())


if __name__ == "__main__":
    unittest.main()
