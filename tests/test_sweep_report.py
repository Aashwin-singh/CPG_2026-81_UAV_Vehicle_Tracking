"""The sweep report renders tables and charts from a results.csv (scripts/sweep_report.py)."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from scripts.run_sweep import RESULT_FIELDS
from scripts.sweep_report import main


def _row(run: str, groups: str, **extra) -> dict:
    row = dict.fromkeys(RESULT_FIELDS, "")
    row.update(run=run, groups=groups, edge="e4", detector="ground", dataset="uavdt", HOTA=30.0, MOTA=10.0,
               IDF1=40.0, IDs=5, frames=100, processed=60, replies_ok_pct=90.0, rtt_p50_ms=58.0,
               latency_p50_ms=70.0, edge_cores_used=3.5, cache_misses=0)
    row.update(extra)
    return row


class SweepReportTests(unittest.TestCase):
    def test_report_with_bursty_loss_and_fec_overlay(self) -> None:
        rows = [
            _row("loss_none", "loss="),
            _row("loss_2pct", "loss=2%"),
            _row("loss_ge", "loss=gemodel 1% 25% fec=0"),  # a value with spaces, followed by another group
            _row("loss_fec_ge", "loss_fec=gemodel 1% 25% fec=0.1 deadline=150"),
            _row("loss_fec_2pct", "loss_fec=2%"),
            _row("fec_0p2", "fec=0.2"),
            _row("deadline_100", "deadline=100"),
            _row("hardware_gpu", "hardware=gpu"),
            _row("onboard_gpu", "onboard=gpu", detector="onboard", replies_ok_pct=""),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp) / "results.csv"
            with open(results, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            self.assertEqual(main(["--results", str(results), "--out", str(Path(tmp) / "report")]), 0)
            md = (Path(tmp) / "report" / "report.md").read_text(encoding="utf-8")
            for png in ("loss.png", "fec.png", "deadline.png", "hardware.png"):
                self.assertTrue((Path(tmp) / "report" / png).exists(), png)
        self.assertIn("With FEC", md)
        self.assertIn("bursty (gemodel 1% 25%)", md)
        self.assertIn("Onboard design", md)


if __name__ == "__main__":
    unittest.main()
