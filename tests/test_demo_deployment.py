"""Tests for the deployment demo's summary helpers (scripts/demo_deployment.py).

The four live runs need trained checkpoints and three processes; these cover
the scenario table and the numbers printed from a run's timing.json.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from jmdst.net.link import parse_netem
from scripts.demo_deployment import SCENARIOS, find_timing, format_table, summarise


class ScenarioTest(unittest.TestCase):
    def test_keys_are_unique_and_each_group_is_a_pair(self) -> None:
        self.assertEqual(len({s.key for s in SCENARIOS}), len(SCENARIOS))
        for group in ("fec", "async"):
            self.assertEqual(sum(s.group == group for s in SCENARIOS), 2)

    def test_each_pair_differs_only_on_the_edge(self) -> None:
        # Same link within a pair: the comparison is the protection, not the channel.
        for group in ("fec", "async"):
            first, second = [s for s in SCENARIOS if s.group == group]
            self.assertEqual((first.e2g, first.g2e), (second.e2g, second.g2e))
            self.assertNotEqual(first.edge_args, second.edge_args)

    def test_link_specs_are_valid_netem(self) -> None:
        for s in SCENARIOS:
            parse_netem(s.e2g)
            parse_netem(s.g2e)

    def test_the_protected_runs_switch_the_right_thing_on(self) -> None:
        by_key = {s.key: s for s in SCENARIOS}
        self.assertIn("--fec", by_key["loss_fec"].edge_args)
        self.assertNotIn("--fec", by_key["loss_plain"].edge_args)
        self.assertIn("--async", by_key["delay_async"].edge_args)
        self.assertNotIn("--async", by_key["delay_wait"].edge_args)


class SummaryTest(unittest.TestCase):
    TIMING = {
        "frames": 400, "processed": 260, "detection_frames": 87,
        "outcomes": {"ok": 80, "lost": 5, "late": 2}, "latency_ms": {"p50": 37.4, "p95": 116.4},
    }

    def test_summarise_computes_the_shares(self) -> None:
        row = summarise("some link", self.TIMING)
        self.assertEqual((row["sent"], row["ok"], row["lost"], row["late"]), (87, 80, 5, 2))
        self.assertAlmostEqual(row["on_time_pct"], 100.0 * 80 / 87)
        self.assertAlmostEqual(row["processed_pct"], 65.0)
        self.assertEqual(row["latency_p50_ms"], 37.4)

    def test_summarise_survives_a_run_that_sent_nothing(self) -> None:
        row = summarise("empty", {"frames": 0, "detection_frames": 0, "outcomes": None})
        self.assertEqual(row["on_time_pct"], 0.0)
        self.assertEqual(row["processed_pct"], 0.0)

    def test_table_has_one_line_per_run_and_shows_the_counts(self) -> None:
        text = format_table([summarise("link A", self.TIMING), summarise("link B", self.TIMING)])
        lines = text.splitlines()
        self.assertEqual(len(lines), 4)  # header, rule, two runs
        self.assertIn("80 (92%)", lines[2])
        self.assertIn("260/400 (65%)", lines[2])

    def test_find_timing_reads_the_edge_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "clip" / "some_clip"
            target.mkdir(parents=True)
            (target / "timing.json").write_text(json.dumps(self.TIMING), encoding="utf-8")
            self.assertEqual(find_timing(Path(tmp))["processed"], 260)
            with self.assertRaises(FileNotFoundError):
                find_timing(target / "missing")


if __name__ == "__main__":
    unittest.main()
