"""Unit tests for the Undervisited Radar v2 entry.

Synthetic snapshots only: a steady grower, a weaker grower, a one-day
spike, a fading launch, a flat game, an over-25k game, and a flat week.
Run from the repo root: python3 -m unittest discover -s tests -v
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from main import rank_games  # noqa: E402


def make_game(gid, visits, daily, favorites=100, session=10.0, days=30):
    return {
        "id": gid,
        "name": "Game " + gid,
        "creator": "creator-" + gid,
        "visits": visits,
        "favorites": favorites,
        "avg_session_min": session,
        "days_since_release": days,
        "daily_visits": daily,
    }


def grower(gid="g1", visits=12000, start=250, end=1450, favorites=1200,
           session=18.0):
    step = (end - start) / 13.0
    daily = [round(start + step * i) for i in range(14)]
    return make_game(gid, visits, daily, favorites, session, days=20)


def snapshot(games):
    return {"snapshot_date": "2026-12-01", "games": games}


class TestRadar(unittest.TestCase):
    def test_steady_grower_ranks_first(self):
        snap = snapshot([
            grower("g1"),
            grower("g2", visits=8000, start=150, end=650,
                   favorites=500, session=12.0),
            make_game("g3", 10000, [300] * 14, favorites=200,
                      session=8.0, days=60),
            make_game("g4", 9000, [250] * 14, favorites=150,
                      session=7.0, days=45),
        ])
        ranked = rank_games(snap)
        self.assertIn("g1", ranked)
        self.assertEqual(ranked[0], "g1")
        self.assertIn("g2", ranked)
        self.assertLess(ranked.index("g1"), ranked.index("g2"))

    def test_one_day_spike_not_picked(self):
        daily = [200] * 13 + [9000]
        snap = snapshot([
            grower("g1"),
            make_game("g2", 11000, daily, favorites=300, session=9.0,
                      days=25),
        ])
        ranked = rank_games(snap)
        self.assertIn("g1", ranked)
        self.assertNotIn("g2", ranked)

    def test_over_25k_never_picked(self):
        snap = snapshot([
            grower("g1", visits=30000),
            grower("g2", visits=8000, start=150, end=650,
                   favorites=500, session=12.0),
        ])
        ranked = rank_games(snap)
        self.assertNotIn("g1", ranked)
        self.assertIn("g2", ranked)

    def test_flat_week_picks_nothing(self):
        snap = snapshot([
            make_game("g1", 10000, [300] * 14, favorites=200,
                      session=8.0, days=60),
            make_game("g2", 9000, [250] * 14, favorites=150,
                      session=7.0, days=45),
        ])
        self.assertEqual(rank_games(snap), [])

    def test_at_most_ten_picks(self):
        games = [grower(f"g{i}", visits=5000 + i * 100,
                        start=200, end=1200) for i in range(15)]
        ranked = rank_games(snapshot(games))
        self.assertLessEqual(len(ranked), 10)
        self.assertEqual(len(ranked), len(set(ranked)))

    def test_cli_writes_ranked_json(self):
        snap = snapshot([grower("g1"), grower("g2")])
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "in.json"
            dst = Path(td) / "out.json"
            src.write_text(json.dumps(snap))
            env = dict(os.environ)
            r = subprocess.run(
                [sys.executable, "main.py", str(src), str(dst)],
                cwd=Path(__file__).resolve().parent.parent,
                env=env, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(json.loads(dst.read_text())["ranked"][0], "g1")


if __name__ == "__main__":
    unittest.main()
