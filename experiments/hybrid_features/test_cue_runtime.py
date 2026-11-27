"""Cue timing edge cases: persistence, cooldown, resets and event matching."""
import unittest

import numpy as np
import pandas as pd

from cue_runtime import replay_states, step
from fog_analysis import evaluate


class CueTests(unittest.TestCase):
    def test_cooldown_and_segment_reset(self):
        p = pd.DataFrame(dict(subject=["S01"] * 8, run=["S01R01"] * 8,
            block=["a"] * 6 + ["b"] * 2, reference_block=["r"] * 8,
            time=[0, .5, 1., 1.5, 2., 2.5, 3., 3.5],
            prediction=[1, 1, 1, 0, 1, 1, 1, 1], y=[0] * 8))
        _, flags = replay_states(p)
        np.testing.assert_array_equal(p.loc[flags, "time"], [.5, 2.5, 3.5])

    def test_positive_window_does_not_guarantee_episode_cue(self):
        # The first cue precedes freezing; cooldown blocks a cue during freezing.
        p = pd.DataFrame(dict(subject=["S01"] * 3, run=["S01R01"] * 3,
            block=["a"] * 3, reference_block=["r"] * 3, time=[0., .5, 1.],
            prediction=[1, 1, 1], probability=[.9] * 3, y=[0, 0, 1],
            coverage_s=[.5] * 3, model=["test"] * 3, window_s=[4] * 3, sensors=[3] * 3))
        events = pd.DataFrame([dict(subject="S01", run="S01R01", block="r", onset=.6, offset=1.2, duration=.6)])
        audit = pd.DataFrame([dict(subject="S01", annotated_minutes=2 / 60, nonfreeze_rows=90)])
        subjects, ev, cues = evaluate(p, events, audit)
        self.assertTrue(ev.observable.iloc[0])
        self.assertFalse(ev.detected.iloc[0])
        self.assertEqual(subjects.false_cues.iloc[0], 1)
        self.assertTrue(np.isnan(ev.latency_s.iloc[0]))

    def test_exact_cooldown_boundary(self):
        self.assertFalse(step(True, 2.49, 5, .5)[2])
        self.assertTrue(step(True, 2.5, 5, .5)[2])


if __name__ == "__main__":
    unittest.main()
