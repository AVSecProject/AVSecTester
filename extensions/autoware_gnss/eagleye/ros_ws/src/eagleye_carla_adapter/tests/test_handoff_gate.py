import unittest
from eagleye_carla_adapter.handoff_gate import ContinuityGate


class HandoffGateTest(unittest.TestCase):
    def test_requires_both_duration_and_sample_count(self):
        gate = ContinuityGate(duration_s=1, minimum_samples=4, max_gap_s=2)
        self.assertFalse(gate.update(1, (0, 0, 0)))
        self.assertFalse(gate.update(2, (1, 0, 0)))
        self.assertFalse(gate.update(2.1, (1.1, 0, 0)))
        self.assertTrue(gate.update(2.2, (1.2, 0, 0)))

    def test_initialization_jump_restarts_window(self):
        gate = ContinuityGate(duration_s=.1, minimum_samples=3)
        gate.update(1, (10, 20, 0))
        gate.update(1.05, (100, 200, 0))
        self.assertFalse(gate.update(1.1, (10.2, 20, 0)))
        self.assertEqual(gate.count, 1)

    def test_gap_duplicate_and_reversed_time_restart(self):
        for t in (1.0, .9, 2.0):
            gate = ContinuityGate()
            gate.update(1, (0, 0, 0))
            self.assertFalse(gate.update(t, (0, 0, 0)))
            self.assertEqual(gate.count, 1)

    def test_nonfinite_position_clears_window(self):
        gate = ContinuityGate()
        gate.update(1, (0, 0, 0))
        self.assertFalse(gate.update(1.05, (float('nan'), 0, 0)))
        self.assertEqual(gate.count, 0)


if __name__ == '__main__':
    unittest.main()
