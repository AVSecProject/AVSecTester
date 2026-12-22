"""Continuity guard for a one-way NDT warmup handoff, without truth input."""
import math


class ContinuityGate:
    def __init__(self, duration_s=5.0, minimum_samples=80, max_gap_s=.5, max_step_m=2.0):
        self.duration_s = duration_s
        self.minimum_samples = minimum_samples
        self.max_gap_s = max_gap_s
        self.max_step_m = max_step_m
        self.first = self.last = self.position = None
        self.count = 0

    def update(self, stamp_s, position):
        if not math.isfinite(stamp_s) or not all(math.isfinite(v) for v in position):
            self.first = self.last = self.position = None
            self.count = 0
            return False
        if self.last is not None:
            gap = stamp_s - self.last
            if gap <= 0 or gap > self.max_gap_s or math.dist(position, self.position) > self.max_step_m:
                self.first = None
                self.count = 0
        if self.first is None:
            self.first = stamp_s
        self.last = stamp_s
        self.position = tuple(position)
        self.count += 1
        return self.count >= self.minimum_samples and self.last - self.first >= self.duration_s
