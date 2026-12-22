"""Pair position and independent velocity by sensor timestamp, never arrival time."""
from collections import OrderedDict


class ExactStampPairs:
    def __init__(self, capacity=64):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.positions = OrderedDict()
        self.velocities = OrderedDict()
        self.evicted = 0
        self.last_published = -1

    def add(self, kind, stamp_ns, value):
        if kind not in ("position", "velocity"):
            raise ValueError("Unknown input kind")
        if stamp_ns <= self.last_published:
            return None
        target = self.positions if kind == "position" else self.velocities
        target[stamp_ns] = value
        if stamp_ns in self.positions and stamp_ns in self.velocities:
            pair = self.positions.pop(stamp_ns), self.velocities.pop(stamp_ns)
            self.last_published = stamp_ns
            for pending in (self.positions, self.velocities):
                for old in list(pending):
                    if old <= stamp_ns:
                        del pending[old]
                        self.evicted += 1
            return pair
        while len(target) > self.capacity:
            target.popitem(last=False)
            self.evicted += 1
        return None
