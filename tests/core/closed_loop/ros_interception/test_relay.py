"""The ROS relay entry point must load in the ROS image's Python environment."""

import subprocess
import sys

import pytest


def test_relay_cli_loads_in_ros_environment():
    pytest.importorskip("rclpy")
    result = subprocess.run(
        [sys.executable, "-m", "avsectester.closed_loop.ros_interception.relay", "--help"],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "--socket" in result.stdout
    assert "--configuration" in result.stdout
