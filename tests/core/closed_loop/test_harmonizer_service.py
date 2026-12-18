"""The harmonizer command mounts the server and checkpoint into a local container."""

from pathlib import Path

import pytest

from avsectester.closed_loop.harmonizer_service import (
    HARMONIZER_IMAGE, default_harmonizer_container_name, harmonizer_command,
)
from avsectester.rendering import DiffusionHarmonizer


def test_harmonizer_command(tmp_path):
    harmonizer = DiffusionHarmonizer("localhost:51061")
    checkpoint = tmp_path / "models" / "harmonizer.pt"
    command = harmonizer_command(
        harmonizer, checkpoint=checkpoint, name="harmonizer", gpu=3, network="container:renderer",
        image="local:harmonizer",
    )
    assert command[:10] == [
        "docker", "run", "-d", "--name", "harmonizer", "--network", "container:renderer",
        "--gpus", "device=3", "-e",
    ]
    mounts = [command[index + 1] for index, value in enumerate(command) if value == "--mount"]
    assert len(mounts) == 2
    script = Path(mounts[0].split("source=", 1)[1].split(",", 1)[0])
    assert script.name == "server.py" and script.is_file()
    assert mounts[0].endswith(",target=/opt/harmonizer/server.py,readonly")
    assert mounts[1] == (
        f"type=bind,source={checkpoint.parent.resolve()},target=/opt/harmonizer/models,readonly"
    )
    assert "local:harmonizer" in command
    assert command[-3:] == [
        "/opt/harmonizer/models/harmonizer.pt", "--port=51061",
        f"--checkpoint-sha256={harmonizer.checkpoint_sha256}",
    ]

    default = harmonizer_command(harmonizer, checkpoint=checkpoint, name="harmonizer", gpu=3)
    assert default[default.index("--network") + 1] == "host"
    assert HARMONIZER_IMAGE in default
    ipv6 = harmonizer_command(DiffusionHarmonizer("[::1]:51061"), checkpoint=checkpoint,
                              name="harmonizer", gpu=3)
    assert "--host=::1" in ipv6

    with pytest.raises(ValueError, match="Harmonizer network must be host or container"):
        harmonizer_command(harmonizer, checkpoint=checkpoint, name="harmonizer", gpu=3, network="none")


def test_default_harmonizer_container_name():
    assert default_harmonizer_container_name(DiffusionHarmonizer("localhost:51061")) == (
        "avsectester-harmonizer-51061"
    )
