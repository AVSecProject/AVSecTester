#!/usr/bin/env python3
"""Write the build.json that openpilot's manager requires at boot.

The prebuilt image ships without it (it is normally produced by the OTA updater) and without a
.git folder, so `get_build_metadata()` raises "invalid build metadata" and manager exits. The
metadata here is truthful: the commit is the pinned base image tag (see Dockerfile `FROM`), and
the version string is read from the image's own common/version.h.
"""
import argparse
import json
import pathlib
import re

# Must match the Dockerfile `FROM ghcr.io/commaai/openpilot-prebuilt:<GIT_COMMIT>` pin.
GIT_COMMIT = "90a9ef277c3253d8f2ffe77ffb824231411a8dda"
GIT_COMMIT_DATE = "2026-02-24"
BASE = pathlib.Path("/home/batman/openpilot")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=pathlib.Path, default=BASE,
                        help="openpilot checkout root (default: %(default)s)")
    base = parser.parse_args().base
    version_h = (base / "common/version.h").read_text()
    m = re.search(r'"([^"]+)"', version_h)
    version = (m.group(1) if m else version_h.strip()) or "0.0.0"
    meta = {
        "channel": "master",
        "openpilot": {
            "version": version,
            "release_notes": "",
            "git_commit": GIT_COMMIT,
            "git_commit_date": GIT_COMMIT_DATE,
            "git_origin": "https://github.com/commaai/openpilot.git",
            "build_style": "release",
        },
    }
    (base / "build.json").write_text(json.dumps(meta))
    print(f"[provision] wrote {base / 'build.json'}: version={version} commit={GIT_COMMIT[:12]}")


if __name__ == "__main__":
    main()
