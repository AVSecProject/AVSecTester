"""Create owned runtime assets using external maps and the paired signal adapters."""
import argparse
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-map-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    native_map = args.native_map_directory.resolve()
    for name in ["lanelet2_map.osm", "pointcloud_map.pcd", "map_projector_info.yaml"]:
        if not (native_map / name).is_file():
            raise ValueError(f"Missing native map input: {name}")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    target = output / "map_tools/maps/Town10HD"
    target.parent.mkdir(parents=True)
    target.symlink_to(native_map, target_is_directory=True)
    source = Path(__file__).resolve().parents[1] / "assets/autoware/run"
    shutil.copytree(source, output / "run")
    print(output)


if __name__ == "__main__":
    main()
