"""Convert Autoware's camera object detector to a checked, differentiable TorchScript module.

Autoware runs this YOLOX ONNX file with TensorRT, which provides no gradients. The converted
module keeps the raw detection output of the same weights and drops the segmentation output.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.preparation.openpilot.trace_models import (
    _compare_with_onnx, _conversion_tools, _sha256, _trace_and_check,
)

MODEL_NAME = "yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls"
"""Default ``camera_2d_detector/model_path`` of Autoware 1.9.0, without its suffix."""
_INPUT_SHAPE = (1, 3, 960, 960)


def main() -> None:
    """Trace the detector, compare it with ONNX Runtime and write the module."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Autoware model data directory")
    parser.add_argument("--output", type=Path, default=Path("models/autoware") / f"{MODEL_NAME}.pt")
    args = parser.parse_args()
    source = args.data_dir / "ml_models" / "tensorrt_yolox" / f"{MODEL_NAME}.onnx"
    if not source.is_file():
        raise FileNotFoundError(source)
    torch, convert_model = _conversion_tools()
    torch.manual_seed(0)

    class Detections(torch.nn.Module):
        def __init__(self, model) -> None:
            super().__init__()
            self.model = model

        def forward(self, images):
            return self.model(images)[0]

    def example():
        return (torch.rand(_INPUT_SHAPE) * 255,)

    traced = _trace_and_check(torch, Detections(convert_model(source)), example(), example(), MODEL_NAME)
    relative = _compare_with_onnx(torch, traced, source, MODEL_NAME)
    print(f"{MODEL_NAME} matches ONNX Runtime within {relative:.2g} of its output range")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".pt.tmp")
    traced.save(str(temporary))
    temporary.replace(args.output)
    print(f"{_sha256(args.output)}  {args.output}")


if __name__ == "__main__":
    main()
