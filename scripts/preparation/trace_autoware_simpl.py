"""Convert Autoware's neural motion predictor to a checked, differentiable TorchScript module.

Autoware runs this SIMPL ONNX file with TensorRT, which provides no gradients. The converted module
keeps the inputs, outputs and weights.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile

from scripts.preparation.openpilot.trace_models import (
    _compare_with_onnx, _conversion_tools, _sha256, _trace_and_check,
)

_AGENTS, _ATTRIBUTES, _PAST = 50, 12, 8
_POLYLINES, _POINTS = 300, 10
_NODES = _AGENTS + _POLYLINES


def _fold_constants(source: Path, target: Path) -> None:
    """Precompute the shapes that the model derives from its fixed input sizes.

    A trace would otherwise create these tensors on the CPU in every call.
    """
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.optimized_model_filepath = str(target)
    onnxruntime.InferenceSession(str(source), options, providers=["CPUExecutionProvider"])


def _keep_gather_on_device() -> None:
    """Replace the converter that reads scalar indices back to the CPU in every call."""
    import torch
    from onnx2torch.node_converters.registry import _CONVERTER_REGISTRY, OperationDescription
    from onnx2torch.utils.common import (
        OnnxToTorchModule, OperationConverterResult, onnx_mapping_from_node,
    )

    class Gather(torch.nn.Module, OnnxToTorchModule):
        def __init__(self, axis: int) -> None:
            super().__init__()
            self.axis = axis

        def forward(self, value, indices):
            axis = self.axis % value.dim()
            selected = value.index_select(axis, indices.reshape(-1) % value.shape[axis])
            return selected.reshape(value.shape[:axis] + indices.shape + value.shape[axis + 1:])

    def converter(node, graph):
        return OperationConverterResult(
            torch_module=Gather(node.attributes.get("axis", 0)),
            onnx_mapping=onnx_mapping_from_node(node))

    _CONVERTER_REGISTRY[OperationDescription(
        domain="", operation_type="Gather", version=13)] = converter


def main() -> None:
    """Trace the predictor, compare it with ONNX Runtime and write the module."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Autoware model data directory")
    parser.add_argument("--output", type=Path, default=Path("models/autoware/simpl.pt"))
    args = parser.parse_args()
    source = args.data_dir / "ml_models" / "simpl_prediction" / "simpl.onnx"
    if not source.is_file():
        raise FileNotFoundError(source)
    torch, convert_model = _conversion_tools()
    _keep_gather_on_device()
    torch.manual_seed(0)

    def example():
        return (torch.rand(_AGENTS, _ATTRIBUTES, _PAST), torch.rand(_POLYLINES, _POINTS, 4),
                torch.rand(_NODES, _NODES, 5) * 2 - 1)

    with tempfile.TemporaryDirectory() as directory:
        folded = Path(directory) / "simpl.onnx"
        _fold_constants(source, folded)
        model = convert_model(folded)
    traced = _trace_and_check(torch, model, example(), example(), "simpl")
    relative = _compare_with_onnx(torch, traced, source, "simpl")
    print(f"simpl matches ONNX Runtime within {relative:.2g} of its output range")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".pt.tmp")
    traced.save(str(temporary))
    temporary.replace(args.output)
    print(f"{_sha256(args.output)}  {args.output}")


if __name__ == "__main__":
    main()
