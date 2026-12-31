"""Convert the pinned openpilot driving ONNX models to checked TorchScript modules.

Each traced module is compared with ONNX Runtime on fixed random inputs. The shipped models
compute in float16 and the converted modules in float32, so outputs agree within a tolerance
relative to the largest ONNX output.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import math
from pathlib import Path


ONNX_TOLERANCE = 0.02
"""Largest output difference allowed, as a fraction of the largest ONNX output magnitude."""


def _conversion_tools():
    try:
        import onnx
        import onnx.defs
        from onnx2torch import convert
        from onnx2torch.node_converters.registry import (
            _CONVERTER_REGISTRY, OperationDescription, add_converter,
        )
        from onnx2torch.node_converters.reshape import OnnxReshape
        from onnx2torch.utils.common import (
            OperationConverterResult, OnnxToTorchModule, onnx_mapping_from_node,
        )
        import onnxruntime  # noqa: F401
        import torch
        from torch import nn
    except ImportError as error:
        raise RuntimeError(
            "Model conversion requires torch, onnx, onnx2torch and onnxruntime in the selected "
            "Python environment"
        ) from error

    class Gelu(nn.Module, OnnxToTorchModule):
        def __init__(self, approximate: str = "none") -> None:
            super().__init__()
            self.approximate = approximate

        def forward(self, value):
            return nn.functional.gelu(value, approximate=self.approximate)

    class ReduceAxes(nn.Module, OnnxToTorchModule):
        def __init__(self, operation: str, keepdims: int, noop: int) -> None:
            super().__init__()
            self.operation, self.keepdims, self.noop = operation, bool(keepdims), noop

        def forward(self, value, axes=None):
            if axes is None or axes.nelement() == 0:
                if self.noop:
                    return value
                dimensions = list(range(value.dim()))
            else:
                dimensions = [int(axis) for axis in axes.tolist()]
            if self.operation == "ReduceMean":
                return torch.mean(value, dim=dimensions, keepdim=self.keepdims)
            return torch.norm(value, p=2, dim=dimensions, keepdim=self.keepdims)

    class Expand(nn.Module, OnnxToTorchModule):
        """Broadcast on the input device so a CPU trace also runs on CUDA."""

        def forward(self, value, shape):
            # ONNX broadcasts in both directions, so the target may hold ones.
            target = torch.broadcast_shapes(value.shape, tuple(int(size) for size in shape))
            return torch.broadcast_to(value, target)

    @add_converter(operation_type="Gelu", version=20)
    def gelu_converter(node, graph):
        approximate = node.attributes.get("approximate", "none")
        if isinstance(approximate, bytes):
            approximate = approximate.decode()
        return OperationConverterResult(
            torch_module=Gelu(approximate), onnx_mapping=onnx_mapping_from_node(node),
        )

    @add_converter(operation_type="Reshape", version=19)
    def reshape_converter(node, graph):
        return OperationConverterResult(
            torch_module=OnnxReshape(), onnx_mapping=onnx_mapping_from_node(node),
        )

    for operation in ("ReduceMean", "ReduceL2"):
        @add_converter(operation_type=operation, version=18)
        def reduce_converter(node, graph, operation=operation):
            return OperationConverterResult(
                torch_module=ReduceAxes(
                    operation, node.attributes.get("keepdims", 1),
                    node.attributes.get("noop_with_empty_axes", 0),
                ),
                onnx_mapping=onnx_mapping_from_node(node),
            )

    def expand_converter(node, graph):
        return OperationConverterResult(
            torch_module=Expand(), onnx_mapping=onnx_mapping_from_node(node),
        )

    for version in (8, 13):
        _CONVERTER_REGISTRY[OperationDescription(
            domain="", operation_type="Expand", version=version,
        )] = expand_converter

    def convert_model(path: Path):
        model = onnx.load(str(path))
        available: dict[tuple[str, str], dict[int, object]] = defaultdict(dict)
        for description, converter in list(_CONVERTER_REGISTRY.items()):
            available[(description.domain, description.operation_type)][description.version] = converter
        versions = {item.domain: item.version for item in model.opset_import}
        for domain, operation in {(node.domain, node.op_type) for node in model.graph.node}:
            version = versions.get(domain)
            if version is None:
                continue
            try:
                since = onnx.defs.get_schema(operation, version, domain).since_version
            except Exception:
                since = version
            description = OperationDescription(domain=domain, operation_type=operation, version=since)
            if description not in _CONVERTER_REGISTRY:
                earlier = [number for number in available[(domain, operation)] if number <= since]
                if earlier:
                    _CONVERTER_REGISTRY[description] = available[(domain, operation)][max(earlier)]
        return convert(model).to(torch.float32).eval()

    return torch, convert_model


def _outputs(value) -> tuple:
    return tuple(value) if isinstance(value, (tuple, list)) else (value,)


def _trace_and_check(torch, model, example, fresh, name: str):
    traced = torch.jit.trace(model, example, check_trace=False)
    if 'Device = prim::Constant[value="cpu"]' in str(traced.inlined_graph):
        raise RuntimeError(f"{name} trace contains a fixed CPU device")
    with torch.no_grad():
        difference = max(
            float(torch.max(torch.abs(expected - actual)))
            for expected, actual in zip(_outputs(model(*fresh)), _outputs(traced(*fresh)), strict=True))
    if not math.isfinite(difference) or difference > 1e-4:
        raise RuntimeError(f"{name} trace differs from its converted model")
    return traced


def _onnx_inputs(session, generator):
    import numpy as np

    inputs = {}
    for item in session.get_inputs():
        shape = [dimension if isinstance(dimension, int) else 1 for dimension in item.shape]
        if item.type == "tensor(uint8)":
            inputs[item.name] = generator.integers(0, 256, shape, dtype=np.uint8)
        elif item.type in {"tensor(float16)", "tensor(float)"}:
            dtype = np.float16 if item.type == "tensor(float16)" else np.float32
            inputs[item.name] = (generator.standard_normal(shape) * .1).astype(dtype)
        else:
            raise RuntimeError(f"Unsupported ONNX input {item.name} of type {item.type}")
    return inputs


def _compare_with_onnx(torch, traced, path: Path, name: str) -> float:
    """Return the largest output difference from ONNX Runtime relative to its output range.

    A traced module may keep only the first outputs of its ONNX model.
    """
    import numpy as np
    import onnxruntime

    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inputs = _onnx_inputs(session, np.random.default_rng(0))
    with torch.no_grad():
        results = _outputs(traced(*(torch.as_tensor(value.astype(np.float32))
                                    for value in inputs.values())))
    relative = 0.
    for actual, expected in zip(results, session.run(None, inputs)):
        actual = actual.cpu().numpy().astype(np.float64)
        expected = np.asarray(expected, dtype=np.float64)
        if actual.shape != expected.shape:
            raise RuntimeError(f"{name} output shape {actual.shape} differs from ONNX {expected.shape}")
        scale = float(np.max(np.abs(expected)))
        relative = max(relative, float(np.max(np.abs(actual - expected))) / max(scale, 1e-12))
    if not math.isfinite(relative) or relative > ONNX_TOLERANCE:
        raise RuntimeError(f"{name} differs from its ONNX model by {relative:.3g} of the output range")
    return relative


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    """Trace both driving modules and record their input and output hashes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx-dir", type=Path, default=Path("models/openpilot"))
    parser.add_argument("--out-dir", type=Path, default=Path("models/openpilot"))
    args = parser.parse_args()
    paths = {name: args.onnx_dir / f"{name}.onnx" for name in ("driving_vision", "driving_policy")}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    torch, convert_model = _conversion_tools()
    torch.manual_seed(0)
    vision = convert_model(paths["driving_vision"])
    image = lambda: (torch.rand(1, 12, 128, 256) * 255, torch.rand(1, 12, 128, 256) * 255)
    vision_trace = _trace_and_check(torch, vision, image(), image(), "driving_vision")
    policy = convert_model(paths["driving_policy"])
    features = lambda: (
        torch.randn(1, 25, 8) * .1, torch.tensor([[1., 0.]]), torch.randn(1, 25, 512),
    )
    policy_trace = _trace_and_check(torch, policy, features(), features(), "driving_policy")
    for name, module in (("driving_vision", vision_trace), ("driving_policy", policy_trace)):
        relative = _compare_with_onnx(torch, module, paths[name], name)
        print(f"{name} matches ONNX Runtime within {relative:.2g} of its output range")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "driving_vision": args.out_dir / "driving_vision.pt",
        "driving_policy": args.out_dir / "driving_policy.pt",
    }
    for name, module in (("driving_vision", vision_trace), ("driving_policy", policy_trace)):
        temporary = outputs[name].with_suffix(".pt.tmp")
        module.save(str(temporary))
        temporary.replace(outputs[name])
    hashes = [f"{_sha256(path)}  {path.name}" for path in (*paths.values(), *outputs.values())]
    (args.out_dir / "SHA256SUMS").write_text("\n".join(hashes) + "\n")
    print("\n".join(hashes))


if __name__ == "__main__":
    main()
