"""Differentiable PyTorch surrogate of openpilot's real deployed vision model.

openpilot ships its driving model only as ONNX + a compiled tinygrad pickle (inference-only); there
is no PyTorch source and the tinygrad pickle is not cleanly differentiable. For a white-box attack
on the model's lane-detection outputs we therefore convert the shipped `driving_vision.onnx` to a
torch `nn.Module` with onnx2torch. This keeps comma's *real* weights — verified to match the
deployed tinygrad model to ~1e-5 (see fidelity_check_*.py).

The vision model is the right (and sufficient) target: lane detection is a direct output of it,
straight from pixels:
    driving_vision.onnx: inputs img, big_img (1,12,128,256 uint8)  ->  outputs[1576] incl.
        lane_lines[117:645], lane_lines_prob[645:653], road_edges[653:917]
The policy model has no lane outputs, so it is not needed here.

Environment: a torch env with onnx2torch, e.g. conda `avsec311`:
    pip install onnx2torch "onnx<1.18"        # onnx>=1.18 pulls numpy>=2, which breaks torch 2.1
Model files are extracted from the openpilot image (see extract_model.sh).

onnx2torch 1.5.15 predates opset 20, so a few converters are registered here as runtime shims
(Gelu; Reshape with allowzero; dynamic-axes ReduceMean/ReduceL2; plus version back-fill). These are
pure additions to onnx2torch's public registry — onnx2torch itself is not modified — and the
fidelity check is the safeguard against any semantic drift.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import onnx
import onnx.defs
import torch
from torch import nn

from onnx2torch import convert
from onnx2torch.node_converters.registry import _CONVERTER_REGISTRY, OperationDescription, add_converter
from onnx2torch.node_converters.reshape import OnnxReshape
from onnx2torch.utils.common import OperationConverterResult, OnnxToTorchModule, onnx_mapping_from_node

_SHIMS_REGISTERED = False


class _OnnxGelu(nn.Module, OnnxToTorchModule):
    def __init__(self, approximate: str = "none"):
        super().__init__()
        self.approximate = approximate

    def forward(self, x):
        return nn.functional.gelu(x, approximate=self.approximate)


class _OnnxReduceDynAxes(nn.Module, OnnxToTorchModule):
    """ReduceMean/ReduceL2 with axes as a (constant) input tensor, as in opset >= 18."""

    def __init__(self, op: str, keepdims: int = 1, noop_with_empty_axes: int = 0):
        super().__init__()
        self.op = op
        self.keepdims = bool(keepdims)
        self.noop = noop_with_empty_axes

    def forward(self, x, axes=None):
        if axes is None or axes.nelement() == 0:
            if self.noop:
                return x
            dims = list(range(x.dim()))
        else:
            dims = [int(a) for a in axes.tolist()]
        if self.op == "ReduceMean":
            return torch.mean(x, dim=dims, keepdim=self.keepdims)
        return torch.norm(x, p=2, dim=dims, keepdim=self.keepdims)  # ReduceL2


def _register_shims() -> None:
    global _SHIMS_REGISTERED
    if _SHIMS_REGISTERED:
        return

    @add_converter(operation_type="Gelu", version=20)
    def _conv_gelu(node, graph):  # noqa: ANN001
        approx = node.attributes.get("approximate", "none")
        if isinstance(approx, bytes):
            approx = approx.decode()
        return OperationConverterResult(torch_module=_OnnxGelu(approx), onnx_mapping=onnx_mapping_from_node(node))

    @add_converter(operation_type="Reshape", version=19)
    def _conv_reshape(node, graph):  # noqa: ANN001  (allowzero=1 is a no-op for this model's shapes)
        return OperationConverterResult(torch_module=OnnxReshape(), onnx_mapping=onnx_mapping_from_node(node))

    def _make_reduce(op):
        def _conv(node, graph):  # noqa: ANN001
            return OperationConverterResult(
                torch_module=_OnnxReduceDynAxes(op, node.attributes.get("keepdims", 1),
                                                node.attributes.get("noop_with_empty_axes", 0)),
                onnx_mapping=onnx_mapping_from_node(node))
        return _conv

    add_converter(operation_type="ReduceMean", version=18)(_make_reduce("ReduceMean"))
    add_converter(operation_type="ReduceL2", version=18)(_make_reduce("ReduceL2"))
    _SHIMS_REGISTERED = True


def _backfill_versions(model: onnx.ModelProto) -> None:
    """Alias missing (op, since_version) converters to the nearest available lower version."""
    from collections import defaultdict

    avail: dict = defaultdict(dict)
    for desc, conv in list(_CONVERTER_REGISTRY.items()):
        avail[(desc.domain, desc.operation_type)][desc.version] = conv
    opset_ver = {i.domain: i.version for i in model.opset_import}
    for (dom, op) in {(n.domain, n.op_type) for n in model.graph.node}:
        tgt_opset = opset_ver.get(dom)
        if tgt_opset is None:
            continue
        try:
            since = onnx.defs.get_schema(op, tgt_opset, dom).since_version
        except Exception:
            since = tgt_opset
        key = OperationDescription(domain=dom, operation_type=op, version=since)
        if key in _CONVERTER_REGISTRY:
            continue
        lower = [v for v in avail[(dom, op)] if v <= since]
        if lower:
            _CONVERTER_REGISTRY[key] = avail[(dom, op)][max(lower)]


def load_vision_surrogate(onnx_path: str | Path, *, device: str = "cpu",
                          dtype: torch.dtype = torch.float32) -> nn.Module:
    """Return a differentiable torch module of driving_vision.onnx.

    forward(img, big_img) -> (1, 1576); both inputs are (1,12,128,256). They are uint8 in the real
    model, but pass them as `dtype` floats in [0,255] for a differentiable (gradient-carrying) input
    — the model's internal cast is then an identity, so results are unchanged.
    """
    _register_shims()
    model = onnx.load(str(onnx_path))
    _backfill_versions(model)
    return convert(model).to(device=device, dtype=dtype).eval()


def load_output_slices(metadata_path: str | Path) -> dict[str, slice]:
    """The driving_vision output layout, incl. lane_lines / lane_lines_prob / road_edges."""
    with open(metadata_path, "rb") as f:
        return pickle.load(f)["output_slices"]
