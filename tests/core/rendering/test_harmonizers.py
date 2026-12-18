"""Harmonizers preserve image geometry and honour their calculation and service contracts."""
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from socket import socket
from threading import Thread
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest
import torch

from avsectester.rendering import ClassicHarmonizer, DiffusionHarmonizer, ExposureHarmonizer, PCTNetHarmonizer


@pytest.mark.parametrize(("reference", "reference_linear"), [("ring", .2), ("under", .1)])
def test_harmonize_tensor(reference, reference_linear):
    mask = torch.zeros(9, 9, dtype=torch.bool)
    mask[3:6, 3:6] = True
    background = torch.full((3, 9, 9), .4845292045)  # linear .2
    background[:, mask] = .3491902126  # linear .1
    composite = background.clone()
    composite[:, mask] = .6651850846  # linear .4
    composite[:, 0, 0] = torch.tensor((.9, .8, .7))
    harmonizer = ExposureHarmonizer(reference, ring_px=1, gain_range=(.1, 2.), feather_sigma=0.)
    gain = reference_linear / (.4 + 1e-6)
    result = harmonizer.harmonize_tensor(composite, mask, background, composite)
    expected = 1.055 * (.4 * gain) ** (1 / 2.4) - .055
    torch.testing.assert_close(result[:, mask], torch.full((3, 9), expected))
    torch.testing.assert_close(result[:, ~mask], composite[:, ~mask], atol=0, rtol=0)
    # The nominal composite alone sets the gain. Only the composite receives it.
    nominal = composite.clone()
    nominal[:, mask] = .4845292045  # linear .2
    nominal_gain = reference_linear / (.2 + 1e-6)
    result = harmonizer.harmonize_tensor(composite, mask, background, nominal)
    expected = 1.055 * (.4 * nominal_gain) ** (1 / 2.4) - .055
    torch.testing.assert_close(result[:, mask], torch.full((3, 9), expected))


def test_feathering():
    mask = torch.zeros(9, 9, dtype=torch.bool)
    mask[2:7, 2:7] = True
    background = torch.full((3, 9, 9), .2)
    composite = torch.full((3, 9, 9), .8)
    harmonizer = ExposureHarmonizer(reference="under", gain_range=(.5, .5), feather_sigma=1.)
    sharp = replace(harmonizer, feather_sigma=0.).harmonize_tensor(composite, mask, background, composite)
    feathered = harmonizer.harmonize_tensor(composite, mask, background, composite)
    torch.testing.assert_close(feathered[:, ~mask], composite[:, ~mask], atol=0, rtol=0)
    assert torch.all(feathered[:, mask] < sharp[:, mask])
    assert torch.all(feathered[:, mask] > background[:, mask])
    assert torch.all(feathered[:, 4, 4] > feathered[:, 2, 2])
    tiny = torch.ones((1, 1), dtype=torch.bool)
    assert torch.isfinite(harmonizer.harmonize_tensor(
        composite[:, :1, :1], tiny, background[:, :1, :1], composite[:, :1, :1])).all()

    # This blur rounds some interior weights above one. Zero adjusted channels over a white
    # background then fall below zero unless the feathered blend stays convex.
    mask = torch.zeros(40, 40, dtype=torch.bool)
    mask[1:-1, 1:-1] = True
    composite = torch.zeros(3, 40, 40)
    composite[0] = 1.
    background = torch.ones(3, 40, 40)
    feathered = replace(harmonizer, gain_range=(1., 1.), feather_sigma=4.4).harmonize_tensor(
        composite, mask, background, composite)
    assert feathered.min() >= 0 and feathered.max() <= 1


def test_numpy_and_tensor_interfaces_match():
    composite = np.full((7, 8, 3), (224, 127, 0), dtype=np.uint8)
    background = np.full_like(composite, (31, 73, 104))
    mask = np.zeros((7, 8), dtype=np.uint8)
    mask[1:6, 2:6] = 255
    harmonizer = ExposureHarmonizer(reference="under")
    composite_tensor = torch.from_numpy(composite).permute(2, 0, 1).float() / 255
    tensor_result = harmonizer.harmonize_tensor(
        composite_tensor, torch.from_numpy(mask > 0),
        torch.from_numpy(background).permute(2, 0, 1).float() / 255, composite_tensor,
    )
    expected = (tensor_result * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()
    result = harmonizer(composite, mask, background)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(result[mask == 0], composite[mask == 0])


def test_exposure_configuration():
    ExposureHarmonizer("under", ring_px=1, gain_range=(.1, 2.), feather_sigma=0.)
    with pytest.raises(ValueError, match="reference"):
        ExposureHarmonizer(reference="other")
    with pytest.raises(ValueError, match="ring_px"):
        ExposureHarmonizer(ring_px=-1)
    with pytest.raises(ValueError, match="feather_sigma"):
        ExposureHarmonizer(feather_sigma=float("nan"))
    with pytest.raises(ValueError, match="gain_range"):
        ExposureHarmonizer(gain_range=(1., .5))


@pytest.fixture
def pctnet_weights(tmp_path):
    # The learned-model source and checkpoint are the external inference boundary.
    source = tmp_path / "libcom" / "image_harmonization" / "source"
    source.mkdir(parents=True)
    (source / "functions.py").write_text("")
    (source / "pct_net.py").write_text(
        "import torch\n"
        "class PCTNet(torch.nn.Module):\n"
        "    def forward(self, image_lr, image, mask_lr, mask):\n"
        "        return torch.where(mask > 0, torch.full_like(image, .5), image)[None]\n")
    weights = tmp_path / "weights.pth"
    torch.save({}, weights)
    return weights


def test_pctnet_harmonizer(pctnet_weights, monkeypatch):
    weights, tmp_path = pctnet_weights, pctnet_weights.parent
    image = np.full((8, 9, 3), 220, dtype=np.uint8)
    mask = np.full((8, 9), 255, dtype=np.uint8)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    harmonizer = PCTNetHarmonizer(tmp_path, device="cuda:4", weights=weights, strict=True)
    assert harmonizer.device == "cuda:4"
    np.testing.assert_array_equal(harmonizer(image, mask, image), np.full_like(image, 127))
    # An explicit CPU string is also passed through unchanged when CUDA is present.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    cpu = PCTNetHarmonizer(tmp_path, device="cpu", weights=weights, strict=True)
    np.testing.assert_array_equal(cpu(image, mask, image), np.full_like(image, 127))
    with pytest.raises(RuntimeError, match="PCTNet harmonization failed"):
        PCTNetHarmonizer(tmp_path / "libcom", weights=str(tmp_path / "missing.pth"), strict=True)(
            image, mask, image)


def test_harmonize_tensor_gradient_and_empty_regions():
    mask = torch.zeros(9, 9, dtype=torch.bool)
    mask[3:6, 3:6] = True
    background = torch.full((3, 9, 9), .3)
    composite = torch.full((3, 9, 9), .7)
    harmonizer = ExposureHarmonizer("under", ring_px=1, gain_range=(.1, 2.), feather_sigma=0.)
    with pytest.raises(ValueError, match="nominal composite"):
        harmonizer.harmonize_tensor(composite, mask, background, composite[:, :8])
    colors = composite.clone()
    colors[2, mask] = 0.
    colors.requires_grad_()
    harmonizer.harmonize_tensor(colors, mask, background, colors)[0, mask].sum().backward()
    assert torch.isfinite(colors.grad).all() and colors.grad[:, mask].abs().sum() > 0
    empty = torch.zeros_like(mask)
    torch.testing.assert_close(harmonizer.harmonize_tensor(composite, empty, background, composite), composite)
    ring = ExposureHarmonizer(reference="ring")
    full = torch.ones_like(mask)
    torch.testing.assert_close(ring.harmonize_tensor(composite, full, background, composite), composite)



def test_exposure_gain():
    mask = torch.zeros(9, 9, dtype=torch.bool)
    mask[3:6, 3:6] = True
    background = torch.full((3, 9, 9), .3)
    composite = torch.full((3, 9, 9), .7)
    harmonizer = ExposureHarmonizer("under", ring_px=1, gain_range=(.1, 2.), feather_sigma=0.)
    assert replace(harmonizer, gain_range=(.6, .7)).exposure_gain(
        composite, mask, background).item() == pytest.approx(.6)
    assert replace(harmonizer, gain_range=(.05, .1)).exposure_gain(
        composite, mask, background).item() == pytest.approx(.1)
    assert harmonizer.exposure_gain(composite, torch.zeros_like(mask), background) is None
    ring = ExposureHarmonizer(reference="ring")
    assert ring.exposure_gain(composite, torch.ones_like(mask), background) is None
    corner = torch.zeros(4, 5, dtype=torch.bool)
    corner[0, 0] = True
    background = torch.zeros(3, 4, 5)
    background[:, 0, 1] = background[:, 1, 0] = 1.
    composite = background.clone()
    composite[:, corner] = 1.
    for radius, reference_luminance in ((1, 2 / 3), (12, 2 / 19)):
        gain = replace(ring, ring_px=radius).exposure_gain(composite, corner, background)
        assert gain.item() == pytest.approx(reference_luminance / (1 + 1e-6))



def test_nondifferentiable_harmonizer():
    image = torch.ones((3, 2, 2))
    mask = torch.ones((2, 2), dtype=torch.bool)
    with pytest.raises(NotImplementedError, match="ClassicHarmonizer.*not differentiable"):
        ClassicHarmonizer().harmonize_tensor(image, mask, image, image)


def test_classic_harmonizer():
    image = np.full((8, 9, 3), [220, 20, 40], np.uint8)
    background = np.full_like(image, 70)
    mask = np.full((8, 9), 255, np.uint8)
    harmonizer = ClassicHarmonizer(color_transfer=False, poisson=False)
    np.testing.assert_array_equal(harmonizer(image, mask, background), image)
    # Uniform source/target colours make full LAB transfer's expected result explicit.
    background = np.full((32, 32, 3), [30, 80, 120], np.uint8)
    image = background.copy()
    mask = np.zeros((32, 32), np.uint8)
    mask[8:24, 8:24] = 255
    image[mask > 0] = [220, 60, 20]
    transferred = ClassicHarmonizer(color_transfer=True, poisson=False, blend="none",
                                     preserve_chroma=False)(image, mask, background)
    np.testing.assert_allclose(transferred[mask > 0], background[mask > 0], atol=3)
    cloned = ClassicHarmonizer(color_transfer=False, poisson=True, blend="poisson")(
        image, mask, background)
    np.testing.assert_allclose(cloned, background, atol=2)
    assert not np.array_equal(cloned, image)


@pytest.fixture
def pctnet_harmonizer(pctnet_weights):
    return PCTNetHarmonizer(pctnet_weights.parent, device="cpu",
                            weights=pctnet_weights, strict=True)


@pytest.mark.parametrize("make_harmonizer", [
    pytest.param(lambda request: ExposureHarmonizer(reference="under"), id="exposure"),
    pytest.param(lambda request: ClassicHarmonizer(poisson=False), id="classic"),
    pytest.param(lambda request: request.getfixturevalue("pctnet_harmonizer"), id="pctnet"),
])
def test_harmonizer_contract(make_harmonizer, request):
    harmonizer = make_harmonizer(request)
    composite = np.full((8, 9, 3), 210, np.uint8)
    background = np.full_like(composite, 40)
    mask = np.zeros(composite.shape[:2], np.uint8)
    mask[2:6, 2:7] = 255
    adjusted = harmonizer(composite, mask, background)
    assert adjusted.shape == composite.shape and adjusted.dtype == np.uint8
    np.testing.assert_array_equal(adjusted[mask == 0], composite[mask == 0])
    np.testing.assert_array_equal(composite, 210)
    np.testing.assert_array_equal(background, 40)


@pytest.fixture
def harmonizer_service():
    """Return inverted pixels, a model error or a malformed image at the HTTP boundary."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/status":
                self.send_error(404)
                return
            body = json.dumps({"checkpoint_sha256": DiffusionHarmonizer.checkpoint_sha256}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            target = urlsplit(self.path)
            query = {name: int(value[0]) for name, value in parse_qs(target.query).items()}
            pixels = self.rfile.read(int(self.headers["Content-Length"]))
            requests.append((target.path, query, pixels))
            image = np.frombuffer(pixels, np.uint8)
            status, body = {
                1: (500, b"model failure"),
                2: (200, b"truncated"),
            }.get(query["model_height"], (200, (255 - image).tobytes()))
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"127.0.0.1:{server.server_port}", requests
        finally:
            server.shutdown()
            thread.join()


def test_diffusion_harmonizer(harmonizer_service):
    endpoint, requests = harmonizer_service
    image = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)[:, ::-1]
    mask = np.zeros((6, 8), np.uint8)
    background = np.zeros_like(image)
    harmonizer = DiffusionHarmonizer(endpoint, resolution=[16, 32])
    assert harmonizer.resolution == (16, 32)
    assert harmonizer.served_checkpoint() == harmonizer.checkpoint_sha256
    np.testing.assert_array_equal(harmonizer(image, mask, background), 255 - image)
    path, query, pixels = requests[0]
    assert path == "/harmonize"
    assert query == {"height": 6, "width": 8, "model_height": 16, "model_width": 32}
    assert pixels == image.tobytes()

    with pytest.raises(RuntimeError, match="model failure") as error:
        DiffusionHarmonizer(endpoint, resolution=(1, 1))(image, mask, background)
    assert endpoint in str(error.value)
    with pytest.raises(RuntimeError, match="wrong size") as error:
        DiffusionHarmonizer(endpoint, resolution=(2, 1))(image, mask, background)
    assert endpoint in str(error.value)
    with socket() as unused:
        unused.bind(("127.0.0.1", 0))
        closed_endpoint = f"127.0.0.1:{unused.getsockname()[1]}"
        closed = DiffusionHarmonizer(closed_endpoint, timeout_s=1.)
        assert closed.served_checkpoint(timeout_s=1.) is None
        with pytest.raises(RuntimeError, match="unavailable") as error:
            closed(image, mask, background)
        assert closed_endpoint in str(error.value)

    with pytest.raises(ValueError, match="checkpoint_sha256"):
        DiffusionHarmonizer(endpoint, checkpoint_sha256="ECE8")
    with pytest.raises(ValueError, match="HOST:PORT"):
        DiffusionHarmonizer("localhost")
