"""Serve NVIDIA's single-frame Harmonizer checkpoint over HTTP inside the NRE container."""
import argparse
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from socket import AF_INET6
from urllib.parse import parse_qs, urlsplit


def _harmonize(model, body, height, width, resolution, warmed_resolutions):
    import torch
    from torch.nn.functional import interpolate

    image = torch.frombuffer(bytearray(body), dtype=torch.uint8).reshape(height, width, 3)
    image = image.permute(2, 0, 1).unsqueeze(0).cuda().float() / 255
    image = interpolate(image, resolution, mode="bilinear", antialias=True, align_corners=False)
    image = (image * 2 - 1).unsqueeze(2)
    with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
        if resolution not in warmed_resolutions:
            # The TorchScript profiling pass can return different pixels from the warmed graph.
            model(image)
            warmed_resolutions.add(resolution)
        output = model(image)
    output = interpolate(output.squeeze(2).float(), (height, width),
                         mode="bilinear", antialias=True, align_corners=False)
    output = (((output + 1) / 2).clamp(0, 1) * 255).round().to(torch.uint8)
    return output[0].permute(1, 2, 0).cpu().numpy().tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    options = parser.parse_args()
    if not options.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {options.checkpoint}")
    digest = sha256()
    with options.checkpoint.open("rb") as checkpoint:
        while block := checkpoint.read(1 << 24):
            digest.update(block)
    if digest.hexdigest() != options.checkpoint_sha256:
        parser.error(f"Checkpoint SHA-256 is {digest.hexdigest()}, expected {options.checkpoint_sha256}")
    status = json.dumps({"checkpoint_sha256": digest.hexdigest()}).encode()

    # Register the tex_ts operators before loading the scripted model.
    import transformer_engine  # noqa: F401
    import torch

    model = torch.jit.load(str(options.checkpoint)).cuda().eval()
    warmed_resolutions: set[tuple[int, int]] = set()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/status":
                self._reply(200, "application/json", status)
            else:
                self.send_error(404)

        def do_POST(self):
            try:
                target = urlsplit(self.path)
                if target.path != "/harmonize":
                    raise ValueError("Expected POST /harmonize")
                query = parse_qs(target.query, strict_parsing=True)
                height, width, model_height, model_width = (
                    int(query[name][0]) for name in ("height", "width", "model_height", "model_width")
                )
                if min(height, width, model_height, model_width) <= 0:
                    raise ValueError("Image dimensions must be positive")
                size = height * width * 3
                if int(self.headers["Content-Length"]) != size:
                    raise ValueError(f"Expected a Content-Length of {size} RGB bytes")
                pixels = self.rfile.read(size)
                if len(pixels) != size:
                    raise ValueError(f"Expected {size} RGB bytes, got {len(pixels)}")
                body = _harmonize(model, pixels, height, width, (model_height, model_width),
                                  warmed_resolutions)
                status, content_type = 200, "application/octet-stream"
            except Exception as error:
                status, body = 500, f"{type(error).__name__}: {error}".encode()
                content_type = "text/plain; charset=utf-8"
            self._reply(status, content_type, body)

        def _reply(self, status, content_type, body):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class Server(HTTPServer):
        if ":" in options.host:
            address_family = AF_INET6

    with Server((options.host, options.port), Handler) as server:
        print(f"Harmonizer serving on {options.host}:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
