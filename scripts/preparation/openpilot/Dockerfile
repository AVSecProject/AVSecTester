# AVSecTester openpilot bridge image: the official prebuilt openpilot + our thin bridge, plus the
# two provisioning steps needed to run it headless (build.json; the virtual display is handled in
# entrypoint.sh via xvfb-run, already present in the base image). Nothing in openpilot is modified.
#
# The base tag is openpilot's pinned prebuilt (verified Dec 2026): compiled manager + modeld, the
# split driving model (driving_vision.onnx + driving_policy.onnx), the tools/sim injection spine,
# and Python 3.12. Keep provision_build_json.py's GIT_COMMIT in sync with this tag.
FROM ghcr.io/commaai/openpilot-prebuilt:90a9ef277c3253d8f2ffe77ffb824231411a8dda

COPY . /work
RUN python3 /work/provision_build_json.py && chmod +x /work/entrypoint.sh

WORKDIR /home/batman/openpilot
ENTRYPOINT ["/work/entrypoint.sh"]
# Default: the Phase-A smoke test (inject a synthetic frame, read back a modelV2 trajectory).
CMD ["python3", "/work/smoke_test.py"]
