# GPU stack for the end-to-end path: neural perception (CARLA-trained mmdet3d) in a closed-loop
# CARLA simulation. The experiment environment uses CUDA 12.1; installation instructions are in
# docs/getting-started/installation.md.
#
# Usually built via docker-compose.yml (which also runs a CARLA 1.0 server):
#   scripts/preparation/write_compose_env.sh
#   docker compose up --build carla-server carla-experiment
# Standalone build:
#   docker build --target carla -t avsectester:carla .
#
# OpenMMLab-official stack: torch 2.1.0+cu121, mmcv 2.1.0, mmdet 3.2.0, mmdet3d 1.4.0 — every version
# cap is satisfied, so no source build and no cap patching. mmcv ships the CUDA ops (prebuilt wheel).
FROM ghcr.io/astral-sh/uv:0.8.22 AS uv
# AlpaSim's uv settings use a relative exclude-newer, which uv 0.8 cannot parse.
FROM ghcr.io/astral-sh/uv:0.9.30 AS uv-nurec
FROM carlasim/carla:1.0@sha256:39681ed1eff895b6a813587285c51b687d7739ef8eeabcf51e38771d7b5b0263 AS carla-sdk

# NuRec + Alpamayo image. AlpaSim's driver requires Python 3.12, so it cannot share the Python 3.11
# environment below. This target installs only the AlpaSim packages AVSecTester imports
# (alpasim_driver, alpasim_controller and alpasim_grpc) plus their framework dependencies.
# AVSecTester itself is not installed: mount the checkout at /app and run from it.
#   docker build --target nurec -t avsectester:nurec .
# It is defined before the default stage, so `docker build .` and docker compose still build the
# CARLA image. The same base and apt layer are shared with that image.
FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04 AS nurec

COPY --from=uv-nurec /uv /usr/local/bin/uv

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      git build-essential ninja-build \
      libgl1 libglib2.0-0 curl wget ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# utils_rs, required by the driver through alpasim_utils[geometry], is a Rust extension built here.
ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo PATH="/opt/cargo/bin:${PATH}"
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
      | sh -s -- -y --profile minimal --default-toolchain 1.90.0

ARG ALPASIM_COMMIT=affc2eab209fa43bdfa2f26c0f8d437922d78a68
RUN git clone https://github.com/NVlabs/alpasim /opt/alpasim \
 && git -C /opt/alpasim checkout --quiet "${ALPASIM_COMMIT}"
WORKDIR /opt/alpasim
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_LINK_MODE=copy UV_NO_CACHE=1
RUN uv sync --python 3.12 --package alpasim_driver --no-dev \
 && uv run --no-sync compile-protos
ENV PATH="/opt/alpasim/.venv/bin:${PATH}"

# Keep the controller as an editable workspace package: upstream's wheel package list omits
# mpc_impl, and the implementation is discovered through the alpasim.mpc entry points.
RUN uv sync --python 3.12 --package alpasim_driver --package alpasim_controller --no-dev \
 && python -c 'import json; from importlib.metadata import distribution, entry_points; import alpasim_controller.mpc_impl, casadi, do_mpc, osqp; assert json.loads(distribution("alpasim_controller").read_text("direct_url.json"))["dir_info"]["editable"]; points = {point.name: point for point in entry_points(group="alpasim.mpc")}; assert "linear" in points; print("linear MPC:", points["linear"].load())'

# Install the same framework dependencies as the Python 3.11 image, including the CLI and
# report exporters. AlpaSim controls NumPy: keep its installed version rather than applying
# the CARLA/OpenMMLab-specific NumPy<2 constraint from AVSecTester's Python 3.11 environment.
# Do not inherit AlpaSim's rolling package-date cutoff for these separately pinned dependencies.
COPY pyproject.toml /tmp/avsectester-pyproject.toml
RUN python -c 'import re, tomllib, numpy; from pathlib import Path; project = tomllib.load(open("/tmp/avsectester-pyproject.toml", "rb"))["project"]; extras = project["optional-dependencies"]; deps = project["dependencies"] + extras["nurec"] + extras["image-similarity"]; Path("/tmp/avsectester-requirements.txt").write_text("\n".join(d for d in deps if re.match(r"[A-Za-z0-9_.-]+", d).group(0).lower() != "numpy") + "\n"); Path("/tmp/alpasim-numpy.txt").write_text("numpy==" + numpy.__version__ + "\n")' \
 && uv pip install --no-config --python /opt/alpasim/.venv/bin/python \
      -r /tmp/avsectester-requirements.txt -c /tmp/alpasim-numpy.txt \
 && python -c "import typer, yaml, matplotlib, PIL, pyarrow.parquet, alpasim_grpc, torchmetrics; from embreex.rtcore_scene import EmbreeScene; from embreex.mesh_construction import TriangleMesh; from alpasim_driver.models.alpamayo1_5_model import Alpamayo15Model" \
 && rm /tmp/avsectester-pyproject.toml /tmp/avsectester-requirements.txt /tmp/alpasim-numpy.txt

# YOLOX for the modules COCO object detector. Build its C++ op against the installed torch and keep
# torch, NumPy and OpenCV as installed rather than taking YOLOX's unpinned requirements.
RUN uv pip install --no-config --python /opt/alpasim/.venv/bin/python --no-build-isolation --no-deps \
      yolox==0.3.0 loguru tabulate thop \
 && python -c "from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead"

COPY --from=carla-sdk /workspace/PythonAPI/carla/dist/carla-1.0-cp312-cp312-linux_x86_64.whl /tmp/
RUN uv pip install --no-config --python /opt/alpasim/.venv/bin/python --no-deps \
      /tmp/carla-1.0-cp312-cp312-linux_x86_64.whl \
 && python -c "import carla" \
 && rm /tmp/carla-1.0-cp312-cp312-linux_x86_64.whl

WORKDIR /app
ENV PYTHONPATH=/app
CMD ["bash"]

# Optional CATK traffic service, extending the nurec stage.
#   docker build --target trafficsim -t avsectester:trafficsim .
FROM nurec AS trafficsim

WORKDIR /opt/alpasim
RUN uv sync --inexact --python 3.12 --package alpasim_driver \
      --package alpasim_controller --package alpasim-trafficsim --no-dev \
 && uv pip install --python /opt/alpasim/.venv/bin/python \
      torch-cluster==1.6.3 torch-scatter==2.1.2 torch-sparse==0.6.18 \
      -f https://data.pyg.org/whl/torch-2.8.0+cu128.html \
 && python -c "import alpasim_trafficsim.grpc.catk_trafficsim, torch_geometric, torch_cluster, torch_scatter, torch_sparse"
WORKDIR /app
CMD ["bash"]

# Optional hosted Autoware image with the CARLA radar sensor kit.
FROM ghcr.io/autowarefoundation/autoware@sha256:1db2988caa5dc5bae41548a8d556d0b57f55eb4dd63685426d94fd9c7a786034 AS autoware

WORKDIR /tmp/avsectester-autoware
COPY ros/ ./src/
RUN source /opt/autoware/setup.bash \
 && colcon build --base-paths src --install-base /opt/autoware
RUN source /opt/autoware/setup.bash \
 && python3 src/check_sensor_kit.py \
 && rm -rf /tmp/avsectester-autoware
WORKDIR /home/aw

FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04 AS carla-python

COPY --from=uv /uv /usr/local/bin/uv

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      git build-essential ninja-build \
      libgl1 libglib2.0-0 curl wget ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Jammy's python3.11 package is a release candidate that crashes TorchScript.
# Use a stable interpreter and keep all Python dependencies in one environment.
ENV UV_PYTHON_INSTALL_DIR=/opt/python
RUN uv python install 3.11.13 \
 && uv venv --python 3.11.13 --seed /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

WORKDIR /app

# Scenic samples recipes offline and has different mesh dependencies from the CARLA experiment.
FROM carla-python AS scenic

COPY . /app
COPY --from=carla-sdk /workspace/PythonAPI/carla/dist/carla-1.0-cp311-cp311-linux_x86_64.whl /tmp/
RUN python -m pip install --no-cache-dir -e ".[scenic,dev]" -c constraints.txt \
 && python -m pip install --no-cache-dir --no-deps /tmp/carla-1.0-cp311-cp311-linux_x86_64.whl \
 && python -c "import carla, scenic, avsectester.cli, avsectester.datasets.carla; from avsectester.maps.opendrive import read_opendrive" \
 && rm /tmp/carla-1.0-cp311-cp311-linux_x86_64.whl

FROM carla-python AS carla

# 1. torch + torchvision (cu121)
RUN python -m pip install --no-cache-dir torch==2.1.0 torchvision==0.16.0 \
      --index-url https://download.pytorch.org/whl/cu121
# 2. mmcv 2.1.0 prebuilt wheel for torch2.1.0/cu121 (no compile) + mmengine
RUN python -m pip install --no-cache-dir mmcv==2.1.0 \
      -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1.0/index.html "mmengine>=0.10"
# 3. mmdet 3.2.0 + mmdet3d 1.4.0 (all caps satisfied → no patch); keep numpy<2 (deps may pull numpy>=2)
RUN python -m pip install --no-cache-dir --no-deps mmdet==3.2.0 mmdet3d==1.4.0 \
 && python -m pip install --no-cache-dir "numpy==1.26.4" "scikit-image>=0.21,<0.24" "pandas>=2,<3" \
      pycocotools terminaltables plyfile tensorboard networkx

COPY . /app
# name-shim symlinks avcarla's metadata expects (avstack-core/api are our submodule names)
RUN ln -sf avstack-core third_party/lib-avstack-core && ln -sf avstack-api third_party/lib-avstack-api

# Model mounts are resolved inside the image; the checkout stays unchanged.
RUN rm -rf third_party/avstack-core/third_party/mmdetection3d/checkpoints \
      third_party/avstack-core/third_party/mmdetection3d/work_dirs \
      third_party/avstack-core/third_party/mmdetection/checkpoints \
      third_party/avstack-core/third_party/mmdetection/work_dirs \
 && ln -s /app/models/checkpoints third_party/avstack-core/third_party/mmdetection3d/checkpoints \
 && ln -s /app/models/work_dirs third_party/avstack-core/third_party/mmdetection3d/work_dirs \
 && ln -s /app/models/checkpoints third_party/avstack-core/third_party/mmdetection/checkpoints \
 && ln -s /app/models/work_dirs_2d third_party/avstack-core/third_party/mmdetection/work_dirs

# 4. avstack packages + the Python client shipped with the pinned CARLA server
COPY --from=carla-sdk /workspace/PythonAPI/carla/dist/carla-1.0-cp311-cp311-linux_x86_64.whl /tmp/
RUN python -m pip install --no-cache-dir -e third_party/avstack-core -c constraints.txt \
 && python -m pip install --no-cache-dir -e third_party/avstack-api  --no-deps \
 && python -m pip install --no-cache-dir -e third_party/lib-avstack-carla --no-deps \
 && python -m pip install --no-cache-dir --no-deps /tmp/carla-1.0-cp311-cp311-linux_x86_64.whl \
 && python -m pip install --no-cache-dir pygame ipywidgets nuscenes-devkit lyft-dataset-sdk==0.0.8 six==1.17.0 -c constraints.txt \
 && rm /tmp/carla-1.0-cp311-cp311-linux_x86_64.whl
# 5. AVSecTester (includes the pinned Parquet dependency from pyproject.toml;
# plots are part of reports; augment adds Albumentations and nurec adds mesh ray casting).
# Torch 2.1 and MMEngine use pkg_resources, which newer setuptools versions remove.
RUN python -m pip install --no-cache-dir -e ".[dev,augment,nurec]" "setuptools==69.5.1" \
 && python -c "import pyarrow.parquet; from embreex.rtcore_scene import EmbreeScene; from embreex.mesh_construction import TriangleMesh"

# Default carla-experiment to a shell; run experiments explicitly with docker compose exec.
# See docs/getting-started/installation.md#carla-environment and docker-compose.yml.
CMD ["bash"]
