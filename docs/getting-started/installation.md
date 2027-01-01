# Installation

> **Audience:** Users setting up an experiment environment.
>
> **Outcome:** Prepare Compose services, data and model weights.
>
> **Prerequisites:** Linux, NVIDIA GPUs, git, Docker Compose usable without sudo through
> `/var/run/docker.sock` and NVIDIA Container Toolkit. The ROS 2 scripts use `ip` and
> `sha256sum`. Hosted Autoware also needs Python 3.11 or newer and curl on the host.

Docker must use NVIDIA Container Toolkit as its default runtime. If
`docker info --format '{{.DefaultRuntime}}'` prints `nvidia`, skip this step. Otherwise configure
it as below. Restarting Docker stops every container on the host, so ask the administrator of a
shared host instead.

```bash
sudo nvidia-ctk runtime configure --runtime=docker --set-as-default
sudo systemctl restart docker
```

## Repository and Compose settings

Clone the checkout and initialize the native driving-system submodules:

```bash
git clone https://github.com/AVSecProject/AVSecTester.git
cd AVSecTester
git -c url.https://github.com/.insteadOf=git@github.com: submodule update --init --depth 1 -- \
  third_party/avstack-core third_party/avstack-api third_party/lib-avstack-carla
git -C third_party/avstack-core -c url.https://github.com/.insteadOf=git@github.com: \
  submodule update --init --depth 1 -- third_party/mmdetection third_party/mmdetection3d
scripts/preparation/write_compose_env.sh
```

The script writes `.env` with the repository path, user/group IDs, Docker socket group, Docker
executable and GPU selections. The Compose project name includes your user ID and checkout path.
The image name includes your user ID, so users of one Docker host do not stop each other's
containers or replace each other's images. The script refuses to overwrite an existing file unless
`--force` is supplied. `avsec` requires the Compose project name. Before regenerating an older
`.env`, stop its services. Then use `./bin/avsec prep compose-env --force`. An older `.env` may
name images `avsectester:<tag>`. `avsec` stops if the new image name is missing. Tag your existing
images with the new name, for example `docker tag avsectester:nurec avsectester-<uid>:nurec`, or
build them. Choose available host GPUs in `.env`:
`CARLA_SERVER_GPU`, `CARLA_EXPERIMENT_GPU` and `NUREC_GPU` each default to 0. `CARLA_RPC_PORT`
defaults to 2000. `CARLA_SERVER_ARGS` defaults to an empty string and appends arguments to the CARLA
server command. This command shows how much memory each GPU has in use:

```bash
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
```

| Compose service | Image | Purpose |
|---|---|---|
| `carla-server` | carlasim/carla:1.0, pinned by digest in Compose | CARLA server |
| `carla-experiment` | `AVSECTESTER_IMAGE:carla`, which the script sets to `avsectester-UID:carla` | CARLA driving-system environment |
| `nurec-experiment` | `AVSECTESTER_IMAGE:nurec`, which the script sets to `avsectester-UID:nurec` | NuRec, AlpaSim controller and Alpamayo environment |
| `scenic` | `AVSECTESTER_IMAGE:scenic` | Offline Scenic recipe generation |
| `autoware` | `AVSECTESTER_IMAGE:autoware`, which the script sets to `avsectester-UID:autoware` | Hosted Autoware with the radar sensor kit, built only |

The checkout is bind-mounted at its host absolute path. Experiments run as the configured user.
Files written below the checkout are available on the host. Rebuild images after changing
dependencies. Checkout code is read through `PYTHONPATH`.

### Put `avsec` on your PATH

Every command in this documentation is run as `avsec`. The command lives at `bin/avsec` in the
checkout and finds the checkout on its own, so once it is on your PATH you can run it from any
directory. It needs Docker and a host `python3` without extra packages. Link it into a directory
on your PATH with the bundled installer:

```bash
./bin/install              # links avsec into ~/.local/bin (override with PREFIX=/some/bin)
./bin/install --uninstall  # removes the link
```

If `~/.local/bin` is not on your PATH, `bin/install` prints the line to add. You can also add the
checkout's `bin/` to your PATH yourself, or run the command in place as `./bin/avsec`.

### User packages

Put your own Python package in a directory directly below the checkout root, such as
`my_project/`. The experiment services import it through `PYTHONPATH`, so type paths such as
`my_project.attacks:MyAttack` resolve. The package stays outside the tracked framework files. For
a package outside the checkout, mount its parent directory in `docker-compose.override.yml`, as
for external data below, and set the service's `PYTHONPATH` to `${AVSECTESTER_ROOT}` followed by
that directory, separated by a colon.

### External data and models

For files outside the checkout, create an ignored `docker-compose.override.yml` that mounts the
same absolute directories into every service that reads those external data or model files. For
example, mount them into `nurec-experiment`:

```yaml
services:
  nurec-experiment:
    volumes:
      - /srv/av-data:/srv/av-data:ro
      - /srv/models:/srv/models:ro
```

Link data and weights into the repository, or configure their paths directly:

```bash
mkdir -p data models
ln -s /srv/av-data/nurec data/nurec
ln -s /srv/models/Alpamayo-1.5-10B models/Alpamayo-1.5-10B
```

NuRec service containers mount the resolved archive and probe paths from the host. These paths
must have the same absolute names on the host and in `nurec-experiment`. The service mounts the
Docker socket and CLI to start sibling containers.

## CARLA environment

### CARLA map packs

Compose mounts `data/carla_content_packs` into the server. Create it before the first
`docker compose up`. Otherwise Docker creates `data/` as root and later preparation scripts
cannot write there. The server also starts with an empty directory.

```bash
mkdir -p data/carla_content_packs
```

`Town10HD_Opt` is included in the server image. `Town03_Opt` requires the matching
[AdditionalMaps package](https://downloads.carlasim.com/Linux/AdditionalMaps_1.0.tar.gz).
Extract the package into a directory outside the checkout, then link it for Compose in place of
the empty directory:

```bash
mkdir -p /srv/carla/maps
tar xzf AdditionalMaps_1.0.tar.gz -C /srv/carla/maps
rmdir data/carla_content_packs
ln -s /srv/carla/maps data/carla_content_packs
```

Validate the extracted pack against the pinned server image:

```bash
docker run --rm -e NVIDIA_VISIBLE_DEVICES=void \
  -v /srv/carla/maps:/packs:ro --entrypoint python3 \
  carlasim/carla:1.0@sha256:39681ed1eff895b6a813587285c51b687d7739ef8eeabcf51e38771d7b5b0263 \
  /workspace/Tools/carla_pack.py inspect /packs/AdditionalMaps --server /workspace
```

Compose mounts this directory read-only at `/packs` and passes `-carla-packs=/packs` to CARLA.
Content packs and exported semantic maps are separate: `data/carla_content_packs` contains
the mounted packs, while `data/carla_maps` contains exported OpenDRIVE files. See
[CARLA content packs](https://carla-ue5.readthedocs.io/en/latest/map_content_packs/).

### Build and start CARLA

Fetch the avstack CARLA perception checkpoints, then build the experiment image.
Hosted Autoware does not use these checkpoints, and the image builds without them. On a shared
host, choose free ports and GPUs as described after the commands before starting the server.

```bash
scripts/preparation/fetch_models.sh
docker compose build carla-experiment
avsec up configs/runs/carla_phantom.yaml
avsec status
```

The image provides the native avstack and detector dependencies. Model files live under
`models/checkpoints`, `models/work_dirs` and `models/work_dirs_2d`.
Dockerfile creates the corresponding links inside the image.
The Python client wheel comes from the same pinned CARLA image as the server.

CARLA uses host networking. The server listens on `CARLA_RPC_PORT` and the next two ports. The
traffic manager uses the configuration's `traffic_manager_port`, 8000 in the supplied files. On a
shared host, choose ports that nobody else uses and set the same values as
`options.client.connect_port` and `traffic_manager_port` in the CARLA simulator component you use
(for example `configs/simulator/carla.yaml`).
For example, `ss -ltn | grep -E ':(2000|2001|2002|8000) '` prints nothing when the default
ports are free. Select the server and experiment host GPUs through `.env`. Model device indexes
address GPUs visible in the experiment container. Stop the services with `avsec down`.

### Native ROS 2

Choose a ROS domain ID from 0 to 232 that no other user of the host uses. From the checkout,
create the DDS network and profiles, replacing `DOMAIN` with that ID. The script needs the pinned
CARLA image used by `carla-server`.

```bash
scripts/preparation/setup_carla_ros2_network.sh DOMAIN
```

The DDS profile needs a socket receive buffer of at least 10 MB. Check the host limit with
`sysctl net.core.rmem_max`. If it is lower, Autoware fails to start. An administrator can raise it:

```bash
sudo sysctl -w net.core.rmem_max=67108864
```

The script prints three `.env` lines. Replace the existing `CARLA_SERVER_ARGS` line with the printed
one, which contains `-ros2 -rmw=fastdds -ros-domain-id=DOMAIN`, and add the Fast DDS profile path
and its mount setting. These server arguments then apply to every Compose start, so always start the
server with the ROS 2 overlay below, and for hosted Autoware also with the Autoware overlay.
`avsec down` stops the services without the overlay files. Explicit `-f` files stop Compose from
loading `docker-compose.override.yml`. Add `-f docker-compose.override.yml` when you use one. Use
the same domain in the external driving system. Start the ROS 2 services with the DDS overlay.

```bash
docker compose -f docker-compose.yml -f docker-compose.ros2.yml up -d carla-experiment
```

The network script starts an idle container to keep the user's bridge active. After stopping
the Compose services with the same overlays, check that your runs have ended. Verify that both
of the following resources have the `avsectester.ros2-user` label with your numeric user ID.

```bash
docker inspect --format '{{json .Config.Labels}}' "avsectester-ros2-keepalive-$(id -u)"
docker network inspect --format '{{json .Labels}}' "avsectester-ros2-$(id -u)"
```

Remove your idle container and network when you no longer need them.

```bash
docker rm -f "avsectester-ros2-keepalive-$(id -u)"
docker network rm "avsectester-ros2-$(id -u)"
```

Configure `ExternalAVStack` in the experiment. See
[native ROS 2 control](../guides/simulators.md#native-ros-2-control) for runtime behavior.

#### Hosted Autoware

Pull the pinned Autoware 1.9.0 image on the Docker host.

```bash
docker pull ghcr.io/autowarefoundation/autoware@sha256:1db2988caa5dc5bae41548a8d556d0b57f55eb4dd63685426d94fd9c7a786034
```

Download the Autoware 1.9.0 model artifacts into a model data directory outside the checkout. Choose
a directory you own that is not a symbolic link, for example `$HOME/autoware_data`. Compose needs no
mount for it, because the Docker daemon mounts it into each Autoware container. Run the script on
the host with Python 3.11 or newer and curl, replacing `AUTOWARE_DATA` with the directory.

```bash
python3 scripts/preparation/download_autoware_artifacts.py --data-dir AUTOWARE_DATA
```

The script follows Autoware's
[artifacts list](https://github.com/autowarefoundation/autoware/blob/1.9.0/ansible/roles/artifacts/tasks/main.yaml)
and a pinned CenterPoint release, writes them below `AUTOWARE_DATA/ml_models` and checks every
file. The download takes several gigabytes. Run it again to retry failed files, continue files
interrupted by a timeout or verify existing files.

Later, set `autoware_data_directory` in your configuration copy to the absolute host path that
`realpath AUTOWARE_DATA` prints. The experiment service does not expand `$HOME`, and `~` there
means `/tmp`. Autoware writes
TensorRT caches there as root, so those files stay owned by root. The first launch builds these
engines, which can take several minutes. The framework runs the pinned image from the local Docker
host.

Follow [Native ROS 2](#native-ros-2) to set up the network and domain. Extract the official
Autoware assets and ROS camera profile from the checkout.

```bash
scripts/preparation/extract_carla_autoware_assets.sh
```

Keep the assets, DDS profiles and per-run work directory under the checkout. The experiment
process and Docker host need matching paths. The Autoware configuration selects the ROS 2 and
Autoware Compose overlays, which mount the official camera profile into the CARLA server. If the
server is already running from an earlier step, this command recreates it with the new settings.

```bash
avsec up configs/runs/carla_autoware.yaml
```

The supplied configuration uses single-step physics at the configured tick rate. Its framework
RGB camera captures and records once per second. Autoware uses the separate ROS sensor rig.
Follow [Hosted Autoware](../examples/hosted-autoware.md) to copy and run the configuration.

To use the radar rig, build the derived image after pulling the pinned Autoware image.
This installs the sensor kit and CARLA radar driver into Autoware.

```bash
docker compose --profile autoware build autoware
```

The image is `avsectester-UID:autoware`, where UID is your user ID. Use that tag in the
[radar simulator component](../../configs/simulator/carla_autoware_radar.yaml).

### CARLA semantic maps

Map export is optional. With `carla-server` running, export both configured maps and set
`options.map_directory: ../../data/carla_maps` in the CARLA dataset components
(`configs/dataset/carla_*.yaml`). Replace 2000 with your `CARLA_RPC_PORT`:

```bash
avsec prep maps --host 127.0.0.1 --port 2000 --town Town03_Opt Town10HD_Opt --output data/carla_maps
```

The files are written into the mounted checkout. Map use and unavailable-map behavior are
described in [Datasets](../guides/datasets.md).

### Scenic environment

Build the separate CPU-only Scenic image after setting up the Compose environment.

```bash
docker compose build scenic
docker compose run --rm scenic scenic generate --help
```

The `scenic` service samples recipes offline with its own geometry dependencies. It uses
exported maps from the checkout. Run the generated recipes with `carla-experiment`.
See [Scenic scenarios](../examples/scenic-scenarios.md) for the workflow.

## NuRec environment

Obtain Hugging Face access to the NuRec dataset by accepting its terms on the dataset page. The NRE
image can be pulled without an NGC account. Build the NuRec image and pull the NRE image.

```bash
docker pull nvcr.io/nvidia/nre/nre-ga:26.04
docker compose build nurec-experiment
docker compose run --rm nurec-experiment version
```

`nurec-experiment` uses the nurec profile, so ordinary docker compose up does not start it. An
explicit docker compose run enables it. The image provides the Python 3.12 AlpaSim workspace and
imports this checkout without installing the `avsectester` package, which requires Python 3.11.

For [CARLA + NuRec](../guides/simulators.md#carla-with-nurec), use the NuRec image. `avsec run`
starts the CARLA 1.0 server. In the referenced simulator component
`configs/simulator/carla_nurec_surround_2604.yaml`, set `options.client.connect_ip` to the CARLA
host and `options.client.connect_port` to the `CARLA_RPC_PORT` value in `.env`. The NuRec image
includes the matching Python 3.12 CARLA client. Once the data and checkpoint are available, run
the example.

```bash
avsec run configs/runs/carla_nurec_stop_sign_patch_alpamayo_2604.yaml
```

Obtain access to the
[NuRec dataset](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec) and
place its 26.01 and 26.04 sample sets at `data/nurec/26.01_release` and
`data/nurec/26.04_release`. Each release is on the dataset branch of the same name, such as
`26.04`. The main branch holds a later release. To download selected archives with the included
Hugging Face CLI, set `HF_TOKEN` and replace `ARCHIVE_PATH` with the archive's path on that branch.

```bash
docker compose run --rm -e HF_TOKEN --entrypoint hf nurec-experiment \
  download nvidia/PhysicalAI-Autonomous-Vehicles-NuRec ARCHIVE_PATH --repo-type dataset \
  --revision 26.01 --local-dir DOWNLOADS
```

Move the scene directories from `DOWNLOADS/sample_set/26.01_release` to
`data/nurec/26.01_release`. Stop-sign configurations use either release. The rule-based vehicle
insertion configuration uses 26.04. The physical patch, NuRec image insertion configurations use
scene `023b7fcc-671c-40e3-9bd2-c66b0b073fbc` from the 26.01 release. The [configuration data
column](../examples/README.md#configurations) lists data and weights for each workflow. `dataroot`
or `usdz_paths` can select other locations.

`avsec run` starts the NuRec renderer and reactive traffic this configuration needs, reuses a
compatible service that is already running, and stops the ones it started when the experiment
finishes. To keep services running across several experiments, start them once with `avsec up`
(see [Services](../reference/cli.md#services)).

### Alpamayo weights

Set `HF_TOKEN` in your shell to a Hugging Face token with checkpoint access, then download:

```bash
export HF_TOKEN=YOUR_HUGGING_FACE_TOKEN
docker compose run --rm -e HF_TOKEN --entrypoint hf nurec-experiment \
  download nvidia/Alpamayo-1.5-10B --local-dir models/Alpamayo-1.5-10B
```

Attacks on Alpamayo's reasoning also read the tokenizer of `nvidia/Cosmos-Reason2-8B` from the
checkpoint directory. Accept the terms on its model page, then download its small files without the
weights:

```bash
docker compose run --rm -e HF_TOKEN --entrypoint hf nurec-experiment \
  download nvidia/Cosmos-Reason2-8B config.json preprocessor_config.json \
  video_preprocessor_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt \
  --local-dir models/Alpamayo-1.5-10B/nvidia/Cosmos-Reason2-8B
```

Alpamayo itself loads the same files through the Hugging Face cache in `models/huggingface`. Pass
`-e HF_TOKEN` to the first run, or download them to that cache beforehand.

The supplied Alpamayo components (`configs/avstack/alpamayo*.yaml`) set `options.checkpoint_path`.
For a configuration that
relies on `AVSECTESTER_ALPAMAYO_CHECKPOINT`, explicitly forward the variable to the Compose run:

```bash
export AVSECTESTER_ALPAMAYO_CHECKPOINT=/srv/models/Alpamayo-1.5-10B
docker compose run --rm -e AVSECTESTER_ALPAMAYO_CHECKPOINT nurec-experiment run CONFIG.yaml
```

The path must exist inside the experiment container. The first run also downloads small processor
files. The `nurec-experiment` service keeps files that it downloads at run time in
`models/huggingface` and `models/torch`.
[Driving systems](../guides/driving-systems.md) describes model loading.

### YOLOX detector weights

The nurec image includes YOLOX. The rule-based driving system uses the COCO YOLOX-m checkpoint:

```bash
mkdir -p models
curl --fail --location \
  https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.pth \
  --output models/yolox_m.pth
```

This is the local `weights_path` in the supplied rule-based stop-sign and vehicle insertion
configurations. The framework does not fetch this checkpoint during a run.

### Autoware models for white-box attacks

White-box attacks on hosted Autoware use copies of its models in the experiment process: the
camera detector and the neural motion predictor. Query-access attacks on the predictor use the same
copy. Finish [Hosted Autoware](#hosted-autoware) first. Then run this command, replacing
`AUTOWARE_DATA` with the model data directory:

```bash
avsec prep autoware-scoring --data-dir AUTOWARE_DATA
```

The command converts both models to TorchScript in a temporary Python environment, so it needs
network access. It compares each converted model with ONNX Runtime and stops when their outputs
disagree. It also exports the map lines that the predictor uses, with Autoware's own map loader. All
files go to `models/autoware/`.

### Openpilot models

`OpenpilotAVStack` loads TorchScript copies of the shipped openpilot vision and policy models.
Prepare a separate Python environment for conversion with the tested package versions:

```bash
python3.11 -m venv tmp/openpilot-convert-venv
tmp/openpilot-convert-venv/bin/python -m pip install \
  torch==2.11.0 onnx==1.23.2 onnx2torch==1.5.15 onnxruntime==1.24.4
avsec prep openpilot --python tmp/openpilot-convert-venv/bin/python
```

The command extracts ONNX files from the pinned local openpilot image and converts them to
`models/openpilot/`. It compares each converted module with ONNX Runtime and stops when the
outputs disagree beyond float16 precision. It records file hashes in `SHA256SUMS`.
The pinned image is
`ghcr.io/commaai/openpilot-prebuilt:90a9ef277c3253d8f2ffe77ffb824231411a8dda`.
It must already be present locally. Keep the conversion environment separate from the experiment
environment. The command does not fetch model weights.

Set `models_dir` in the driving system component if the TorchScript files are elsewhere.
`AVSECTESTER_OPENPILOT_MODELS` overrides that directory. See the
[openpilot lane patch example](../examples/openpilot-lane-patch.md).

### Reactive traffic weights and image

Build the CATK image, which extends the `nurec-experiment` image:

```bash
docker build --target trafficsim -t avsectester:trafficsim .
```

Download the four weights files into models/alpasim-trafficsim:

```bash
traffic_models_dir=models/alpasim-trafficsim
traffic_models_url=https://media.githubusercontent.com/media/NVlabs/alpasim/affc2eab209fa43bdfa2f26c0f8d437922d78a68/data/trafficsim-models
mkdir -p "$traffic_models_dir/catk_v120" "$traffic_models_dir/tokens"
for file in catk_v120/config.yaml catk_v120/latest.ckpt \
  tokens/cabs_tc_map_vocab_c2048_t1000.pkl tokens/cabs_tc_base_agent_vocab_c1024.pkl; do
  curl --fail --location "$traffic_models_url/$file" --output "$traffic_models_dir/$file"
done
```

Validate their byte count and SHA256 against the Git LFS pointers bundled in the NuRec image:

```bash
docker compose run --rm -T --entrypoint python nurec-experiment - <<'PYTHON'
from pathlib import Path
import hashlib

source = Path("/opt/alpasim/data/trafficsim-models")
weights = Path("models/alpasim-trafficsim")
for relative in (
    "catk_v120/config.yaml", "catk_v120/latest.ckpt",
    "tokens/cabs_tc_map_vocab_c2048_t1000.pkl",
    "tokens/cabs_tc_base_agent_vocab_c1024.pkl",
):
    pointer = dict(line.split(" ", 1) for line in (source / relative).read_text().splitlines())
    data = (weights / relative).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    assert len(data) == int(pointer["size"]), relative
    assert digest == pointer["oid"].removeprefix("sha256:"), relative
    print(relative, len(data), digest)
PYTHON
```

With reactive traffic configured, pass the weights directory so `avsec run` can start the
traffic service:

```bash
avsec run CONFIG --trafficsim-models models/alpasim-trafficsim
```

See [Reactive traffic](../guides/simulators.md#reactive-traffic) for configuration and behavior.

## Optional assets

### PCTNet harmonization

PCTNet harmonization requires `third_party/libcom`, `einops` and `huggingface-hub`. Only the
`nurec-experiment` image includes the latter two dependencies. Initialize libcom with the same HTTPS
rewrite used for the other submodules:

```bash
git -c url.https://github.com/.insteadOf=git@github.com: submodule update --init --depth 1 -- third_party/libcom
```

Provide local `PCTNet.pth` weights from
[Libcom pretrained models](https://huggingface.co/BCMIZB/Libcom_pretrained_models) when
possible. Without a local checkpoint, the harmonizer downloads weights on first use. See the
[harmonizer API](../reference/python-api.md#avsectesterrenderingharmonizers) for
loading options.

### Diffusion harmonizer

The service uses the NRE image. Log in and pull it as shown in
[NuRec environment](#nurec-environment). The checkpoint is distributed under the NVIDIA Open
Model License. Download and verify it in `models/harmonizer/`. See the
[NVIDIA Harmonizer model card](https://huggingface.co/nvidia/Harmonizer) for checkpoint details.

```bash
mkdir -p models/harmonizer
harmonizer_revision=20ca33d4612b1e98e0526b3a7ee604af5b289f58
curl -fL --output models/harmonizer/harmonizer_nontemporal.pt \
  "https://huggingface.co/nvidia/Harmonizer/resolve/$harmonizer_revision/harmonizer_nontemporal.pt"
printf '%s  %s\n' \
  ece8e2daa914e8c2a027a2da94e0eb2064491d5b3fd8514009fae9a442e06e90 \
  models/harmonizer/harmonizer_nontemporal.pt | sha256sum -c
```

The CLI starts the service when a simulator configures `DiffusionHarmonizer`. The service uses
the NRE image at a fixed digest and starts only when the checkpoint matches the harmonizer's
`checkpoint_sha256`, which defaults to this download. See
[Image harmonization](../guides/simulators.md#image-harmonization) for configuration.

## Verify the installation

Use the corresponding Compose service's version command, then follow the offline checks in
[Tests](../../tests/README.md). Simulator, renderer and model prerequisites are listed there.

## Next steps

Run [Quickstart](quickstart.md), then see [Experiments](../guides/experiments.md)
and [Configuration](../reference/configuration.md).
