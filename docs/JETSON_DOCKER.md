# Donkeycar on Jetson Orin Nano (Docker + TensorRT)

> Prefer to install directly on the Jetson without Docker? See
> [JETSON_NATIVE.md](JETSON_NATIVE.md).

Two machines are involved:

- **Training machine** (laptop or GPU cluster): trains the model and exports
  it to ONNX.
- **Jetson** (on the car): runs everything in Docker and converts the ONNX
  model into a TensorRT `.engine` file for fast inference.

```
 Training machine                          Jetson (Docker)
 ────────────────                          ───────────────
 donkey train ──► pilot_1.keras            ./jetson.sh engine models/pilot_1.onnx
              └─► pilot_1.onnx ── copy ──►   └─► pilot_1.engine
                                           ./jetson.sh drive models/pilot_1.engine
```

Requires JetPack 7.2 or newer (Jetson Linux / L4T r39.2, Ubuntu 24.04) on
the Jetson Orin. JetPack 7.0 and 7.1 support Jetson Thor only, and JetPack 6
(L4T r36) is no longer supported by this image. The image installs the CUDA,
cuDNN and TensorRT versions that match the host JetPack:

| Host JetPack | L4T | CUDA | TensorRT | Python |
|---|---|---|---|---|
| 7.2, 7.2.1 | r39.2.0, r39.2.1 | 13.2 | 10.16 | 3.12 |
| 7.2.2 | r39.2.2 | 13.2 (TensorRT built for 13.4) | 11.4 | 3.12 |

---

## 1. Jetson: first-time setup

```bash
git clone git@github.com:EvanJayChou/donkeycar.git
cd donkeycar
./jetson.sh pull       # downloads the prebuilt image for your JetPack
./jetson.sh setup      # creates your car folder at ~/mycar
./jetson.sh check      # confirms the GPU and TensorRT work
```

Then edit `~/mycar/myconfig.py` for your camera, steering and throttle
hardware, as for any Donkeycar. Use a USB camera (`CAMERA_TYPE = "V4L"`)
first, because it is the simplest to get working in Docker.

> If `docker` says *permission denied*, run `sudo usermod -aG docker $USER`
> once, then log out and back in.

### Prebuilt images

GitHub Actions builds the image on every push and publishes it to the
GitHub Container Registry, one tag per JetPack release. `./jetson.sh pull`
picks the right one, or pull it yourself:

```bash
docker pull ghcr.io/evanjaychou/donkeycar-jetson:jp7.2.1
```

| Tag | Contents |
|---|---|
| `jp7.2`, `jp7.2.1`, `jp7.2.2` | Latest build of the default branch for that JetPack |
| `jp7.2.1-<branch>` | Latest build of another branch, e.g. `jp7.2.1-jetson-upstream-sync` |
| `jp7.2.1-<commit>` | One fixed build per commit, e.g. `jp7.2.1-76e488a` |

Use the tag that matches your Jetson's JetPack (`cat /etc/nv_tegra_release`:
R39 revision 2.1 is 7.2.1). To try a branch build:
`TAG=jp7.2.1-jetson-upstream-sync ./jetson.sh pull`.

To build the image on the Jetson instead (for local changes to the code or
Dockerfile), run `./jetson.sh build`. It takes a while.

## 2. Jetson: drive and collect data

```bash
./jetson.sh drive
```

Open `http://<jetson-ip>:8887` in a browser to drive. Recorded data goes to
`~/mycar/data/`. Press `Ctrl+C` to stop.

## 3. Training machine: train and export to ONNX

First, install once, from the repo folder (Python 3.12):

```bash
pip install -e ".[pc,onnx]"
```

Copy the data from the car, then train:

```bash
scp -r <user>@<jetson-ip>:~/mycar/data ./mycar/
cd mycar
donkey train --tub ./data --model ./models/pilot_1.keras
```

Because `CREATE_ONNX = True` is set in the config, training writes
`models/pilot_1.onnx` next to the `.keras` model. It also checks that the
ONNX model gives the same outputs as the Keras model. For models trained
earlier, export by hand:

```bash
python scripts/export_onnx.py models/pilot_1.keras models/pilot_1.onnx
```

Copy the ONNX file to the car:

```bash
scp models/pilot_1.onnx <user>@<jetson-ip>:~/mycar/models/
```

## 4. Jetson: build the engine and drive on autopilot

```bash
./jetson.sh engine models/pilot_1.onnx
./jetson.sh drive models/pilot_1.engine
```

In the web UI, switch the mode to *Local Pilot* (or *Local Angle*). Test
with the wheels off the ground first.

There is no config to change. Passing a `.engine` file automatically uses
the TensorRT pilot.

---

## Command reference

| Command | What it does |
|---|---|
| `./jetson.sh pull` | Download the prebuilt image for this JetPack. Re-run to update. |
| `./jetson.sh build` | Build the image locally instead. Re-run after `git pull`. |
| `./jetson.sh setup` | Create `~/mycar` (first time only). |
| `./jetson.sh check` | Print the TensorRT version and GPU name. |
| `./jetson.sh engine FILE.onnx` | Build `FILE.engine` next to it. |
| `./jetson.sh drive [FILE.engine]` | Drive manually, or with the TensorRT autopilot. |
| `./jetson.sh shell` | Open a shell in the container, with the car folder at `/root/mycar`. |

Optional settings go in front of the command, for example
`CAR_DIR=~/car2 ./jetson.sh drive`:

- `CAR_DIR` sets the car folder. The default is `~/mycar`.
- `JETPACK_VERSION` sets the JetPack release the image is built for, such as
  `7.2.1`. By default it is read from the `nvidia-jetpack` package, or from
  `/etc/nv_tegra_release` (R39 revision 2.1 is 7.2.1). Set it when building
  the image on a machine other than the car.
- `L4T_REPO` overrides the NVIDIA apt repository, such as `r39.2`.
- `IMAGE` sets the Docker image name.

## Good to know

- **Update the image and rebuild engines after a JetPack upgrade.** Engines
  only work with the TensorRT version and GPU they were built on, and 7.2.2
  moves from TensorRT 10 to 11. After a JetPack update, re-run
  `./jetson.sh pull` (or `build`) and then `./jetson.sh engine`.
- **Power mode.** The Orin Nano may boot in a low-power mode. Check it with
  `sudo nvpmodel -q`, and use the MAXN / MAXN SUPER mode for best latency.
- **Model support.** Only image-only `linear` models are supported.
  Behavior, lidar, odometry, IMU and localizer setups stop at startup with
  an error, and training skips the ONNX export for them.
- **Image preprocessing.** The pilot scales images from 0–255 to 0–1, as in
  training. Cropping and masking come from the normal `TRANSFORMATIONS`
  setting, which runs before the pilot just as in training.
- **Not the same as `tensorrt_linear`.** That upstream model type uses TF-TRT
  and needs TensorFlow on the car. This setup does not.
- **CSI cameras.** The Argus socket is mounted automatically when present.
  CSI cameras need a GStreamer camera setup in `myconfig.py`.
- **ONNX export packages.** The export needs `numpy<2` because of tf2onnx.
  `pip install -e ".[onnx]"` takes care of that.
- **ONNX Runtime fallback.** If the TensorRT Python bindings cannot load the
  engine, the pilot can fall back to ONNX Runtime. This needs the matching
  `.onnx` file next to the engine and an ONNX Runtime GPU build.

## Verification order (first time on a new Jetson)

1. `./jetson.sh pull` (or `./jetson.sh build`) finishes. Every image build,
   including the GitHub one, includes an import check for TensorRT,
   cuda-python and trtexec.
2. `./jetson.sh check` prints the TensorRT version and the GPU name.
3. `./jetson.sh drive` with a USB camera, no model, in user mode.
4. Export ONNX on the training machine and confirm the reported max
   absolute difference is small.
5. `./jetson.sh engine models/pilot_1.onnx`.
6. Smoke-test latency on a recorded image: `./jetson.sh shell`, then
   `python3 /root/donkeycar/scripts/smoke_test_tensorrt.py
   models/pilot_1.engine data/images/<some>.jpg`.
7. `./jetson.sh drive models/pilot_1.engine` with the wheels off the ground,
   then on the track.
