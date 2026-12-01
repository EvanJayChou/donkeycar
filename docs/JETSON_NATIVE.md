# Donkeycar on Jetson Orin Nano (native install + TensorRT)

This installs Donkeycar directly on the Jetson, in a Python virtual
environment (venv), without Docker. It uses the CUDA, TensorRT and OpenCV
that JetPack already installed on the Jetson. The workflow and commands
match the [Docker setup](JETSON_DOCKER.md); pick one or the other.

| | Native (this page) | Docker |
|---|---|---|
| Install | `./jetson-native.sh install` (a few minutes) | `./jetson.sh pull` |
| Code changes | Take effect immediately (editable install) | Need `./jetson.sh build` |
| Hardware access | Your user, via the `video`/`i2c`/`dialout`/`gpio` groups | Privileged container |
| JetPack upgrade | Re-run `install`, rebuild engines | Pull a new image, rebuild engines |
| Isolation | Shares the Jetson's system Python packages | Fully separate |

Two machines are involved:

- **Training machine** (laptop or GPU cluster): trains the model and exports
  it to ONNX.
- **Jetson** (on the car): runs Donkeycar and converts the ONNX model into a
  TensorRT `.engine` file for fast inference.

```
 Training machine                          Jetson (native venv)
 ────────────────                          ────────────────────
 donkey train ──► pilot_1.keras            ./jetson-native.sh engine models/pilot_1.onnx
              └─► pilot_1.onnx ── copy ──►   └─► pilot_1.engine
                                           ./jetson-native.sh drive models/pilot_1.engine
```

## Requirements

- Jetson Orin (Nano, NX or AGX) on **JetPack 7.2 or newer** (Jetson Linux /
  L4T r39.2, Ubuntu 24.04, Python 3.12). Check with
  `cat /etc/nv_tegra_release`; it must say `R39`.
- The JetPack components installed on the Jetson (CUDA, TensorRT). SD-card
  images and SDK Manager usually include them. If not:
  `sudo apt update && sudo apt install nvidia-jetpack`.

JetPack 6 (L4T r36) is not supported natively: it ships Python 3.10, and
Donkeycar 5.4 needs Python 3.12+.

---

## 1. Jetson: first-time setup

```bash
git clone git@github.com:EvanJayChou/donkeycar.git
cd donkeycar
git switch jetson-native
./jetson-native.sh install   # system packages (asks for sudo) + venv at ~/env
# log out and back in if it says it added you to groups
./jetson-native.sh check     # confirms the GPU and TensorRT work
./jetson-native.sh setup     # creates your car folder at ~/mycar
```

`install` does the following:

1. Installs the TensorRT Python bindings and `trtexec` at **exactly** the
   TensorRT version JetPack already installed. Engines only load with the
   TensorRT version that built them.
2. Creates a venv at `~/env` with `--system-site-packages`, so the apt
   TensorRT bindings and OpenCV are visible from it.
3. Installs this repo into the venv in editable mode:
   `pip install -e ".[jetson]"` (with `numpy<2`, because the apt OpenCV is
   built against numpy 1.x).
4. Adds your user to the `video`, `i2c`, `dialout` and `gpio` groups, so you
   can use the camera, PCA9685, serial controllers and GPIO without `sudo`.

Then edit `~/mycar/myconfig.py` for your camera, steering and throttle
hardware, as for any Donkeycar.

### Using `donkey` commands directly

The helper script is optional. To work like a normal Donkeycar install:

```bash
source ~/env/bin/activate     # also puts CUDA and trtexec on PATH
cd ~/mycar
python manage.py drive
```

Add `source ~/env/bin/activate` to `~/.bashrc` to activate it in every new
terminal.

## 2. Jetson: drive and collect data

```bash
./jetson-native.sh drive
```

Open `http://<jetson-ip>:8887` in a browser to drive. Recorded data goes to
`~/mycar/data/`. Press `Ctrl+C` to stop.

## 3. Training machine: train and export to ONNX

This step is the same as in the [Docker guide](JETSON_DOCKER.md#3-training-machine-train-and-export-to-onnx):

```bash
pip install -e ".[pc,onnx]"          # once, Python 3.12
scp -r <user>@<jetson-ip>:~/mycar/data ./mycar/
cd mycar
donkey train --tub ./data --model ./models/pilot_1.keras   # also writes pilot_1.onnx
scp models/pilot_1.onnx <user>@<jetson-ip>:~/mycar/models/
```

## 4. Jetson: build the engine and drive on autopilot

```bash
./jetson-native.sh engine models/pilot_1.onnx
./jetson-native.sh drive models/pilot_1.engine
```

In the web UI, switch the mode to *Local Pilot* (or *Local Angle*). Test
with the wheels off the ground first.

---

## Command reference

| Command | What it does |
|---|---|
| `./jetson-native.sh install` | Install system packages and Donkeycar into the venv. Safe to re-run. |
| `./jetson-native.sh setup` | Create `~/mycar` (first time only). |
| `./jetson-native.sh check` | Print the TensorRT version and GPU name. |
| `./jetson-native.sh engine FILE.onnx` | Build `FILE.engine` next to it. |
| `./jetson-native.sh drive [FILE.engine]` | Drive manually, or with the TensorRT autopilot. |

Paths can be relative to the car folder or absolute. Optional settings go in
front of the command, for example `CAR_DIR=~/car2 ./jetson-native.sh drive`:

- `VENV` sets the venv folder. The default is `~/env`.
- `CAR_DIR` sets the car folder. The default is `~/mycar`.
- `CUDA_HOME` sets the CUDA folder. The default is `/usr/local/cuda`.

## Good to know

- **Updating.** `git pull` is enough for Python code changes, because the
  install is editable. Re-run `./jetson-native.sh install` when
  `pyproject.toml` changes.
- **After a JetPack upgrade,** re-run `./jetson-native.sh install` so the
  TensorRT bindings match the new TensorRT, then rebuild every engine with
  `./jetson-native.sh engine`. JetPack 7.2.2 moves from TensorRT 10 to 11.
- **Do not `pip install` numpy 2, OpenCV or TensorRT into the venv.** They
  would shadow the JetPack versions. If something pulls in numpy 2, run
  `pip install "numpy<2"` again.
- **Power mode.** The Orin Nano may boot in a low-power mode. Check it with
  `sudo nvpmodel -q`, and use the MAXN / MAXN SUPER mode for best latency.
- **CSI cameras** work directly (no socket to mount), but need a GStreamer
  camera setup in `myconfig.py`.
- **Model support, preprocessing and ONNX Runtime fallback** are the same as
  in the [Docker guide](JETSON_DOCKER.md#good-to-know).

## Verification order (first time on a new Jetson)

1. `./jetson-native.sh install` finishes without errors.
2. `./jetson-native.sh check` prints the TensorRT version and the GPU name.
3. `./jetson-native.sh drive` with a USB camera, no model, in user mode.
4. Export ONNX on the training machine and confirm the reported max
   absolute difference is small.
5. `./jetson-native.sh engine models/pilot_1.onnx`.
6. Smoke-test latency on a recorded image:
   `source ~/env/bin/activate && cd ~/mycar && python ~/donkeycar/scripts/smoke_test_tensorrt.py models/pilot_1.engine data/images/<some>.jpg`.
7. `./jetson-native.sh drive models/pilot_1.engine` with the wheels off the
   ground, then on the track.
