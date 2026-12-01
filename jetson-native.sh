#!/usr/bin/env bash
# One-stop helper for running Donkeycar directly on a Jetson Orin
# (JetPack 7.2+, L4T r39, Ubuntu 24.04, Python 3.12), without Docker.
# Everything is installed into a Python venv that also sees the JetPack
# TensorRT and OpenCV packages.
# Run ./jetson-native.sh with no arguments for usage. See docs/JETSON_NATIVE.md.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${VENV:-$HOME/env}"
CAR_DIR="${CAR_DIR:-$HOME/mycar}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
TRT_BIN="${TRT_BIN:-/usr/src/tensorrt/bin}"

usage() {
  cat <<EOF
Usage: ./jetson-native.sh <command> [args]

  install          Install system packages (sudo) and Donkeycar into $VENV
  setup            Create the car folder at $CAR_DIR (first time only)
  check            Verify CUDA / TensorRT work from the venv
  engine FILE.onnx Turn an ONNX model from training into a TensorRT .engine
  drive [FILE]     Drive; with FILE.engine the TensorRT autopilot is used

Settings (optional environment variables):
  VENV=$VENV   CAR_DIR=$CAR_DIR   CUDA_HOME=$CUDA_HOME

To use donkey commands yourself: source $VENV/bin/activate
EOF
}

# Native installs use the host's JetPack directly, so it must be L4T r39
# (JetPack 7.2+): that is what provides Ubuntu 24.04 / Python 3.12 (needed by
# Donkeycar 5.4) and the CUDA 13 that the pinned cuda-bindings expects.
require_jetpack7() {
  local release=/etc/nv_tegra_release major
  if [[ ! -r $release ]]; then
    echo "No $release: this does not look like a Jetson." >&2
    exit 1
  fi
  major=$(sed -n 's/^# R\([0-9]*\) .*/\1/p' "$release")
  if [[ $major != 39 ]]; then
    echo "Native install needs JetPack 7.2+ (L4T r39); this Jetson is L4T R$major." >&2
    echo "Upgrade JetPack, or use the Docker setup in docs/JETSON_DOCKER.md." >&2
    exit 1
  fi
  if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then
    echo "Donkeycar needs Python 3.12+; python3 is $(python3 --version)." >&2
    exit 1
  fi
}

# The TensorRT Python bindings and trtexec must match the TensorRT libraries
# JetPack already installed, or engines will not load. Read that version from
# the installed libnvinfer package (libnvinfer10, libnvinfer11, ...).
installed_trt_version() {
  dpkg-query -W -f='${Status} ${Version}\n' 'libnvinfer[0-9]*' 2>/dev/null \
    | awk '$3 == "installed" {print $4}' | sort -V | tail -n 1
}

# Add CUDA and trtexec to PATH whenever the venv is activated (idempotent).
patch_activate() {
  local activate="$VENV/bin/activate" marker="# donkeycar-jetson-native"
  grep -q "$marker" "$activate" && return
  cat >>"$activate" <<EOF

$marker
export CUDA_HOME="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$TRT_BIN:\$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
EOF
}

do_install() {
  require_jetpack7
  local trt
  trt=$(installed_trt_version)
  if [[ -z $trt ]]; then
    echo "TensorRT is not installed. Install the JetPack components first:" >&2
    echo "  sudo apt update && sudo apt install nvidia-jetpack" >&2
    exit 1
  fi
  echo "Host TensorRT: $trt"

  sudo apt-get update
  sudo apt-get install -y --no-install-recommends \
    "python3-libnvinfer=$trt" "libnvinfer-bin=$trt" \
    python3-venv python3-dev build-essential git pkg-config \
    python3-opencv python3-numpy \
    libgl1 libglib2.0-0 libgomp1 \
    i2c-tools v4l-utils libv4l-dev libjpeg-dev libpng-dev

  # Ubuntu 24.04 marks the system Python as externally managed (PEP 668), so
  # use a venv. --system-site-packages keeps the apt TensorRT bindings and
  # OpenCV visible; numpy stays <2 because the apt OpenCV is built against 1.x.
  if [[ ! -x $VENV/bin/python ]]; then
    python3 -m venv --system-site-packages "$VENV"
  fi
  patch_activate
  "$VENV/bin/pip" install --upgrade pip setuptools wheel
  "$VENV/bin/pip" install "numpy<2" -e "$REPO_DIR[jetson]"

  # Docker ran privileged; natively, the user needs these groups for the
  # camera (video), PCA9685 / OLED (i2c), serial controllers (dialout) and
  # Jetson.GPIO (gpio). Only groups that exist on this system are added.
  local groups=() g
  for g in video i2c dialout gpio; do
    if getent group "$g" >/dev/null && ! id -nG "$USER" | grep -qw "$g"; then
      groups+=("$g")
    fi
  done
  if [[ ${#groups[@]} -gt 0 ]]; then
    sudo usermod -aG "$(IFS=,; echo "${groups[*]}")" "$USER"
    echo "Added $USER to: ${groups[*]}. Log out and back in for this to apply."
  fi

  echo "Installed. Next: ./jetson-native.sh check, then ./jetson-native.sh setup"
}

# Run a command with the venv, CUDA and trtexec on PATH, inside the car folder.
run_native() {
  if [[ ! -x $VENV/bin/donkey ]]; then
    echo "Donkeycar is not installed in $VENV yet; run: ./jetson-native.sh install" >&2
    exit 1
  fi
  mkdir -p "$CAR_DIR"
  (
    export VIRTUAL_ENV="$VENV" CUDA_HOME
    export PATH="$VENV/bin:$CUDA_HOME/bin:$TRT_BIN:$PATH"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    cd "$CAR_DIR"
    "$@"
  )
}

require_car() {
  if [[ ! -f "$CAR_DIR/manage.py" ]]; then
    echo "No car folder at $CAR_DIR yet; run: ./jetson-native.sh setup" >&2
    exit 1
  fi
}

# Accept an absolute path or one relative to CAR_DIR; print an absolute path.
car_file() {
  local file="$1"
  [[ $file == /* ]] || file="$CAR_DIR/$file"
  if [[ ! -f $file ]]; then
    echo "File not found: $file" >&2
    exit 1
  fi
  echo "$file"
}

cmd="${1:-}"
[[ $# -gt 0 ]] && shift
case "$cmd" in
  install)
    do_install
    ;;
  setup)
    if [[ -f "$CAR_DIR/manage.py" ]]; then
      echo "Car folder already exists at $CAR_DIR"
    else
      run_native donkey createcar --path "$CAR_DIR" --template complete
      echo "Car created at $CAR_DIR. Edit $CAR_DIR/myconfig.py for your hardware."
    fi
    ;;
  check)
    run_native python -c 'import tensorrt; from cuda.bindings import runtime as rt
err, props = rt.cudaGetDeviceProperties(0); assert int(err) == 0, err
print("TensorRT", tensorrt.__version__); print("GPU", props.name.decode())'
    run_native bash -c 'trtexec --version 2>&1 | head -n 1'
    ;;
  engine)
    [[ $# -ge 1 ]] || { echo "usage: ./jetson-native.sh engine models/pilot_1.onnx" >&2; exit 1; }
    onnx=$(car_file "$1")
    run_native bash "$REPO_DIR/scripts/build_trt_engine.sh" "$onnx"
    echo "Now drive with: ./jetson-native.sh drive ${1%.onnx}.engine"
    ;;
  drive)
    require_car
    if [[ $# -ge 1 ]]; then
      model=$(car_file "$1")
      run_native python manage.py drive --model "$model"
    else
      run_native python manage.py drive
    fi
    ;;
  *)
    usage
    [[ -z "$cmd" || "$cmd" == "help" || "$cmd" == "-h" ]] || exit 1
    ;;
esac
