#!/usr/bin/env bash
# One-stop helper for running Donkeycar in Docker on a Jetson Orin
# (JetPack 7.2+, L4T r39).
# Run ./jetson.sh with no arguments for usage. See docs/JETSON_DOCKER.md.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${IMAGE:-donkeycar-jetson}"
CAR_DIR="${CAR_DIR:-$HOME/mycar}"
DOCKER="${DOCKER:-docker}"

usage() {
  cat <<EOF
Usage: ./jetson.sh <command> [args]

  pull             Download the prebuilt image for this JetPack (fastest)
  build            Build the image locally instead of pulling it
  setup           Create the car folder at $CAR_DIR (first time only)
  check            Verify CUDA / TensorRT work inside the container
  engine FILE.onnx Turn an ONNX model from training into a TensorRT .engine
  drive [FILE]     Drive; with FILE.engine the TensorRT autopilot is used
  shell            Open a bash shell in the container (car folder mounted)

Settings (optional environment variables):
  CAR_DIR=$CAR_DIR   IMAGE=$IMAGE   JETPACK_VERSION=<auto>   DOCKER=$DOCKER
  REGISTRY_IMAGE=<auto, ghcr.io/OWNER/donkeycar-jetson>   TAG=<auto, jpX.Y.Z>
EOF
}

# Prebuilt images are published by .github/workflows/jetson-image.yml to
# ghcr.io/<owner>/donkeycar-jetson, where <owner> is the GitHub account this
# checkout was cloned from (so forks and upstream each use their own images).
registry_image() {
  if [[ -n "${REGISTRY_IMAGE:-}" ]]; then echo "$REGISTRY_IMAGE"; return; fi
  local url owner
  url=$(git -C "$REPO_DIR" remote get-url origin 2>/dev/null || true)
  owner=$(echo "$url" | sed -n 's#.*github\.com[:/]\([^/]*\)/.*#\1#p')
  echo "ghcr.io/$(echo "${owner:-evanjaychou}" | tr '[:upper:]' '[:lower:]')/donkeycar-jetson"
}

# The image's CUDA/TensorRT must match the host JetPack, so detect it:
# first from the nvidia-jetpack package ("7.2.1-b49" -> 7.2.1), then from
# /etc/nv_tegra_release ("R39 (release), REVISION: 2.1" -> 7.2.1).
# Override with JETPACK_VERSION=7.2.x when building on another machine.
detect_jetpack() {
  if [[ -n "${JETPACK_VERSION:-}" ]]; then echo "$JETPACK_VERSION"; return; fi
  local version
  version=$(dpkg-query -W -f='${Version}' nvidia-jetpack 2>/dev/null || true)
  if [[ -n $version ]]; then echo "${version%%-*}"; return; fi
  local release=/etc/nv_tegra_release major rev
  if [[ -r $release ]]; then
    major=$(sed -n 's/^# R\([0-9]*\) .*/\1/p' "$release")
    rev=$(sed -n 's/.*REVISION: \([0-9.]*\),.*/\1/p' "$release")
    if [[ $major == 39 && -n $rev ]]; then
      rev=${rev%.0}
      echo "7.$rev"; return
    fi
    if [[ -n $major && $major != 39 ]]; then
      echo "This image targets JetPack 7.2+ (L4T r39); host is L4T R$major." >&2
      echo "Upgrade JetPack, or set JETPACK_VERSION to override." >&2
      exit 1
    fi
  fi
  echo "7.2.1"
}

# Run a command in the container with GPU, camera, I2C/serial and the car
# folder mounted at /root/mycar. Web UI: http://<jetson-ip>:8887
run_container() {
  mkdir -p "$CAR_DIR"
  local tty=()
  [[ -t 0 ]] && tty=(-it)
  local argus=()
  [[ -e /tmp/argus_socket ]] && argus=(-v /tmp/argus_socket:/tmp/argus_socket)
  # The container runs as root; hand files it creates (config, tubs, engines)
  # back to the host user afterwards so they can be edited without sudo.
  "$DOCKER" run "${tty[@]}" --rm --runtime nvidia --network host --privileged \
    -v /dev:/dev "${argus[@]}" -v "$CAR_DIR:/root/mycar" \
    -w /root/mycar "$IMAGE" -lc \
    "$*; status=\$?; chown -R $(id -u):$(id -g) /root/mycar; exit \$status"
}

require_car() {
  if [[ ! -f "$CAR_DIR/manage.py" ]]; then
    echo "No car folder at $CAR_DIR yet; run: ./jetson.sh setup" >&2
    exit 1
  fi
}

# Accept a path on the host inside CAR_DIR, or one relative to CAR_DIR, and
# print it relative to CAR_DIR for use inside the container.
car_relative() {
  local file="$1"
  if [[ "$file" == "$CAR_DIR"/* ]]; then file="${file#"$CAR_DIR"/}"; fi
  if [[ "$file" == /* ]]; then
    echo "$1 must be inside $CAR_DIR (e.g. $CAR_DIR/models/)" >&2
    exit 1
  fi
  if [[ ! -f "$CAR_DIR/$file" ]]; then
    echo "File not found: $CAR_DIR/$file" >&2
    exit 1
  fi
  echo "$file"
}

cmd="${1:-}"
[[ $# -gt 0 ]] && shift
case "$cmd" in
  pull)
    jetpack=$(detect_jetpack)
    remote="$(registry_image):${TAG:-jp$jetpack}"
    echo "Pulling $remote (JetPack $jetpack)"
    "$DOCKER" pull "$remote"
    # Tag it under the local name so setup/check/drive use it unchanged.
    "$DOCKER" tag "$remote" "$IMAGE"
    echo "Ready. Next: ./jetson.sh setup (first time) or ./jetson.sh drive"
    ;;
  build)
    jetpack=$(detect_jetpack)
    # JetPack 7.X.Y packages live in the r39.X repo (7.2.x -> r39.2).
    minor=$(echo "$jetpack" | cut -d. -f2)
    repo="${L4T_REPO:-r39.$minor}"
    echo "Building $IMAGE for JetPack $jetpack (apt repo $repo)"
    "$DOCKER" build -f "$REPO_DIR/Dockerfile.jetson" \
      --build-arg "JETPACK_VERSION=$jetpack" --build-arg "L4T_REPO=$repo" \
      -t "$IMAGE" "$REPO_DIR"
    ;;
  setup)
    if [[ -f "$CAR_DIR/manage.py" ]]; then
      echo "Car folder already exists at $CAR_DIR"
    else
      run_container "donkey createcar --path /root/mycar --template complete"
      echo "Car created at $CAR_DIR. Edit $CAR_DIR/myconfig.py for your hardware."
    fi
    ;;
  check)
    run_container "python3 -c 'import tensorrt; from cuda.bindings import runtime as rt; \
err, props = rt.cudaGetDeviceProperties(0); assert int(err) == 0, err; \
print(\"TensorRT\", tensorrt.__version__); print(\"GPU\", props.name.decode())' \
      && trtexec --version 2>&1 | head -n 1"
    ;;
  engine)
    [[ $# -ge 1 ]] || { echo "usage: ./jetson.sh engine models/pilot_1.onnx" >&2; exit 1; }
    onnx=$(car_relative "$1")
    run_container "bash /root/donkeycar/scripts/build_trt_engine.sh '$onnx'"
    echo "Now drive with: ./jetson.sh drive ${onnx%.onnx}.engine"
    ;;
  drive)
    require_car
    if [[ $# -ge 1 ]]; then
      model=$(car_relative "$1")
      run_container "python3 manage.py drive --model '$model'"
    else
      run_container "python3 manage.py drive"
    fi
    ;;
  shell)
    run_container "bash"
    ;;
  *)
    usage
    [[ -z "$cmd" || "$cmd" == "help" || "$cmd" == "-h" ]] || exit 1
    ;;
esac
