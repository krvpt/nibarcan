#!/usr/bin/env bash
# nibarcan setup: checks the toolchain and GPU, builds nib for your GPU, and downloads the model files.
# Safe to re-run: finished downloads are skipped and interrupted ones resume.
#
# usage: ./setup.sh [--model FILE] [--no-vision] [--no-download] [--jobs N]
#   --model FILE    model file from the Hugging Face pack (default Inkling-2-Mini-NVFP4-Mixed.gguf)
#   --no-vision     skip the vision encoder (mmproj, ~330 MiB)
#   --no-download   build only
#   --jobs N        parallel build jobs (default: all cores)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

HF_REPO="degenmeowster/Inkling-2-Mini-Nib-Pack"
MODEL="Inkling-2-Mini-NVFP4-Mixed.gguf"
VISION=1
DOWNLOAD=1
JOBS="$(nproc 2>/dev/null || echo 4)"
while [ $# -gt 0 ]; do
    case "$1" in
        --model)       MODEL="$2"; shift 2 ;;
        --no-vision)   VISION=0; shift ;;
        --no-download) DOWNLOAD=0; shift ;;
        --jobs)        JOBS="$2"; shift 2 ;;
        -h|--help)     sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1 (try --help)" >&2; exit 2 ;;
    esac
done

say()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mwarning:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

# 1. Build tools -----------------------------------------------------------------------------------------------
say "Checking build tools"
pkg_hint="Debian/Ubuntu: sudo apt install build-essential cmake curl
  Fedora:        sudo dnf install gcc-c++ cmake curl
  Arch:          sudo pacman -S base-devel cmake curl"
command -v cmake >/dev/null 2>&1 || die "cmake not found. Install it:
  $pkg_hint"
command -v c++ >/dev/null 2>&1 || die "no C++ compiler found. Install one:
  $pkg_hint"
cmake_ver="$(cmake --version | head -1 | grep -o -E '[0-9]+\.[0-9]+' | head -1)"
if [ "$(printf '%s\n3.21\n' "$cmake_ver" | sort -V | head -1)" != "3.21" ]; then
    die "cmake $cmake_ver is too old (need 3.21 or newer)"
fi

rocm="${ROCM_PATH:-}"
if [ -z "$rocm" ]; then
    if [ -x /opt/rocm/bin/hipcc ]; then
        rocm=/opt/rocm
    elif command -v hipcc >/dev/null 2>&1; then
        rocm="$(dirname "$(dirname "$(command -v hipcc)")")"
    fi
fi
if [ -z "$rocm" ] || [ ! -x "$rocm/bin/hipcc" ]; then
    msg="ROCm (hipcc) not found. Install ROCm for your distribution first:
  https://rocm.docs.amd.com/projects/install-on-linux/en/latest/
  Fedora: sudo dnf install hipcc rocm-hip-devel rocminfo
  Arch:   sudo pacman -S rocm-hip-sdk"
    if [ -e /run/ostree-booted ]; then
        msg="$msg

This looks like an image-based system (Bazzite, Silverblue, Kinoite...). Build inside a distrobox instead:
  distrobox create --name nibarcan --image registry.fedoraproject.org/fedora:45
  distrobox enter nibarcan
  sudo dnf install -y cmake gcc-c++ curl hipcc rocm-hip-devel rocminfo
  ./setup.sh"
    fi
    die "$msg"
fi
say "ROCm found at $rocm"

# 2. GPU ---------------------------------------------------------------------------------------------------------
say "Detecting AMD GPU"
[ -e /dev/kfd ] || die "/dev/kfd is missing: the amdgpu kernel driver is not loaded, or this container has no GPU access
  (podman/docker: add --device /dev/kfd --device /dev/dri)."
if [ ! -r /dev/kfd ] || [ ! -w /dev/kfd ]; then
    die "no permission to use /dev/kfd. Add yourself to the render and video groups, then log out and back in:
  sudo usermod -aG render,video \$USER"
fi

supported=" gfx1100 gfx1101 gfx1102 gfx1103 gfx1200 gfx1201 "
targets=""
for props in /sys/class/kfd/kfd/topology/nodes/*/properties; do
    v="$(awk '$1 == "gfx_target_version" { print $2 }' "$props" 2>/dev/null || true)"
    [ -n "$v" ] && [ "$v" != 0 ] || continue
    arch="$(printf 'gfx%d%d%x' $((v / 10000)) $((v / 100 % 100)) $((v % 100)))"
    case "$supported" in
        *" $arch "*) case " $targets " in *" $arch "*) ;; *) targets="${targets:+$targets;}$arch" ;; esac ;;
        *) say "  skipping $arch (not supported by nib)" ;;
    esac
done
[ -n "$targets" ] || die "no supported GPU found. nib needs an RDNA3 or RDNA4 Radeon (gfx1100-gfx1103, gfx1200, gfx1201)."
say "  building for: $targets"
[ "$targets" = gfx1100 ] || warn "nibarcan's tuned kernels were validated on the RX 7900 XTX (gfx1100) only.
  On $targets the build uses nib's default kernels."

vram=0
for f in /sys/class/drm/card*/device/mem_info_vram_total; do
    [ -r "$f" ] || continue
    b="$(cat "$f")"; [ "$b" -gt "$vram" ] && vram="$b"
done
vram_gib=$((vram / 1024 / 1024 / 1024))
if [ "$vram" -gt 0 ] && [ "$vram_gib" -lt 19 ]; then
    warn "your GPU reports ${vram_gib} GiB of VRAM. The default model needs about 17 GiB for weights alone,
  so a 20 GB or larger card is required."
fi

# 3. Build -------------------------------------------------------------------------------------------------------
say "Building (this takes a few minutes)"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DROCM_PATH="$rocm" -DGPU_TARGET="$targets" >/dev/null
cmake --build build -j "$JOBS"
[ -x build/nib ] || die "build finished without producing build/nib"

# 4. Models ------------------------------------------------------------------------------------------------------
fetch() {   # fetch FILE: download models/FILE from the Hugging Face pack unless it is already complete
    local file="$1" dest="models/$1"
    if [ -s "$dest" ]; then
        say "  $file: already downloaded"
        return
    fi
    say "  $file"
    local url="https://huggingface.co/$HF_REPO/resolve/main/$file"
    if command -v curl >/dev/null 2>&1; then
        curl -fL --retry 5 --retry-delay 3 -C - -o "$dest.part" "$url" || die "download failed: $url"
    elif command -v wget >/dev/null 2>&1; then
        wget -c -O "$dest.part" "$url" || die "download failed: $url"
    else
        die "neither curl nor wget is installed"
    fi
    mv "$dest.part" "$dest"
}

if [ "$DOWNLOAD" = 1 ]; then
    mkdir -p models
    need=$((19 * 1000 * 1000 * 1000))
    free="$(df -P -B1 models | awk 'NR == 2 { print $4 }')"
    if [ ! -s "models/$MODEL" ] && [ "${free:-0}" -lt "$need" ]; then
        die "not enough disk space in $(pwd)/models: about 19 GB needed, $((free / 1000 / 1000 / 1000)) GB free"
    fi
    say "Downloading model files from huggingface.co/$HF_REPO"
    fetch "$MODEL"
    fetch "mtp.safetensors"
    fetch "draft_shortlist.bin"
    if [ "$VISION" = 1 ]; then fetch "mmproj-Inkling-2-Mini-Q8_0.gguf"; fi
fi

say "Done. Start the server with ./run.sh, then open http://127.0.0.1:4444 in your browser."
if [ "$MODEL" != "Inkling-2-Mini-NVFP4-Mixed.gguf" ]; then
    say "You picked $MODEL, so start it with: NIB_MODEL=models/$MODEL ./run.sh"
fi
