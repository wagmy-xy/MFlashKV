# Shared setup for the two local PPU tests. Build userspace only.
usage() {
    echo "Usage: bash $0 --check PPU_BDF" >&2
    echo "       bash $0 --overwrite PPU_BDF SSD_BDF QID BLOCK_ID" >&2
    echo 'Overwrites one 4096-byte block. HBM requires QID 1 and stops the selected target.' >&2
    exit 2
}

prepare_test() {
    local mode=$1
    shift
    local pci='^[[:xdigit:]]{4}:[[:xdigit:]]{2}:[01][[:xdigit:]]\.[0-7]$'
    [[ ${2:-} =~ $pci ]] || usage
    case "$1" in
        --check) [[ $# == 2 ]] || usage ;;
        --overwrite)
            [[ $# == 5 && $3 =~ $pci && $4 =~ ^[1-9][0-9]*$ && $5 =~ ^[0-9]+$ ]] || usage
            [[ $mode == 0 || $4 == 1 ]] || usage
            ;;
        *) usage ;;
    esac

    cd "$(dirname "${BASH_SOURCE[0]}")/../.."
    unset BUILD MFLASHKV_TARGET_DEVICE
    local sdk=${PPU_SDK:-${PPU_HOME:-/usr/local/PPU_SDK}}
    local cuda=${CUDA_HOME:-$sdk/CUDA_SDK}
    export LD_LIBRARY_PATH="$cuda/lib64:$cuda/lib:$sdk/lib:$sdk/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    mkdir -p runs
    out=$(mktemp -d "runs/ppu-hbm$mode.XXXXXXXX")
    echo "Logs: $PWD/$out"
    client=$PWD/build/cuda-local/sdk/d256/ppu/local_rw
    if ! make -B -j8 cuda-local PPU=1 ARCH=sdk DEPTH=256 CUDA="$cuda" >"$out/build.log" 2>&1; then
        tail -40 "$out/build.log" >&2
        exit 1
    fi
    if [[ $mode == 1 ]] && ! make -B -C target target_hbm CUDA="$cuda" >>"$out/build.log" 2>&1; then
        tail -40 "$out/build.log" >&2
        exit 1
    fi
    if grep -i 'unsupported instruction' "$out/build.log"; then
        echo '[FAIL] unsupported PPU instruction, skipping execution' >&2
        exit 1
    fi
}
