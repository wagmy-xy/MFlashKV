# Shared setup for the two local PPU tests. Build userspace only.
usage() {
    echo "Usage: bash $0 --check PPU_BDF" >&2
    echo "       bash $0 --overwrite PPU_BDF SSD_BDF QID BLOCK_ID" >&2
    echo "       bash $0 --bench-read|--bench-overwrite PPU_BDF SSD_BDF QID FIRST BLOCKS" >&2
    echo 'Write modes permanently overwrite one 4 KiB block or the specified benchmark range.' >&2
    echo 'BENCH_QUEUES=1,2,4,... selects consecutive queues starting at QID. BENCH_QDS is per queue.' >&2
    echo 'HBM requires starting QID 1 and stops the selected target.' >&2
    exit 2
}

prepare_test() {
    local mode=$1
    shift
    local pci='^[[:xdigit:]]{4}:[[:xdigit:]]{2}:[01][[:xdigit:]]\.[0-7]$'
    [[ ${2:-} =~ $pci ]] || usage
    case "$1" in
        --check) [[ $# == 2 ]] || usage ;;
        --overwrite|--bench-read|--bench-overwrite)
            if [[ $1 == --overwrite ]]; then
                [[ $# == 5 ]] || usage
            else
                [[ $# == 6 && $6 =~ ^[1-9][0-9]*$ ]] || usage
            fi
            [[ $3 =~ $pci && $4 =~ ^[1-9][0-9]*$ && $5 =~ ^[0-9]+$ ]] || usage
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
    bench_queues=1
    if [[ $1 == --bench-* ]]; then
        # Reject invalid ranges and sweep settings before starting the HBM owner.
        bench_queues=$("$client" --bench-plan "${@:2}")
    fi
}

run_client() {
    local mode=$1
    shift
    if [[ $1 == --bench-* ]]; then
        "$client" "$@" "$mode" 2>&1 | tee "$out/client.log"
        sed -n 's/^\[csv\] //p' "$out/client.log" > "$out/results.csv"
        awk -F, '
            NR == 1 {
                for (i=1; i<=NF; ++i) col[$i]=i
                printf "%-5s %-5s %4s %4s %7s %12s %11s %11s %11s %11s %11s\n",
                       "Mode", "Op", "NQ", "QD", "TotalQD", "IOPS", "MiB/s", "Avg_us", "P50_us", "P95_us", "P99_us"
                next
            }
            { printf "%-5s %-5s %4d %4d %7d %12.0f %11.2f %11.2f %11.2f %11.2f %11.2f\n",
                     $col["pattern"], $col["op"], $col["queues"], $col["qd"], $col["total_qd"],
                     $col["iops"], $col["MiB_s"],
                     $col["batch_avg_us"], $col["batch_p50_us"], $col["batch_p95_us"], $col["batch_p99_us"] }
            END { if (NR < 2) exit 1 }
        ' "$out/results.csv"
        echo "Results: $PWD/$out/results.csv"
    elif [[ $mode == 1 ]]; then
        "$client" --hbm-overwrite "$2" "$3" "$4" "$5" 2>&1 | tee "$out/client.log"
    else
        "$client" "$@" 2>&1 | tee "$out/client.log"
    fi
}
