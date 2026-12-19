#!/usr/bin/env bash
# One owner holds a separate DMA-BUF per queue until the controller stops.
set -euo pipefail
source "$(dirname "$0")/common.sh"
prepare_test 1 "$@"
gpu=$2
"$client" --hbm-probe "$gpu" 2>&1 | tee "$out/loopback.log"
if [[ $1 == --check ]]; then
    ./target/target_hbm probe-local "$gpu" 2>&1 | tee "$out/export.log"
    echo '[PASS] HBM kernel loopback and DMA-BUF/IPC export only, no SSD access'
    exit 0
fi

params=/sys/module/mflashkv_target/parameters
if ! grep -qxE 'Y|1' "$params/hbm"; then
    echo '[FAIL] expected a readable hbm=1 target, refusing DRAM' >&2
    exit 1
fi
IFS=, read -r -a targets < "$params/bdfs"
index=
shopt -s nocasematch
for i in "${!targets[@]}"; do
    if [[ ${targets[i]} == "$3" ]]; then index=$i; break; fi
done
if [[ -z $index ]]; then
    echo "[FAIL] SSD $3 not found in target list" >&2
    exit 1
fi

qids=()
for ((i=1; i<=bench_queues; ++i)); do qids+=("$i"); done
echo "[hbm] binding GPU=$gpu SSD=$3 index=$index QID=1..$bench_queues block=$5"
log="$out/hbm-owner.log"
label="HBM end-to-end verified"
if [[ $1 == --bench-* ]]; then label="HBM benchmark complete"; fi
./target/target_hbm local "$gpu" "$index" "${qids[@]}" >"$log" &
owner=$!
cleanup() {
    local rc=$?
    trap - EXIT
    trap '' INT TERM HUP
    # The client has closed its IPC mapping. STOP must complete before cuMemFree.
    kill -TERM "$owner" 2>/dev/null || true
    if ! wait "$owner"; then
        echo '[FAIL] HBM owner failed' >&2
        rc=1
    fi
    if ((rc == 0)); then
        echo "[PASS] $label and target $index stopped"
    fi
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
for ((attempt=0; attempt<300+10*(bench_queues-1); ++attempt)); do
    if grep -q '^HBM READY:' "$log" 2>/dev/null; then
        cat "$log"
        run_client 1 "$@"
        exit 0
    fi
    if ! kill -0 "$owner" 2>/dev/null; then
        echo '[FAIL] HBM owner exited before binding' >&2
        exit 1
    fi
    sleep 0.1
done
echo '[FAIL] HBM owner timed out while preparing queues' >&2
exit 1
