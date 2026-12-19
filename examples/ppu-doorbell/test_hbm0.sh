#!/usr/bin/env bash
# DRAM queues and DRAM data slots. No HBM owner or DMA-BUF required.
set -euo pipefail
source "$(dirname "$0")/common.sh"
prepare_test 0 "$@"
run_client 0 "$@"
if [[ $1 == --bench-* ]]; then
    echo '[PASS] DRAM benchmark complete'
fi
