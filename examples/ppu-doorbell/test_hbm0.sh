#!/usr/bin/env bash
# DRAM queues and DRAM data slots. No HBM owner or DMA-BUF required.
set -euo pipefail
source "$(dirname "$0")/common.sh"
prepare_test 0 "$@"
"$client" "$@" 2>&1 | tee "$out/client.log"
