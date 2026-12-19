# Local PPU tests

Run from the repository root in the Linux PPU SDK environment. Both tests use
the SDK's CUDA compatibility layer, SDK default architecture, depth 256 and
the PPU doorbell store. Set `CUDA_HOME` or `PPU_SDK` if the SDK is installed
outside `/usr/local/PPU_SDK`. Use full PCI addresses to select devices even
when the container renumbers them.

## Preflight without SSD access

```bash
PPU_BDF=0000:08:00.0
bash examples/ppu-doorbell/test_hbm0.sh --check "$PPU_BDF"
bash examples/ppu-doorbell/test_hbm1.sh --check "$PPU_BDF"
```

Both cases run the submit and finish kernels on private PPU memory with
synthetic completions. The HBM case also exports the full allocation as a
DMA-BUF and a CUDA IPC handle. Neither check opens the target, consumes a
QID, tests PCIe doorbells or verifies SSD DMA. For a separate SDK export
comparison, see [compare.sh](../ppu-dmabuf/README.md).

## SSD round trips

**Each --overwrite command permanently replaces one 4096-byte block.** Use
an exclusive scratch SSD and set `BLOCK_ID` to an expendable absolute 4 KiB
block number in decimal. Confirm the BDF and serial on the host first.
The scripts never change the host driver, bind SSDs or reload the target.

Build the local module on the host with `make -C target TRANSPORT=local`.
Follow the [target setup](../../README.md#local-ssd) for your SSD. Configure each case
separately with the indicated module parameters. Use a fresh QID each time.
The caller needs CAP_SYS_RAWIO, access to `/dev/mflashkv_target` and read
access to the module's `bdfs` and `hbm` parameters. Keep the target configuration
fixed throughout a run. Arguments are PPU BDF, SSD BDF, QID and block number.

### DRAM queues and payloads

With `hbm=0 queue_count=1 queue_depth=256` on the host, run in the container

```bash
bash examples/ppu-doorbell/test_hbm0.sh --overwrite 0000:08:00.0 0000:18:00.0 1 "${BLOCK_ID:?set a scratch block}"
```

Expect `staging=DRAM`, three submitted commands, two verified reads and
a final `[PASS]`. The client releases the link and retires the QID.

### HBM queues and payloads

Reinitialize the dedicated target with `hbm=1 queue_count=1 queue_depth=256`
before running this case. The owner stops the entire selected SSD target
after the client exits, including on client failure.

```bash
bash examples/ppu-doorbell/test_hbm1.sh --overwrite 0000:08:00.0 0000:18:00.0 1 "${BLOCK_ID:?set a scratch block}"
```

The owner exports a single allocation via DMA-BUF for the SSD and IPC for
the client. Both tests write one seeded page with FUA, poison the application
buffers and check two full readbacks. HBM additionally prefills the raw slots
and verifies four SQEs, their PRP1 addresses, both payloads and the extra
ordering read into slot 255. Expect `staging=HBM`, four submitted commands
and a final `[PASS] HBM end-to-end verified and target ... stopped`.
If STOP fails, keep the owner alive while it retries to protect the allocation.
Logs are under `runs/ppu-hbm*`. No test automatically retries a write.

## 4 KiB benchmarks with one or more queues

Use one PPU and one dedicated SSD per invocation. The client opens the maximum
requested number of consecutive QIDs once, then reuses the first N links for
each measurement. Each round calls the native `submit_batches` and
`finish_batches` once with N descriptors on one stream. The PPU runs one
thread block per queue. Each queue has independent SQ, CQ, staging slots,
request and result arrays. The driver and the 4 KiB I/O format are unchanged.

### Example sweep

Use **separate target loads** for the two modes. On the host, use the usual
local module setup with `queue_count=32 queue_depth=256` and the indicated
`hbm`. The multi-queue client needs read access to the module's `queue_count`
parameter. Confirm the SSD BDF, serial, device mapping and available queues
before starting. If the SSD cannot provide 32 queues, reduce both the module
count and the largest sweep value.

Run the following commands in the container. `--bench-read` checks completions
and queue counters and issues only SSD reads. Use a range with data already
written to it. The initial loopback writes only to private device memory.

```bash
# Host loaded hbm=0 queue_count=32 queue_depth=256
BENCH_QUEUES=1,2,4,8,16,32 BENCH_QDS=128 BENCH_PATTERN=both \
    bash examples/ppu-doorbell/test_hbm0.sh --bench-read 0000:08:00.0 0000:18:00.0 1 262144 65536
# For this single-SSD example only, after the DRAM client exits
./target/target_ctl stop 0

# After the host reloads with hbm=1 queue_count=32 queue_depth=256
BENCH_QUEUES=1,2,4,8,16,32 BENCH_QDS=128 BENCH_PATTERN=both \
    bash examples/ppu-doorbell/test_hbm1.sh --bench-read 0000:08:00.0 0000:18:00.0 1 262144 65536
```

**For write and read performance, replace `--bench-read` with `--bench-overwrite`
on an expendable range.** This permanently overwrites up to BLOCKS consecutive
4 KiB blocks starting at FIRST. The example covers 256 MiB starting at 1 GiB.
Each pattern, queue count and QD rewrites the used blocks with FUA, then reads them back
and checks every measured page against the generated payload. Warmup writes
also touch this range. Read-after-write results can reflect the SSD cache.

### Settings and lifecycle

- Arguments are PPU BDF, SSD BDF, starting QID, FIRST and BLOCKS in that order.
  BLOCKS is 1 to 262144. Reserve one 4 KiB application page per block on
  the PPU and the same amount on the host for write verification, plus metadata.
- `BENCH_QUEUES` defaults to `1` for the original single-queue sweep. Use
  `1,2,4,8,16,32` to vary queue count or `8` to test just eight. All QIDs
  must be fresh and fit within the target's queue count (up to 160).
  DRAM can start at any valid QID. HBM requires starting QID 1 and
  `queue_count=max(BENCH_QUEUES)` because STOP affects the whole controller.
  One HBM owner binds one DMA-BUF and IPC handle per QID. It stops the target
  after the client closes its links and before freeing the allocations.
- `BENCH_PATTERN=seq` is the default. `rand` shuffles the block order without
  replacement using seed 42. `both` runs sequential then random access.
- `BENCH_QDS=1,4,16,32,64,128,255` selects requests per queue per round.
  Hardware queue depth stays at 256. Each phase measures
  `floor(BLOCKS / (NQ * QD))` full rounds. At least one round must fit.
  All queues share one block range. Each round takes the next NQ × QD blocks
  from the sequential or shuffled order, with disjoint QD-sized slices per
  queue. The remainder is skipped. Increasing NQ never expands the range.
- `BENCH_WARMUP=16` repeats the first 16 rounds before each timed phase,
  capped at the phase length. Set to 0 to disable warmup.
- For multiple SSDs run the scripts serially with the matching BDF pairs.
  The scripts rebuild shared binaries. HBM stops only the selected target.
  For DRAM run `./target/target_ctl stop INDEX` after use for each target.
  Reload the module before reusing a retired QID or changing memory mode.

### Reading the results

`NQ` (CSV `queues`) is the active queue count. `QD` is per queue. `TotalQD`
is their product. CSV `qid` identifies the first QID and `batches` counts
timed parallel rounds. At NQ 32 and QD 128 the example has 4096 requests
per round and only 16 rounds. Increase BLOCKS or lower QD for more samples.

The terminal summary and `runs/ppu-hbm*/results.csv` report aggregate application IOPS,
MiB/s and **round** latency in microseconds. Only TotalQD 1 gives single-request latency.
Each round submits and finishes on the same stream, then waits for completion
before the next submit. Host wall time includes kernel launches, doorbells,
DMA, staging copies and stream synchronization. Setup, warmup, host transfers
of descriptors and test data, validation and teardown are outside timing.
Percentiles use nearest rank. Check the batch sample count before interpreting
tail latency. HBM adds one ordering read per active queue per read round. Its time and command
count are included in elapsed time and `nvme_cmds`, while `ios`, IOPS and
bandwidth count only application requests. Compare matching settings and
use only runs with a final PASS.
