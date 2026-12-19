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
