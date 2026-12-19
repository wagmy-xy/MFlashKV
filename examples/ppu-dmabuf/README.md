# PPU DMA-BUF export diagnostic

Run inside the Linux PPU SDK container with a C++17 compiler.

```bash
bash examples/ppu-dmabuf/compare.sh 0000:08:00.0
```

The default compares CUDA and native HGGC. Set `API=cuda` or `API=hggc`
to check just one. Each API must enable SYNC_MEMOPS and verify a DMA-BUF
of the expected size for both the full target allocation and a 1 MiB buffer.
The script tries default flags and the PCIe flag when available. It records
the CUDA IPC result separately. Logs and binaries go into a fresh directory
under `$HOME/.codex/debug-binaries/`.

This diagnostic has no SSD access. Use the [local PPU tests](../ppu-doorbell/README.md)
to exercise the queues, IPC import and NVMe readback.
