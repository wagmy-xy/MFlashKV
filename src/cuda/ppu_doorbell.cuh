#pragma once
#include <hggc_runtime.h>
#include <stdint.h>

namespace mflashkv::cuda::detail {
// Experimental. The PPU emits a native store here, but its PCIe MMIO
// transaction semantics still need validation on each platform.
__device__ __forceinline__ void ppu_doorbell(uint64_t addr, uint32_t value) {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    __ppu_global_store_volatile_b32(reinterpret_cast<volatile void*>(addr), value);
}
} // namespace mflashkv::cuda::detail
