#!/usr/bin/env bash
# Standalone Linux userspace export check. No target, peer mapping or NVMe I/O.
set -euo pipefail
if [[ $# != 1 || ! $1 =~ ^[[:xdigit:]]{4}:[[:xdigit:]]{2}:[01][[:xdigit:]]\.[0-7]$ ]]; then
    echo "Usage: bash $0 PCI_BDF   # e.g. 0000:08:00.0" >&2
    exit 2
fi
case ${API:-both} in
    both) apis=(cuda hggc) ;;
    cuda|hggc) apis=("$API") ;;
    *) echo 'Use API=cuda, hggc or both' >&2; exit 2 ;;
esac
sdk=${PPU_SDK:-${PPU_HOME:-}}
if [[ -z $sdk ]]; then
    for root in "${CUDA_HOME:-/nonexistent}/.." /usr/local/PPU_SDK /workspace/mflashkv/PPU_SDK; do
        if [[ -f $root/include/hggc.h ]]; then sdk=$root; break; fi
    done
fi
sdk=${sdk:-/usr/local/PPU_SDK}
cuda=${CUDA_HOME:-$sdk/CUDA_SDK}
base=$HOME/.codex/debug-binaries
mkdir -p "$base"
out=$(mktemp -d "$base/mflashkv-dmabuf.XXXXXXXX")
echo "Logs and binaries: $out"
{
    echo "[env] BDF=$1 PPU_SDK=$sdk CUDA_HOME=$cuda kernel=$(uname -r)"
    for file in /sys/module/alixpu/version /sys/module/alixpu/srcversion "$sdk/VERSION.txt"; do
        if [[ -r $file ]]; then echo "[env] $file $(head -n 1 "$file")"; fi
    done
    if [[ -x $sdk/bin/hgcc ]]; then "$sdk/bin/hgcc" --version || true; fi
} | tee "$out/env.log"

cat > "$out/check.cc" <<'CPP'
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <strings.h>
#include <dlfcn.h>
#include <unistd.h>
#ifdef NATIVE
#include <hggc.h>
#include <hggc_runtime.h>
#define DRIVER(name) hg##name
#define ATTR(name) HG_##name
#else
#include <cuda.h>
#define DRIVER(name) cu##name
#define ATTR(name) CU_##name
#endif

// Linux identifies DMA-BUFs in fdinfo or the descriptor symlink. A successful
// return code or a regular file of the requested size alone is insufficient.
static bool verify(int fd, size_t bytes) {
    char path[64], line[512], target[256] = {};
    snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
    if (readlink(path, target, sizeof(target)-1) < 0) target[0] = 0;
    bool known = !strncmp(target, "/dmabuf:", 8) || !strcmp(target, "anon_inode:dmabuf");
    snprintf(path, sizeof(path), "/proc/self/fdinfo/%d", fd);
    if (FILE *f = fopen(path, "r")) {
        while (fgets(line, sizeof(line), f)) {
            if (!strncmp(line, "exp_name:", 9)) {
                printf("[fd] %s", line);
                known = true;
            }
        }
        fclose(f);
    }
    off_t actual = lseek(fd, 0, SEEK_END);
    if (actual < 0) perror("DMA-BUF size");
    printf("[fd] fd=%d dmabuf=%s size=%lld expected=%zu\n", fd,
           known ? "yes" : "unverified", (long long)actual, bytes);
    return known && actual == (off_t)bytes;
}

#define REQUIRE(call) do { int rc_ = int(call); if (rc_) { \
    printf("[FAIL] %s rc=%d\n", #call, rc_); return 1; } } while (0)

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc != 2) return 2;
    char pci[64] = {};
#ifdef NATIVE
    puts("[api] hggcMalloc + hgMemGetHandleForAddressRange");
    int ordinal;
    REQUIRE(hggcDeviceGetByPCIBusId(&ordinal, argv[1]));
    REQUIRE(hggcDeviceGetPCIBusId(pci, sizeof(pci), ordinal));
#else
    puts("[api] cuMemAlloc + cuMemGetHandleForAddressRange");
    CUdevice dev;
    REQUIRE(cuInit(0));
    REQUIRE(cuDeviceGetByPCIBusId(&dev, argv[1]));
    REQUIRE(cuDeviceGetPCIBusId(pci, sizeof(pci), dev));
#endif
    printf("[device] PCI=%s requested=%s\n", pci, argv[1]);
    if (strcasecmp(pci, argv[1])) {
        puts("[FAIL] PCI address mismatch, no allocation");
        return 1;
    }
#ifdef NATIVE
    REQUIRE(hggcSetDevice(ordinal));
    HGdevice dev;
    REQUIRE(hgDeviceGet(&dev, ordinal));
#else
    CUcontext context;
    REQUIRE(cuDevicePrimaryCtxRetain(&context, dev));
    if (auto rc = cuCtxSetCurrent(context)) {
        printf("[FAIL] cuCtxSetCurrent rc=%d\n", int(rc));
        cuDevicePrimaryCtxRelease(dev);
        return 1;
    }
#endif
    Dl_info info{};
    if (dladdr(reinterpret_cast<void *>(&DRIVER(MemGetHandleForAddressRange)), &info))
        printf("[exporter] %s\n", info.dli_fname);
    int attr = -1;
    int query = DRIVER(DeviceGetAttribute)(&attr, ATTR(DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED), dev);
    printf("[attr] DMA_BUF_SUPPORTED=%d query_rc=%d (diagnostic only)\n", attr, query);

    bool ok = true;
    const long page = sysconf(_SC_PAGESIZE);
    // Original target_uapi.h queue + payload allocation, then 256 data slots only.
    const size_t sizes[] = {2048u * (64 + 16 + 4096), 256u * 4096};
    for (size_t n : sizes) {
        printf("[alloc] bytes=%zu\n", n);
#ifdef NATIVE
        void *allocation = nullptr;
        int alloc_rc = hggcMalloc(&allocation, n);
        auto ptr = reinterpret_cast<HGdeviceptr>(allocation);
#else
        CUdeviceptr ptr = 0;
        int alloc_rc = cuMemAlloc(&ptr, n);
#endif
        if (alloc_rc) {
            printf("[FAIL] allocation rc=%d\n", alloc_rc);
            ok = false;
            continue;
        }
        unsigned one = 1;
        int sync = DRIVER(PointerSetAttribute)(&one, ATTR(POINTER_ATTRIBUTE_SYNC_MEMOPS), ptr);
        printf("[sync] SYNC_MEMOPS rc=%d\n", sync);
        bool verified = false, clean = true;
        if (page <= 0 || ptr % page || n % page) {
            printf("[SKIP] range not aligned to host page size %ld\n", page);
        } else {
            auto attempt = [&](const char *mode, unsigned long long flags) {
                int fd = -1;
                printf("[export] mode=%s flags=%#llx bytes=%zu\n", mode, flags, n);
                auto rc = DRIVER(MemGetHandleForAddressRange)(
                    &fd, ptr, n, ATTR(MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD), flags);
                const char *why = nullptr;
                if (rc) DRIVER(GetErrorString)(rc, &why);
                printf("[result] mode=%s rc=%d %s\n", mode, int(rc), why ? why : "");
                if (rc) return;
                if (fd < 0) {
                    puts("[FAIL] success without descriptor");
                    return;
                }
                bool valid = verify(fd, n);
                if (close(fd)) { perror("close"); clean = false; }
                printf("[%s] mode=%s bytes=%zu\n", valid ? "VERIFIED" : "UNVERIFIED", mode, n);
                verified |= valid;
            };
            attempt("default", 0);
#ifdef HAVE_PCIE
            if (clean) attempt("pcie", ATTR(MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE));
#else
            puts("[SKIP] PCIe flag not declared by this SDK");
#endif
        }
#ifndef NATIVE
        if (clean) {
            CUipcMemHandle ipc;
            printf("[control] cuIpcGetMemHandle rc=%d (independent of DMA-BUF)\n",
                   int(cuIpcGetMemHandle(&ipc, ptr)));
        }
        int released = cuMemFree(ptr);
#else
        int released = hggcFree(allocation);
#endif
        printf("[summary] bytes=%zu export_verified=%d sync_rc=%d free_rc=%d close_ok=%d\n",
               n, verified, sync, released, clean);
        ok &= verified && !sync && clean && !released;
        if (released || !clean) break;
    }
#ifndef NATIVE
    REQUIRE(cuDevicePrimaryCtxRelease(dev));
#endif
    return ok ? 0 : 1;
}
CPP

run_api() {
    local api=$1 bdf=$2 inc lib header prefix
    local -a flags=(-std=c++17 -Wall -Wextra -fPIC) libs
    if [[ $api == cuda ]]; then
        inc=$cuda/include lib=$cuda/lib64 header=cuda.h prefix=CU
        libs=(-L"$lib" -L"$cuda/lib" -L"$lib/stubs" -lcuda)
        export LD_LIBRARY_PATH="$lib:$cuda/lib:$sdk/lib:$sdk/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    else
        inc=$sdk/include lib=$sdk/lib header=hggc.h prefix=HG
        flags+=(-DNATIVE)
        libs=(-L"$lib" -L"$sdk/lib64" -lhggc_wrapper -lhg_wrapper)
        export LD_LIBRARY_PATH="$lib:$sdk/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
    echo "[build] api=$api include=$inc"
    if [[ ! -r $inc/$header ]]; then echo "[FAIL] missing $inc/$header"; return 1; fi
    flags+=(-isystem "$inc")
    if printf '#include <%s>\nauto f = %s_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE;\n' "$header" "$prefix" |
        "${CXX:-g++}" "${flags[@]}" -x c++ -fsyntax-only - 2>"$out/$api-flag.log"; then
        flags+=(-DHAVE_PCIE)
    fi
    "${CXX:-g++}" "${flags[@]}" "$out/check.cc" "${libs[@]}" -ldl -pthread -o "$out/$api" || return 1
    "$out/$api" "$bdf"
}

status=0
for api in "${apis[@]}"; do
    if (run_api "$api" "$1") 2>&1 | tee "$out/$api.log"; then
        echo "[PASS] $api both sizes verified with SYNC_MEMOPS, no SSD test"
    else
        rc=$?
        echo "[FAIL] $api rc=$rc, see $out/$api.log"
        status=1
        if ((rc >= 128)); then break; fi
    fi
done
exit "$status"
