#include "local_bench.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <memory>
#include <optional>
#include <unordered_set>
#include <random>
#include <sstream>
#include <strings.h>

namespace {
using namespace mflashkv;
namespace io = mflashkv::cuda;
using Clock = std::chrono::steady_clock;
using Page = std::array<uint8_t, kBlockBytes>;

uint32_t target_index(const char* bdf) {
    const char* path = "/sys/module/mflashkv_target/parameters/bdfs";
    std::ifstream file(path);
    std::string list;
    if (!std::getline(file, list))
        throw std::runtime_error(std::string("Cannot read ") + path + " (check target and permissions)");
    std::istringstream entries(list);
    std::string entry;
    for (uint32_t index = 0; std::getline(entries, entry, ','); ++index)
        if (!entry.empty() && !strcasecmp(entry.c_str(), bdf))
            return index;
    throw std::runtime_error("SSD BDF not in target list: " + list);
}

void runtime(cudaError_t rc, const char* call) {
    if (rc != cudaSuccess)
        throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(rc) +
                                 " (" + std::to_string(int(rc)) + ")");
}

const char* status_name(IoCode code) {
    switch (code) {
    case IoCode::Success: return "Success";
    case IoCode::Pending: return "Pending";
    case IoCode::NvmeError: return "NvmeError";
    case IoCode::TransportError: return "TransportError";
    case IoCode::NotCompleted: return "NotCompleted";
    }
    return "Unknown";
}

struct Batch {
    IoRequest requests[2];
    uint32_t count;
    IoStatus results[2];
    IoBatch batch;
};

// Private device memory only. A pre-populated CQ stands in for the SSD.
struct Loopback {
    io::DeviceLink link;
    nvme::Command sq[io::kQueueDepth];
    nvme::Completion cq[io::kQueueDepth];
    uint32_t sqdb, cqdb;
    alignas(16) uint8_t slots[3][kBlockBytes];
};

struct Test {
    std::unique_ptr<io::IoLink[]> links;
    uint32_t link_count = 0;
    cudaStream_t stream = nullptr;
    Batch* device = nullptr;
    uint8_t* pages = nullptr;
    Loopback* loop = nullptr;
    bool hbm = false;

    void init(io::LocalLinkOptions& options, const char* gpu) {
        const bool by_pci = std::strchr(gpu, ':');
        if (by_pci)
            runtime(cudaDeviceGetByPCIBusId(&options.gpu, gpu), "cudaDeviceGetByPCIBusId");
        else
            options.gpu = example::Session::number<int>(gpu);
        if (options.gpu < 0)
            throw std::runtime_error("Invalid GPU");
        char bus[32]{};
        runtime(cudaDeviceGetPCIBusId(bus, sizeof(bus), options.gpu), "cudaDeviceGetPCIBusId");
        if (by_pci && strcasecmp(bus, gpu))
            throw std::runtime_error("PPU PCI address mismatch");
        runtime(cudaSetDevice(options.gpu), "cudaSetDevice");
        std::fprintf(stderr, "[init] GPU=%d PCI=%s timeout_ns=%" PRIu64 "\n",
                     options.gpu, bus, options.timeout_ns);
        // Allocate before consuming the only fresh QID on small targets.
        runtime(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
        runtime(cudaMalloc(&device, sizeof(Batch)), "cudaMalloc(batch)");
        runtime(cudaMalloc(&pages, 2 * kBlockBytes), "cudaMalloc(pages)");
    }

    void open(io::LocalLinkOptions options, uint32_t count) {
        links = std::make_unique<io::IoLink[]>(count);
        std::unordered_set<uint64_t> slots;
        for (uint32_t i = 0; i < count; ++i, ++options.qid) {
            // Include partially opened links in cleanup if a later claim fails.
            auto& link = links[link_count++];
            open_one(options, link);
            const auto& nv = link.remote.nvme;
            const auto& first = links[0].remote.nvme;
            if (nv.qid != options.qid || nv.first_block != options.first_block ||
                nv.block_count != options.block_count || nv.nsid != first.nsid ||
                nv.lba_bytes != first.lba_bytes || nv.ns_lbas != first.ns_lbas)
                throw std::runtime_error("Unexpected QID or namespace geometry");
            const auto& m = link.remote.memory;
            for (uint32_t j = 0; j < i; ++j) {
                const auto& prev = links[j].remote.memory;
                if (prev.sq.addr == m.sq.addr || prev.cq.addr == m.cq.addr ||
                    prev.sqdb.addr == m.sqdb.addr || prev.cqdb.addr == m.cqdb.addr)
                    throw std::runtime_error("Aliased queues or doorbells");
            }
            for (uint32_t j = 0; j < nv.depth; ++j)
                if (!slots.insert(m.data_dma[j]).second)
                    throw std::runtime_error("Aliased payload DMA slots");
        }
    }

    void open_one(const io::LocalLinkOptions& options, io::IoLink& link) {
        example::check(io::open_local_link(options, &link), "open_local_link");
        const auto& nv = link.remote.nvme;
        const auto& m = link.remote.memory;
        if (m.buffer_kind != (hbm ? MFLASHKV_BUFFER_HBM : MFLASHKV_BUFFER_DRAM) ||
            nv.depth != io::kQueueDepth || nv.depth < 4 || !m.sq.addr || !m.cq.addr ||
            !m.data.addr || m.data.bytes < nv.depth * kBlockBytes || m.data_dma[0] == m.data_dma[1])
            throw std::runtime_error("unexpected queue mode, depth or DMA slots, refusing I/O");
        std::fprintf(stderr, "[ready] qid=%u nsid=%u depth=%u lba_bytes=%u slba=%" PRIu64 " staging=%s\n",
                     nv.qid, nv.nsid, nv.depth, nv.lba_bytes, nv.first_block * (kBlockBytes / nv.lba_bytes),
                     link.remote.memory.buffer_kind == MFLASHKV_BUFFER_DRAM ? "DRAM" : "HBM");
        if (hbm) {
            if (m.cq.addr != m.sq.addr + MFLASHKV_SQ_BYTES ||
                m.data.addr != m.sq.addr + MFLASHKV_QUEUE_BYTES ||
                m.data_dma[nv.depth - 1] == m.data_dma[0] ||
                m.data_dma[nv.depth - 1] == m.data_dma[1])
                throw std::runtime_error("expected distinct SSD DMA slots in the imported HBM allocation");
            std::fprintf(stderr, "[hbm] imported SQ, CQ and payload pool, no DRAM staging\n");
        }
    }

    void issue(io::DeviceLink* queue, Operation op, bool empty = false) {
        const bool write = op == Operation::Write;
        const char* label = empty ? "empty" : (write ? "write" : "read");
        Batch host{};
        host.count = empty ? 0 : (write ? 1 : 2);
        // Both reads address the same block. Slot 1 has never held the write source.
        for (uint32_t i = 0; i < host.count; ++i)
            host.requests[i] = {0, pages + i * kBlockBytes, 0};
        host.batch = {queue, {device->requests, &device->count, 2}, device->results};
        runtime(cudaMemcpyAsync(device, &host, sizeof(host), cudaMemcpyHostToDevice, stream), "upload batch");
        runtime(cudaStreamSynchronize(stream), "input sync");
        const auto start = Clock::now();
        std::fprintf(stderr, "[%s] submit requests=%u\n", label, host.count);
        runtime(cudaGetLastError(), "prior CUDA error before submit launch");
        example::check(io::submit_batches(&device->batch, 1, stream, op), "submit_batches");
        runtime(cudaStreamSynchronize(stream), "submit sync");
        std::fprintf(stderr, "[%s] submit synchronized, waiting for completions\n", label);
        runtime(cudaGetLastError(), "prior CUDA error before finish launch");
        example::check(io::finish_batches(&device->batch, 1, stream, io::ReadPolicy::Pipelined),
                       "finish_batches");
        runtime(cudaStreamSynchronize(stream), "finish sync");
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        io::DeviceLink snapshot{};
        runtime(cudaMemcpy(&snapshot, queue, sizeof(snapshot), cudaMemcpyDeviceToHost), "link snapshot");
        runtime(cudaMemcpy(host.results, device->results, sizeof(host.results), cudaMemcpyDeviceToHost),
                "download status");
        const auto& q = snapshot.state.nvme;
        const auto& s = snapshot.statistics;
        std::fprintf(stderr, "[%s] %.3f ms sq_tail=%u cq_head=%u phase=%u fault=%u submitted=%" PRIu64
                     " sq_db=%" PRIu64 " cq_db=%" PRIu64 " cq_polls=%" PRIu64 " data_reads=%" PRIu64
                     " failures=%" PRIu64 "\n", label, ms, q.sq_tail, q.cq_head, q.cq_phase,
                     snapshot.state.fault, s.nvme_submitted, s.sq_doorbells, s.cq_doorbells,
                     s.cq_reads, s.data_reads, s.failures);
        bool ok = !snapshot.state.fault;
        for (uint32_t i = 0; i < host.count; ++i) {
            const auto& r = host.results[i];
            std::fprintf(stderr, "[%s] slot=%u IoCode=%s SCT=0x%02x SC=0x%02x\n",
                         label, i, status_name(r.code), unsigned(r.nvme_sct), unsigned(r.nvme_sc));
            ok &= r.code == IoCode::Success;
        }
        if (!ok)
            throw std::runtime_error(std::string(label) + " failed, no further submissions");
        // Fresh QID, one write, two reads and (HBM only) one ordering read.
        const unsigned expected = empty ? 0 : (write ? 1 : (hbm ? 4 : 3));
        if (q.sq_tail != expected || q.cq_head != expected || s.nvme_submitted != expected ||
            s.data_reads != (write ? 0u : 2u) || s.failures)
            throw std::runtime_error(std::string(label) + " unexpected queue counters");
    }

    void check_kernels(const io::LocalLinkOptions& options) {
        std::fprintf(stderr, "[check] PPU memory only, no target or QID\n");
        runtime(cudaMalloc(&loop, sizeof(Loopback)), "cudaMalloc(loopback)");
        Loopback host{};
        host.link.transport = io::LinkTransport::Local;
        host.link.timeout_ns = options.timeout_ns;
        host.link.remote.nvme = {0, 1, 1, 512, 8, io::kQueueDepth, io::kQueueDepth, 0, 1};
        auto& m = host.link.remote.memory;
        m.sq.addr = uintptr_t(loop->sq);
        m.cq.addr = uintptr_t(loop->cq);
        m.sqdb.addr = uintptr_t(&loop->sqdb);
        m.cqdb.addr = uintptr_t(&loop->cqdb);
        m.data.addr = uintptr_t(loop->slots);
        for (unsigned i = 0; i < 2; ++i)
            m.data_dma[i] = uintptr_t(loop->slots[i]);
        // One write, then two reads in reverse completion order.
        host.cq[0] = {0, 0, 1, 1, 0, 1};
        host.cq[1] = {0, 0, 3, 1, 2, 1};
        host.cq[2] = {0, 0, 3, 1, 1, 1};
        if (hbm) {
            // No DMA in loopback. Simulate the extra ordering read into the spare slot.
            m.buffer_kind = MFLASHKV_BUFFER_HBM;
            m.data_dma[io::kQueueDepth - 1] = uintptr_t(loop->slots[2]);
            host.cq[3] = {0, 0, 4, 1, 3, 1};
        }
        runtime(cudaMemcpyAsync(loop, &host, sizeof(host), cudaMemcpyHostToDevice, stream), "upload loopback");
        runtime(cudaStreamSynchronize(stream), "loopback sync");
        issue(&loop->link, Operation::Write, true);
        run(&loop->link);
        runtime(cudaMemcpy(&host, loop, sizeof(host), cudaMemcpyDeviceToHost), "download loopback");
        const unsigned tail = hbm ? 4 : 3;
        std::fprintf(stderr, "[check] memory doorbells sq=%u cq=%u expected=%u\n", host.sqdb, host.cqdb, tail);
        if (host.sqdb != tail || host.cqdb != tail || host.sq[0].opcode != nvme::kWrite ||
            (hbm && host.sq[3].opcode != nvme::kRead) ||
            host.sq[1].opcode != nvme::kRead || host.sq[2].opcode != nvme::kRead)
            throw std::runtime_error("loopback queue or doorbell mismatch");
        runtime(cudaFree(loop), "cudaFree(loopback)");
        loop = nullptr;
        std::fprintf(stderr, "[check] kernel loopback passed\n");
    }

    void verify_hbm(const Page& expected) {
        const auto& m = links[0].remote.memory;
        const auto& nv = links[0].remote.nvme;
        // A fresh QID has exactly one write, two reads and one ordering read.
        nvme::Command sq[4]{};
        runtime(cudaMemcpy(sq, reinterpret_cast<void*>(m.sq.addr), sizeof(sq), cudaMemcpyDeviceToHost),
                "inspect HBM SQ");
        const uint32_t slots[] = {0, 0, 1, nv.depth - 1};
        for (unsigned i = 0; i < 4; ++i) {
            const auto& cmd = sq[i];
            const auto lbas = kBlockBytes / nv.lba_bytes;
            if (cmd.opcode != (i ? nvme::kRead : nvme::kWrite) || cmd.cid != i ||
                cmd.nsid != nv.nsid || cmd.slba != nv.first_block * lbas ||
                unsigned(cmd.nlb) + 1 != (i == 3 ? 1 : lbas) || cmd.prp1 != m.data_dma[slots[i]] ||
                !cmd.prp1 || cmd.prp2 || (!i && !(cmd.control & nvme::kForceUnitAccess)))
                throw std::runtime_error("HBM SQE geometry or DMA address mismatch at CID " + std::to_string(i));
            std::fprintf(stderr, "[hbm] CID=%u PRP1 matches SSD DMA slot=%u\n", i, slots[i]);
        }
        for (unsigned slot : {0u, 1u, nv.depth - 1}) {
            Page actual;
            const auto bytes = slot == nv.depth - 1 ? nv.lba_bytes : kBlockBytes;
            runtime(cudaMemcpy(actual.data(), reinterpret_cast<void*>(m.data.addr + slot * kBlockBytes),
                               bytes, cudaMemcpyDeviceToHost), "inspect HBM DMA destination");
            if (std::memcmp(actual.data(), expected.data(), bytes))
                throw std::runtime_error("raw HBM DMA payload mismatch at slot " + std::to_string(slot));
            std::fprintf(stderr, "[hbm] DMA slot=%u bytes=%u verified\n", slot, bytes);
        }
    }

    void run(io::DeviceLink* queue) {
        const auto seed = uint32_t(Clock::now().time_since_epoch().count());
        std::mt19937 random(seed);
        Page expected;
        for (auto& byte : expected)
            byte = uint8_t(random());
        std::fprintf(stderr, "[write] pattern seed=%u bytes=%u FUA=1\n", seed, kBlockBytes);
        runtime(cudaMemcpyAsync(pages, expected.data(), kBlockBytes, cudaMemcpyHostToDevice, stream),
                "upload pattern");
        runtime(cudaStreamSynchronize(stream), "pattern sync");
        issue(queue, Operation::Write);
        if (loop) {
            // Mirror the submitted payload into the second read slot, without host data injection.
            runtime(cudaMemcpyAsync(loop->slots[1], loop->slots[0], kBlockBytes, cudaMemcpyDeviceToDevice,
                                    stream), "mirror loopback slot");
        } else if (hbm) {
            // The write has completed. Eliminate stale data in both DMA destinations
            // and the extra ordering slot before allowing the SSD to fill them.
            const auto& m = links[0].remote.memory;
            auto* pool = reinterpret_cast<uint8_t*>(m.data.addr);
            for (unsigned slot : {0u, 1u, links[0].remote.nvme.depth - 1}) {
                auto* dst = pool + slot * kBlockBytes;
                Page before;
                runtime(cudaMemsetAsync(dst, 0x5a, kBlockBytes, stream), "poison HBM slot");
                runtime(cudaMemcpyAsync(before.data(), dst, kBlockBytes, cudaMemcpyDeviceToHost, stream),
                        "check HBM poison");
                runtime(cudaStreamSynchronize(stream), "sync HBM poison");
                if (!std::all_of(before.begin(), before.end(), [](uint8_t x) { return x == 0x5a; }))
                    throw std::runtime_error("HBM slot prefill failed");
            }
            std::fprintf(stderr, "[hbm] verified prefill of both read slots and ordering slot\n");
        }

        std::fprintf(stderr, "[read] poisoning both destination pages\n");
        runtime(cudaMemsetAsync(pages, 0xa5, 2 * kBlockBytes, stream), "poison pages");
        issue(queue, Operation::Read);
        if (hbm && !loop)
            verify_hbm(expected);
        unsigned errors = 0;
        for (unsigned slot = 0; slot < 2; ++slot) {
            Page actual;
            runtime(cudaMemcpy(actual.data(), pages + slot * kBlockBytes, kBlockBytes, cudaMemcpyDeviceToHost),
                    "download page");
            unsigned mismatches = 0;
            for (unsigned i = 0; i < kBlockBytes; ++i) {
                if (actual[i] == expected[i])
                    continue;
                if (mismatches++ < 4)
                    std::fprintf(stderr, "[verify] slot=%u offset=%u expected=%02x actual=%02x\n",
                                 slot, i, unsigned(expected[i]), unsigned(actual[i]));
            }
            std::fprintf(stderr, "[verify] slot=%u bytes=%u mismatches=%u\n", slot, kBlockBytes, mismatches);
            errors += mismatches;
        }
        if (errors)
            throw std::runtime_error("readback mismatch");
    }

    void close() {
        std::fprintf(stderr, "[close] releasing %u local links and buffers\n", link_count);
        int error = 0;
        while (link_count) {
            const int rc = io::close_link(&links[--link_count]);
            if (rc && !error)
                error = rc;
        }
        example::check(error, "close_link");
        if (loop)
            runtime(cudaFree(loop), "cudaFree(loopback)");
        if (stream)
            runtime(cudaStreamDestroy(stream), "cudaStreamDestroy");
        if (device)
            runtime(cudaFree(device), "cudaFree(batch)");
        if (pages)
            runtime(cudaFree(pages), "cudaFree(pages)");
    }
};
} // namespace

int main(int argc, char** argv) {
    const bool hbm_probe = argc == 3 && std::strcmp(argv[1], "--hbm-probe") == 0;
    const bool hbm_write = argc == 6 && std::strcmp(argv[1], "--hbm-overwrite") == 0;
    const bool check_only = hbm_probe || (argc == 3 && std::strcmp(argv[1], "--check") == 0);
    const bool bench = argc == 8 && (!std::strcmp(argv[1], "--bench-read") ||
                                     !std::strcmp(argv[1], "--bench-overwrite")) &&
                       (!std::strcmp(argv[7], "0") || !std::strcmp(argv[7], "1"));
    const bool plan = argc == 7 && !std::strcmp(argv[1], "--bench-plan");
    const bool dram_write = argc == 6 && !std::strcmp(argv[1], "--overwrite");
    if (!plan && !bench && !check_only && !hbm_write && !dram_write) {
        std::fprintf(stderr, "Usage: local_rw --check|--hbm-probe GPU (PPU memory only)\n");
        std::fprintf(stderr, "Usage: local_rw --overwrite|--hbm-overwrite GPU SSD_BDF QID BLOCK_ID\n"
                             "Permanently overwrites one 4096-byte block and consumes one fresh QID.\n");
        std::fprintf(stderr, "Usage: local_rw --bench-read|--bench-overwrite GPU SSD_BDF QID FIRST BLOCKS HBM\n");
        return 2;
    }
    Test test;
    test.hbm = hbm_probe || hbm_write || (bench && argv[7][0] == '1');
    bool passed = false;
    try {
        io::LocalLinkOptions options;
        std::optional<example::LocalBench> perf;
        if (plan || bench)
            perf.emplace(argv[6], !std::strcmp(argv[1], "--bench-overwrite"));
        if (!check_only) {
            options.qid = example::Session::number<uint32_t>(argv[4]);
            options.first_block = example::Session::number<uint64_t>(argv[5]);
            options.block_count = perf ? perf->blocks : 1;
            if (options.first_block > UINT64_MAX - options.block_count)
                throw std::runtime_error("Overflowing block range");
            const auto queues = perf ? perf->max_queues() : 1u;
            if (!options.qid || options.qid > MFLASHKV_QPS - queues + 1)
                throw std::runtime_error("Invalid QID range");
            if (plan) {
                std::printf("%u\n", queues);
                return 0;
            }
            if (queues > 1) {
                std::ifstream file("/sys/module/mflashkv_target/parameters/queue_count");
                uint32_t available;
                if (!(file >> available) || options.qid + queues - 1 > available)
                    throw std::runtime_error("Check target queue_count before claiming the requested QIDs");
            }
            options.index = target_index(argv[3]);
            std::ifstream mode("/sys/module/mflashkv_target/parameters/hbm");
            std::string enabled;
            if (!(mode >> enabled) || (enabled != (test.hbm ? "Y" : "N") &&
                                       enabled != (test.hbm ? "1" : "0")))
                throw std::runtime_error(test.hbm ? "HBM test requires hbm=1" : "DRAM test requires hbm=0");
        }
        test.init(options, argv[2]);
        // The HBM runner already launched the loopback before binding the owner.
        if (!test.hbm || hbm_probe)
            test.check_kernels(options);
        if (!check_only) {
            if (perf)
                std::fprintf(stderr, "[bench] hbm=%d SSD=%s index=%u qid=%u %s first=%" PRIu64
                             " blocks=%u pattern=%s\n", int(test.hbm), argv[3], options.index, options.qid,
                             perf->overwrite ? "OVERWRITE" : "read-only", options.first_block,
                             perf->blocks, perf->pattern.c_str());
            else
                std::fprintf(stderr, "[start] C doorbell SSD=%s index=%u qid=%u overwrite block=%" PRIu64 "\n",
                             argv[3], options.index, options.qid, options.first_block);
            test.open(options, perf ? perf->max_queues() : 1u);
            if (perf)
                perf->run(test.links.get(), test.stream, test.hbm, argv[2], argv[3]);
            else
                test.run(test.links[0].device);
        }
        passed = true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[FAIL] %s\n", e.what());
    }
    try {
        test.close();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[FAIL] cleanup: %s\n", e.what());
        return 1;
    }
    if (passed && bench)
        std::fprintf(stderr, "[bench] sweep complete, links closed\n");
    else if (passed && hbm_probe)
        std::fprintf(stderr, "[check] HBM loopback complete, DMA-BUF and IPC checks pending\n");
    else if (passed && hbm_write)
        std::fprintf(stderr, "[hbm] SQEs, raw slots and both application pages verified\n");
    else if (passed)
        std::fprintf(stderr, "[PASS] %s\n", check_only ? "PPU memory only, no SSD access" :
                                 "local write + two verified reads on one QID");
    return passed ? 0 : 1;
}
