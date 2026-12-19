#pragma once
#include "common.hpp"
#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdlib>
#include <numeric>
#include <random>
#include <sstream>
#include <vector>

namespace example {
// A round submits one single-wave batch per active link. Reuse the first N
// links across configurations so a retired QID never needs to be reclaimed.
struct LocalBench {
    static const char* setting(const char* name, const char* fallback) {
        const char* value = std::getenv(name);
        return value ? value : fallback;
    }

    uint32_t blocks, warmup;
    std::string pattern;
    std::vector<uint32_t> widths, depths;
    bool overwrite;
    using Clock = std::chrono::steady_clock;

    static std::vector<uint32_t> sizes(const char* name, const char* fallback, uint32_t limit) {
        std::string list = setting(name, fallback);
        if (list.empty() || list.back() == ',')
            throw std::runtime_error(std::string("Expected comma-separated ") + name);
        std::vector<uint32_t> values;
        std::istringstream input(list);
        for (std::string value; std::getline(input, value, ',');) {
            auto n = Session::number<uint32_t>(value.c_str());
            if (!n || n > limit)
                throw std::runtime_error(std::string(name) + " must be in 1.." + std::to_string(limit));
            values.push_back(n);
        }
        return values;
    }

    uint32_t max_queues() const { return *std::max_element(widths.begin(), widths.end()); }

    LocalBench(const char* count, bool write)
        : blocks(Session::number<uint32_t>(count)),
          warmup(Session::number<uint32_t>(setting("BENCH_WARMUP", "16"))),
          pattern(setting("BENCH_PATTERN", "seq")), overwrite(write) {
        // One application page per block allows full readback outside the timed region.
        if (!blocks || blocks > 262144)
            throw std::runtime_error("BLOCKS must be 1..262144 (up to 1 GiB)");
        if (pattern != "seq" && pattern != "rand" && pattern != "both")
            throw std::runtime_error("BENCH_PATTERN must be seq, rand or both");
        widths = sizes("BENCH_QUEUES", "1", MFLASHKV_QPS);
        depths = sizes("BENCH_QDS", "1,4,16,32,64,128,255", io::kMaxWaveRequests);
        if (max_queues() * *std::max_element(depths.begin(), depths.end()) > blocks)
            throw std::runtime_error("BLOCKS must fit at least one round of queues * QD requests");
    }

    template <class T> struct DeviceArray {
        T* ptr = nullptr;
        explicit DeviceArray(size_t n) { check(cudaMalloc(&ptr, n * sizeof(T))); }
        DeviceArray(const DeviceArray&) = delete;
        DeviceArray& operator=(const DeviceArray&) = delete;
        ~DeviceArray() { cudaFree(ptr); }
        void upload(const T* src, size_t n) {
            check(cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice));
        }
    };

    struct Samples {
        std::vector<double> us;
        uint64_t commands = 0;
        double elapsed_us = 0;
        void report(const std::string& context, const char* op, const char* pattern,
                    uint32_t queues, uint32_t qd, uint32_t warm) {
            const auto ios = uint64_t(queues) * qd * us.size();
            if (elapsed_us <= 0)
                throw std::runtime_error("No measurable elapsed time");
            const double iops = ios * 1e6 / elapsed_us;
            std::sort(us.begin(), us.end());
            auto pct = [&](unsigned p) { return us[(us.size() * p - 1) / 100]; };
            const double mean = std::accumulate(us.begin(), us.end(), 0.0) / us.size();
            std::printf("[csv] %s,%s,%s,%u,%u,%u,%u,%zu,%" PRIu64 ",%" PRIu64
                        ",%.6f,%.2f,%.2f,%.3f,%.3f,%.3f,%.3f\n",
                        context.c_str(), op, pattern, queues, qd, queues * qd, warm, us.size(), ios, commands,
                        elapsed_us / 1000, iops, iops * kBlockBytes / 1048576, mean, pct(50), pct(95), pct(99));
            std::fflush(stdout);
        }
    };

    // Upload descriptors before starting. Each request has its own status, so
    // a failed completion cannot be hidden by a subsequent successful batch.
    static Samples measure(const io::IoLink* links, cudaStream_t stream, IoBatch* batches,
                           IoStatus* results, uint32_t n, uint32_t queues, uint32_t qd,
                           Operation op, bool hbm) {
        Samples samples;
        samples.us.reserve(n);
        std::vector<io::LinkStatistics> before(queues);
        for (uint32_t q = 0; q < queues; ++q)
            check(cudaMemcpy(&before[q], &links[q].device->statistics, sizeof(before[q]), cudaMemcpyDeviceToHost));
        const auto begin = Clock::now();
        for (uint32_t i = 0; i < n; ++i) {
            const auto start = Clock::now();
            auto* round = batches + i * queues;
            check(io::submit_batches(round, queues, stream, op), "bench submit");
            check(io::finish_batches(round, queues, stream, io::ReadPolicy::Pipelined), "bench finish");
            check(cudaStreamSynchronize(stream));
            samples.us.push_back(std::chrono::duration<double, std::micro>(Clock::now() - start).count());
        }
        samples.elapsed_us = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();

        std::vector<IoStatus> status(n * queues * qd);
        check(cudaMemcpy(status.data(), results, status.size() * sizeof(IoStatus), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < status.size(); ++i) {
            const auto& r = status[i];
            if (r.code != IoCode::Success) {
                std::fprintf(stderr, "[bench] round=%zu qid=%u slot=%zu code=%u SCT=%u SC=%u\n",
                             i / (queues * qd), links[i / qd % queues].remote.nvme.qid, i % qd,
                             unsigned(r.code), unsigned(r.nvme_sct), unsigned(r.nvme_sc));
                throw std::runtime_error("Failed benchmark I/O");
            }
        }
        const bool read = op == Operation::Read;
        for (uint32_t q = 0; q < queues; ++q) {
            io::DeviceLink after{};
            check(cudaMemcpy(&after, links[q].device, sizeof(after), cudaMemcpyDeviceToHost));
            const auto& a = before[q];
            const auto& b = after.statistics;
            const auto commands = b.nvme_submitted - a.nvme_submitted;
            if (after.state.fault || b.failures || after.state.submit.count || b.batches - a.batches != n ||
                commands != n * (qd + unsigned(read && hbm)) ||
                b.data_reads - a.data_reads != (read ? n * qd : 0u) ||
                after.state.nvme.sq_tail != after.state.nvme.cq_head)
                throw std::runtime_error("Unexpected benchmark counters or fault on QID " +
                                         std::to_string(links[q].remote.nvme.qid));
            samples.commands += commands;
        }
        return samples;
    }

    void run(const io::IoLink* links, cudaStream_t stream, bool hbm, const char* ppu, const char* ssd) const {
        const auto& nv = links[0].remote.nvme;
        std::ostringstream context;
        context << hbm << ',' << ppu << ',' << ssd << ',' << nv.qid << ',' << nv.first_block << ','
                << blocks << ',' << overwrite;
        std::printf("[csv] hbm,ppu,ssd,qid,first,blocks,overwrite,op,pattern,queues,qd,total_qd,warmup,batches,ios,"
                    "nvme_cmds,ms,iops,MiB_s,batch_avg_us,batch_p50_us,batch_p95_us,batch_p99_us\n");
        if (pattern != "rand")
            sweep(links, stream, hbm, context.str(), false);
        if (pattern != "seq")
            sweep(links, stream, hbm, context.str(), true);
    }

    void sweep(const io::IoLink* links, cudaStream_t stream, bool hbm, const std::string& context,
               bool random) const {
        const char* access = random ? "rand" : "seq";
        std::vector<uint32_t> order(blocks);
        std::iota(order.begin(), order.end(), 0u);
        if (random) {
            std::mt19937 rng(42);
            std::shuffle(order.begin(), order.end(), rng);
        }
        const size_t bytes = size_t(blocks) * kBlockBytes;
        DeviceArray<uint8_t> pages(bytes);
        DeviceArray<IoRequest> requests(blocks);
        DeviceArray<IoStatus> results(blocks);
        DeviceArray<IoBatch> batches(blocks / *std::min_element(depths.begin(), depths.end()));
        DeviceArray<uint32_t> count(max_queues());
        std::vector<IoRequest> items(blocks);
        for (unsigned i = 0; i < blocks; ++i)
            items[i] = {order[i], pages.ptr + size_t(i) * kBlockBytes, 0};
        requests.upload(items.data(), blocks);

        for (auto queues : widths) {
            for (auto qd : depths) {
                // Round-major layout. Each descriptor owns a disjoint slice of
                // the same block permutation, application pages and statuses.
                const auto n = blocks / (queues * qd);
                const auto used = n * queues * qd;
                const auto warm = std::min(warmup, n);
                std::vector<IoBatch> descriptors(n * queues);
                std::vector<uint32_t> counts(queues, qd);
                for (unsigned i = 0; i < descriptors.size(); ++i) {
                    const auto q = i % queues;
                    descriptors[i] = {links[q].device, {requests.ptr + i * qd, count.ptr + q, qd},
                                      results.ptr + i * qd};
                }
                count.upload(counts.data(), queues);
                batches.upload(descriptors.data(), descriptors.size());
                auto phase = [&](Operation op) {
                    std::fprintf(stderr, "[bench] %s %s queues=%u qd=%u warmup=%u rounds=%u ios=%u\n",
                                 access, op == Operation::Write ? "write FUA=1" : "read", queues, qd, warm, n, used);
                    // Wait for the default-stream uploads before using a nonblocking stream.
                    check(cudaStreamSynchronize(nullptr));
                    if (warm)
                        measure(links, stream, batches.ptr, results.ptr, warm, queues, qd, op, hbm);
                    // Clear warmup output too. Every measured read must refill its page.
                    if (op == Operation::Read)
                        check(cudaMemsetAsync(pages.ptr, 0xa5, size_t(used) * kBlockBytes, stream));
                    check(cudaMemsetAsync(results.ptr, 0, used * sizeof(IoStatus), stream));
                    check(cudaStreamSynchronize(stream));
                    return measure(links, stream, batches.ptr, results.ptr, n, queues, qd, op, hbm);
                };

                Samples writes;
                std::vector<uint64_t> expected;
                if (overwrite) {
                    expected.resize(size_t(used) * kBlockBytes / sizeof(uint64_t));
                    std::mt19937_64 rng(Clock::now().time_since_epoch().count());
                    for (auto& word : expected)
                        word = rng();
                    pages.upload(reinterpret_cast<const uint8_t*>(expected.data()), size_t(used) * kBlockBytes);
                    writes = phase(Operation::Write);
                }
                auto reads = phase(Operation::Read);
                if (overwrite) {
                    std::vector<uint64_t> chunk(1024 * kBlockBytes / sizeof(uint64_t));
                    for (size_t i = 0; i < expected.size(); i += chunk.size()) {
                        const size_t len = std::min(chunk.size(), expected.size() - i);
                        check(cudaMemcpy(chunk.data(), pages.ptr + i * sizeof(uint64_t),
                                         len * sizeof(uint64_t), cudaMemcpyDeviceToHost));
                        auto bad = std::mismatch(chunk.begin(), chunk.begin() + len, expected.begin() + i);
                        if (bad.first != chunk.begin() + len) {
                            const size_t page = (i + (bad.first - chunk.begin())) * sizeof(uint64_t) / kBlockBytes;
                            throw std::runtime_error("Readback mismatch at block " +
                                                     std::to_string(links[0].remote.nvme.first_block + order[page]));
                        }
                    }
                    std::fprintf(stderr, "[verify] queues=%u qd=%u pages=%u mismatches=0\n", queues, qd, used);
                    writes.report(context, "write", access, queues, qd, warm);
                }
                reads.report(context, "read", access, queues, qd, warm);
            }
        }
    }
};
} // namespace example
