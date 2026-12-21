/*
   GCTA: a tool for Genome-wide Complex Trait Analysis

   posix_span_io.hpp — Shared POSIX pread/preadv span coalescer & RAII fd layer.
   Used by BedBackend, GrmBedInt8, and pgen_hardcall to coalesce contiguous
   ascending file+destination spans into single syscalls and bridge forward byte
   gaps (<= max_gap_bytes) into a lazily allocated 64B-aligned discard buffer.
*/

#ifndef GCTA_POSIX_SPAN_IO_HPP
#define GCTA_POSIX_SPAN_IO_HPP

#include "mem.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __linux__
#include <sys/mman.h>
#include <sys/vfs.h>
#endif

static_assert(sizeof(off_t) >= 8, "posix_span_io requires 64-bit file offsets");

namespace gcta_io {

class PosixUniqueFd {
public:
    PosixUniqueFd() noexcept = default;
    explicit PosixUniqueFd(int fd) noexcept : fd_(fd) {}
    ~PosixUniqueFd() { reset(); }

    PosixUniqueFd(const PosixUniqueFd&) = delete;
    PosixUniqueFd& operator=(const PosixUniqueFd&) = delete;

    PosixUniqueFd(PosixUniqueFd&& other) noexcept : fd_(other.fd_) {
        other.fd_ = -1;
    }

    PosixUniqueFd& operator=(PosixUniqueFd&& other) noexcept {
        if (this != &other) {
            reset(other.fd_);
            other.fd_ = -1;
        }
        return *this;
    }

    [[nodiscard]] int get() const noexcept { return fd_; }

    int release() noexcept {
        const int f = fd_;
        fd_ = -1;
        return f;
    }

    explicit operator bool() const noexcept { return fd_ >= 0; }

    void reset(int new_fd = -1) noexcept {
        if (fd_ >= 0) {
            ::close(fd_);
        }
        fd_ = new_fd;
    }

private:
    int fd_ = -1;
};

inline std::string posix_errno_str() {
    return std::string(std::strerror(errno));
}

inline PosixUniqueFd open_posix_readonly_throwing(const std::string& path) {
    int flags = O_RDONLY;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    const int fd = ::open(path.c_str(), flags);
    if (fd < 0) {
        throw std::runtime_error("can't open [" + path + "]: " + posix_errno_str());
    }
    return PosixUniqueFd(fd);
}

inline uint64_t stat_file_size_throwing(int fd, const std::string& path) {
    struct stat st;
    if (::fstat(fd, &st) != 0) {
        throw std::runtime_error("can't stat [" + path + "]: " + posix_errno_str());
    }
    if (st.st_size < 0) {
        throw std::runtime_error("invalid file size on [" + path + "].");
    }
    return static_cast<uint64_t>(st.st_size);
}

inline void pread_full_throwing(int fd, void* dst, std::size_t len, uint64_t off, const std::string& path) {
    auto* p = static_cast<uint8_t*>(dst);
    constexpr std::size_t kMaxSinglePread = 1ULL << 30; // < INT_MAX (macOS) and 0x7ffff000 (Linux)
    while (len > 0) {
        const std::size_t req = std::min<std::size_t>(len, kMaxSinglePread);
        const ssize_t r = ::pread(fd, p, req, static_cast<off_t>(off));
        if (r < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("read error on [" + path + "]: " + posix_errno_str());
        }
        if (r == 0) {
            throw std::runtime_error("unexpected end of file in [" + path + "].");
        }
        p += r;
        len -= static_cast<std::size_t>(r);
        off += static_cast<uint64_t>(r);
    }
}

inline void preadv_full_throwing(int fd, struct iovec* iov, int cnt, uint64_t off, const std::string& path) {
    if (cnt <= 0) return;
    if (cnt == 1) {
        pread_full_throwing(fd, iov[0].iov_base, iov[0].iov_len, off, path);
        return;
    }
#if defined(__linux__) || defined(__APPLE__)
    int idx = 0;
    uint64_t pos = off;
    while (idx < cnt) {
        while (idx < cnt && iov[idx].iov_len == 0) {
            ++idx;
        }
        if (idx >= cnt) return;
        const int rem_cnt = cnt - idx;
        if (rem_cnt == 1) {
            pread_full_throwing(fd, iov[idx].iov_base, iov[idx].iov_len, pos, path);
            return;
        }
        ssize_t r;
        do {
            r = ::preadv(fd, iov + idx, rem_cnt, static_cast<off_t>(pos));
        } while (r < 0 && errno == EINTR);
        if (r < 0) {
            throw std::runtime_error("read error on [" + path + "]: " + posix_errno_str());
        }
        if (r == 0) {
            throw std::runtime_error("unexpected end of file in [" + path + "].");
        }
        std::size_t done = static_cast<std::size_t>(r);
        pos += static_cast<uint64_t>(done);
        while (idx < cnt && done >= iov[idx].iov_len) {
            done -= iov[idx].iov_len;
            ++idx;
        }
        if (idx < cnt && done > 0) {
            iov[idx].iov_base = static_cast<uint8_t*>(iov[idx].iov_base) + done;
            iov[idx].iov_len -= done;
        }
    }
#else
    uint64_t pos = off;
    for (int i = 0; i < cnt; ++i) {
        pread_full_throwing(fd, iov[i].iov_base, iov[i].iov_len, pos, path);
        pos += static_cast<uint64_t>(iov[i].iov_len);
    }
#endif
}

struct FileByteSpan {
    uint64_t file_off = 0;
    std::size_t len = 0;
    uint8_t* dst = nullptr;
};

namespace detail {

inline bool is_network_filesystem(int fd) noexcept {
#if defined(__linux__)
    if (fd < 0) return false;
    struct statfs sfs{};
    if (::fstatfs(fd, &sfs) != 0) return false;
    const auto ftype = static_cast<uint64_t>(sfs.f_type);
    return ftype == 0x0BD00BD0ULL  // Lustre (LL_SUPER_MAGIC)
        || ftype == 0x47504653ULL  // GPFS (Spectrum Scale)
        || ftype == 0x00006969ULL  // NFS (NFS_SUPER_MAGIC)
        || ftype == 0x00C36400ULL  // CephFS (CEPH_SUPER_MAGIC)
        || ftype == 0xFE534D42ULL  // SMB2
        || ftype == 0xFF534D42ULL; // CIFS
#else
    (void)fd;
    return false;
#endif
}

inline bool is_file_mostly_page_cached(int fd, uint64_t start_off, uint64_t end_off) noexcept {
#if defined(__linux__)
    if (fd < 0 || end_off <= start_off) return false;
    const long raw_ps = ::sysconf(_SC_PAGESIZE);
    if (raw_ps <= 0) return false;
    const uint64_t ps = static_cast<uint64_t>(raw_ps);
    const uint64_t p_beg = start_off / ps;
    const uint64_t p_end = (end_off - 1ULL) / ps;
    const uint64_t n_pages = (p_end >= p_beg) ? (p_end - p_beg + 1ULL) : 0ULL;
    if (n_pages == 0) return false;

    constexpr uint64_t kSamples = 64ULL;
    const uint64_t n_probe = std::min<uint64_t>(kSamples, n_pages);
    uint64_t resident = 0;
    for (uint64_t i = 0; i < n_probe; ++i) {
        const uint64_t p_idx = (n_probe <= 1)
            ? p_beg
            : (p_beg + (i * (n_pages - 1ULL)) / (n_probe - 1ULL));
        const off_t off = static_cast<off_t>(p_idx * ps);
        void* mapped = ::mmap(nullptr, static_cast<size_t>(ps), PROT_READ, MAP_SHARED, fd, off);
        if (mapped == MAP_FAILED) return false;
        unsigned char vec = 0;
        const int rc = ::mincore(mapped, static_cast<size_t>(ps), &vec);
        (void)::munmap(mapped, static_cast<size_t>(ps));
        if (rc != 0) return false;
        if ((vec & 1u) != 0u) ++resident;
    }
    return resident * 5ULL >= n_probe * 4ULL;  // >= 80% cached
#else
    (void)fd;
    (void)start_off;
    (void)end_off;
    return false;
#endif
}

inline int default_direct_read_threads() noexcept {
    if (const char* rt_env = std::getenv("GCTA_IO_READ_THREADS");
        rt_env != nullptr && *rt_env != '\0') {
        const int env_rt = std::atoi(rt_env);
        if (env_rt > 0) {
            return std::clamp(env_rt, 1, 32);
        }
    }
    int hw = 1;
#ifdef _OPENMP
    hw = std::max(1, omp_get_max_threads());
#else
    hw = static_cast<int>(std::max<unsigned>(1u, std::thread::hardware_concurrency()));
#endif
    return auto_direct_io_threads(hw);
}

class DirectSpanPool {
public:
    static constexpr uint64_t kDioAlign         = 4096ULL;
    static constexpr uint64_t kWorkUnitBytes    = 8ULL << 20;
    static constexpr uint64_t kMinDirectBytes   = 16ULL << 20;
    static constexpr uint64_t kMinAutoFileBytes = 64ULL << 20;

    DirectSpanPool() = default;
    DirectSpanPool(const DirectSpanPool&) = delete;
    DirectSpanPool& operator=(const DirectSpanPool&) = delete;

    ~DirectSpanPool() noexcept {
        {
            std::lock_guard<std::mutex> lock(mu);
            shutdown = true;
            ++gen;
        }
        cv_work.notify_all();
        workers.clear();
    }

    void scatter_slice(const uint8_t* wbuf, uint64_t slice_file_beg, uint64_t slice_file_end) const noexcept {
        const uint64_t copy_beg = std::max(slice_file_beg, job_f_beg);
        const uint64_t copy_end = std::min(slice_file_end, job_f_end);
        if (copy_beg >= copy_end || job_iov_cnt == 0) return;

        uint64_t rel_cur = copy_beg - job_f_beg;
        const uint64_t rel_end = copy_end - job_f_beg;
        const uint64_t* it = std::upper_bound(job_iov_ends, job_iov_ends + job_iov_cnt, rel_cur);
        size_t k = static_cast<size_t>(it - job_iov_ends);
        while (rel_cur < rel_end && k < job_iov_cnt) {
            const uint64_t seg_beg = (k == 0) ? 0ULL : job_iov_ends[k - 1];
            const uint64_t seg_end = job_iov_ends[k];
            if (rel_cur < seg_end) {
                const uint64_t take = std::min(rel_end, seg_end) - rel_cur;
                if (job_iov[k].iov_base != job_discard_ptr) {
                    uint8_t* const dst =
                        static_cast<uint8_t*>(job_iov[k].iov_base) + static_cast<size_t>(rel_cur - seg_beg);
                    const uint8_t* const src =
                        wbuf + static_cast<size_t>((job_f_beg + rel_cur) - slice_file_beg);
                    std::memcpy(dst, src, static_cast<size_t>(take));
                }
                rel_cur += take;
            }
            ++k;
        }
    }

    void run_parallel_pread(int read_fd,
                            const std::string& path,
                            const struct iovec* iov,
                            const uint64_t* iov_ends,
                            size_t iov_cnt,
                            const void* discard_ptr,
                            uint64_t f_beg,
                            uint64_t f_end,
                            uint64_t mid_beg,
                            uint64_t r_end_aligned,
                            int max_threads,
                            bool strict_direct_align) {
        if (mid_beg >= f_end || iov_cnt == 0) return;
        const uint64_t first_aligned = std::min<uint64_t>(
            r_end_aligned,
            ((mid_beg + kWorkUnitBytes - 1ULL) / kWorkUnitBytes) * kWorkUnitBytes);
        const uint64_t rem = (r_end_aligned > first_aligned) ? (r_end_aligned - first_aligned) : 0ULL;
        const uint64_t tail_tasks = (rem + kWorkUnitBytes - 1ULL) / kWorkUnitBytes;
        const uint64_t total_tasks = 1ULL + tail_tasks;

        const int clamped_max = std::max(1, max_threads);
        const int eff_W = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(clamped_max), total_tasks));
        const int need_pool = std::max(pool_size, eff_W);
        ensure_worker_bufs(need_pool);

        job_fd = read_fd;
        job_path = &path;
        job_iov = iov;
        job_iov_ends = iov_ends;
        job_iov_cnt = iov_cnt;
        job_discard_ptr = discard_ptr;
        job_f_beg = f_beg;
        job_f_end = f_end;
        job_mid_beg = mid_beg;
        job_first_aligned = first_aligned;
        job_r_end_aligned = r_end_aligned;
        job_num_tasks = total_tasks;
        job_strict_direct_align = strict_direct_align;

        if (eff_W <= 1) {
            job_errs[0] = nullptr;
            job_next_task.store(0ULL, std::memory_order_relaxed);
            execute_tasks(0);
            if (job_errs[0]) std::rethrow_exception(job_errs[0]);
            return;
        }

        ensure_workers(eff_W);
        std::fill(job_errs.begin(), job_errs.end(), nullptr);
        {
            std::lock_guard<std::mutex> lock(mu);
            job_next_task.store(0ULL, std::memory_order_relaxed);
            active = pool_size - 1;
            ++gen;
        }
        cv_work.notify_all();
        execute_tasks(0);
        {
            std::unique_lock<std::mutex> lock(mu);
            cv_done.wait(lock, [&]() { return active == 0; });
        }
        for (const std::exception_ptr& e : job_errs) {
            if (e) std::rethrow_exception(e);
        }
    }

    bool try_read_direct(int buffered_fd,
                         const std::string& path,
                         const struct iovec* iov,
                         const uint64_t* iov_ends,
                         size_t iov_cnt,
                         const void* discard_ptr,
                         uint64_t batch_start_off,
                         uint64_t batch_bytes) {
#if defined(__linux__) && defined(O_DIRECT)
        if (batch_bytes < kMinDirectBytes || iov_cnt == 0) return false;
        if (cached_path != path) {
            direct_fd.reset();
            probed = false;
            unavailable = false;
            cached_path = path;
        }
        if (unavailable) return false;

        if (!direct_fd) {
            const char* const dio_env = std::getenv("GCTA_IO_DIRECT");
            if (dio_env != nullptr && std::strcmp(dio_env, "0") == 0) {
                unavailable = true;
                return false;
            }
            const bool force_direct = (dio_env != nullptr && std::strcmp(dio_env, "0") != 0);
            if (!force_direct) {
                if (is_network_filesystem(buffered_fd)) {
                    unavailable = true;
                    return false;
                }
                const uint64_t fsize = stat_file_size_throwing(buffered_fd, path);
                if (fsize < kMinAutoFileBytes || is_file_mostly_page_cached(buffered_fd, 0ULL, fsize)) {
                    unavailable = true;
                    return false;
                }
            }
            int dflags = O_RDONLY | O_DIRECT;
#ifdef O_CLOEXEC
            dflags |= O_CLOEXEC;
#endif
            const int dfd = ::open(path.c_str(), dflags);
            if (dfd < 0) {
                if (errno == EINVAL || errno == EOPNOTSUPP || errno == EPERM) {
                    unavailable = true;
                    return false;
                }
                throw std::runtime_error("open(O_DIRECT) failed on [" + path + "]: " + posix_errno_str());
            }
            direct_fd.reset(dfd);
        }

        const uint64_t f_beg = batch_start_off;
        const uint64_t f_end = batch_start_off + batch_bytes;
        const uint64_t r_beg = f_beg & ~static_cast<uint64_t>(kDioAlign - 1ULL);
        const uint64_t r_end_aligned =
            (f_end + static_cast<uint64_t>(kDioAlign - 1ULL)) & ~static_cast<uint64_t>(kDioAlign - 1ULL);
        uint64_t mid_beg = r_beg;

        if (!probed) {
            ensure_worker_bufs(std::max(1, pool_size));
            uint8_t* const pbuf = worker_bufs[0].get();
            ssize_t probe_r = -1;
            do {
                probe_r = ::pread(direct_fd.get(), pbuf, static_cast<size_t>(kDioAlign), static_cast<off_t>(r_beg));
            } while (probe_r < 0 && errno == EINTR);
            if (probe_r < 0) {
                if (errno == EINVAL || errno == EOPNOTSUPP || errno == EPERM) {
                    direct_fd.reset();
                    unavailable = true;
                    return false;
                }
                throw std::runtime_error("pread(O_DIRECT) probe failed on [" + path + "]: " + posix_errno_str());
            }
            if (probe_r == 0) {
                throw std::runtime_error("unexpected end of file in [" + path + "].");
            }
            mid_beg = r_beg + static_cast<uint64_t>(probe_r);
            if (static_cast<uint64_t>(probe_r) != kDioAlign && mid_beg < f_end) {
                direct_fd.reset();
                unavailable = true;
                return false;
            }
            probed = true;
            job_iov = iov;
            job_iov_ends = iov_ends;
            job_iov_cnt = iov_cnt;
            job_discard_ptr = discard_ptr;
            job_f_beg = f_beg;
            job_f_end = f_end;
            scatter_slice(pbuf, r_beg, mid_beg);
        }

        run_parallel_pread(
            direct_fd.get(), path, iov, iov_ends, iov_cnt, discard_ptr,
            f_beg, f_end, mid_beg, r_end_aligned, default_direct_read_threads(), true);
        return true;
#else
        (void)buffered_fd;
        (void)path;
        (void)iov;
        (void)iov_ends;
        (void)iov_cnt;
        (void)discard_ptr;
        (void)batch_start_off;
        (void)batch_bytes;
        return false;
#endif
    }

private:
    void ensure_worker_bufs(int n) {
        const size_t need = static_cast<size_t>(std::max(1, n));
        if (worker_bufs.size() < need) {
            worker_bufs.resize(need);
        }
        for (size_t i = 0; i < need; ++i) {
            if (!worker_bufs[i]) {
                worker_bufs[i] = make_aligned_uninitialized<uint8_t, kDioAlign>(static_cast<size_t>(kWorkUnitBytes));
                if (!worker_bufs[i]) {
                    throw std::bad_alloc();
                }
            }
        }
        if (job_errs.size() < need) {
            job_errs.resize(need);
        }
    }

    void ensure_workers(int W) {
        if (W <= pool_size) return;
        workers.reserve(static_cast<size_t>(W - 1));
        const uint64_t cur_gen = gen;
        for (int k = pool_size; k < W; ++k) {
            workers.emplace_back([this, k, cur_gen]() { worker_loop(k, cur_gen); });
        }
        pool_size = W;
    }

    void read_slice(int wid, uint64_t s_beg, uint64_t s_end) const {
        const uint64_t need_end = std::min(s_end, job_f_end);
        if (s_beg >= need_end) return;
        uint8_t* const wbuf = worker_bufs[static_cast<size_t>(wid)].get();
        uint64_t cur = s_beg;
        while (cur < need_end) {
            const uint64_t req_end = job_strict_direct_align ? s_end : need_end;
            const size_t chunk = static_cast<size_t>(req_end - cur);
            uint8_t* const dst = wbuf + static_cast<size_t>(cur - s_beg);
            const ssize_t r = ::pread(job_fd, dst, chunk, static_cast<off_t>(cur));
            if (r < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("pread failed on [" + *job_path + "]: " + posix_errno_str());
            }
            if (r == 0) {
                throw std::runtime_error("unexpected end of file in [" + *job_path + "].");
            }
            if (job_strict_direct_align &&
                (static_cast<uint64_t>(r) & (kDioAlign - 1ULL)) != 0ULL &&
                cur + static_cast<uint64_t>(r) < need_end) {
                throw std::runtime_error("unaligned short pread(O_DIRECT) on [" + *job_path + "].");
            }
            cur += static_cast<uint64_t>(r);
        }
        scatter_slice(wbuf, s_beg, need_end);
    }

    void execute_tasks(int wid) const {
        try {
            for (;;) {
                const uint64_t t = job_next_task.fetch_add(1ULL, std::memory_order_relaxed);
                if (t >= job_num_tasks) break;
                const uint64_t sb = (t == 0)
                    ? job_mid_beg
                    : (job_first_aligned + (t - 1ULL) * kWorkUnitBytes);
                const uint64_t se = (t == 0)
                    ? job_first_aligned
                    : std::min<uint64_t>(job_r_end_aligned, sb + kWorkUnitBytes);
                if (sb < se) {
                    read_slice(wid, sb, se);
                }
            }
        } catch (...) {
            job_errs[static_cast<size_t>(wid)] = std::current_exception();
        }
    }

    void worker_loop(int wid, uint64_t seen_gen) {
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mu);
                cv_work.wait(lock, [&]() { return shutdown || gen != seen_gen; });
                if (shutdown) return;
                seen_gen = gen;
            }
            execute_tasks(wid);
            {
                std::lock_guard<std::mutex> lock(mu);
                if (--active == 0) {
                    cv_done.notify_one();
                }
            }
        }
    }

    std::string cached_path;
    PosixUniqueFd direct_fd;
    bool probed = false;
    bool unavailable = false;

    int pool_size = 1;
    std::vector<AlignedUniquePtr<uint8_t, kDioAlign>> worker_bufs;
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    uint64_t gen = 0;
    int active = 0;
    bool shutdown = false;
    mutable std::vector<std::exception_ptr> job_errs;
    std::vector<std::jthread> workers;

    int job_fd = -1;
    const std::string* job_path = nullptr;
    const struct iovec* job_iov = nullptr;
    const uint64_t* job_iov_ends = nullptr;
    size_t job_iov_cnt = 0;
    const void* job_discard_ptr = nullptr;
    uint64_t job_f_beg = 0;
    uint64_t job_f_end = 0;
    uint64_t job_mid_beg = 0;
    uint64_t job_first_aligned = 0;
    uint64_t job_r_end_aligned = 0;
    uint64_t job_num_tasks = 0;
    mutable std::atomic<uint64_t> job_next_task{0};
    bool job_strict_direct_align = false;
};

}  // namespace detail

class SpanBatchCoalescer {
public:
    static constexpr uint64_t kDefaultMaxGapBytes = 2ULL << 20;
    static constexpr uint64_t kDefaultMaxBatchBytes = 1ULL << 30;

#if defined(IOV_MAX)
    static constexpr int kMaxIov = (IOV_MAX < 1024) ? IOV_MAX : 1024;
#else
    static constexpr int kMaxIov = 1024;
#endif

    SpanBatchCoalescer() { iov_.reserve(64); }
    SpanBatchCoalescer(const SpanBatchCoalescer&) = delete;
    SpanBatchCoalescer& operator=(const SpanBatchCoalescer&) = delete;
    SpanBatchCoalescer(SpanBatchCoalescer&&) noexcept = default;
    SpanBatchCoalescer& operator=(SpanBatchCoalescer&&) noexcept = default;

    void read_spans(int fd,
                    const std::string& path,
                    std::span<const FileByteSpan> spans,
                    uint64_t max_gap_bytes = kDefaultMaxGapBytes,
                    bool drop_read_cache = false) {
        read_spans_impl(fd, path, spans, max_gap_bytes, drop_read_cache, 0);
    }

    // Exercise multi-threaded 8 MiB chunked pread + scatter_slice (e.g. in unit tests).
    void read_spans_parallel_for_test(int fd,
                                      const std::string& path,
                                      std::span<const FileByteSpan> spans,
                                      int num_threads,
                                      uint64_t max_gap_bytes = kDefaultMaxGapBytes) {
        read_spans_impl(fd, path, spans, max_gap_bytes, false, std::max(1, num_threads));
    }

private:
    void build_iov_ends(size_t cnt) {
        iov_ends_.resize(cnt);
        uint64_t cum = 0;
        for (size_t i = 0; i < cnt; ++i) {
            cum += static_cast<uint64_t>(iov_[i].iov_len);
            iov_ends_[i] = cum;
        }
    }

    void flush_batch(int fd,
                     const std::string& path,
                     bool drop_read_cache,
                     uint64_t batch_start_off,
                     uint64_t& batch_bytes,
                     int test_parallel_threads) {
        if (iov_.empty()) return;
        bool handled = false;
        if (test_parallel_threads > 0 && batch_bytes > 0) {
            if (!direct_) direct_ = std::make_unique<detail::DirectSpanPool>();
            build_iov_ends(iov_.size());
            direct_->run_parallel_pread(
                fd, path, iov_.data(), iov_ends_.data(), iov_.size(), discard_.data(),
                batch_start_off, batch_start_off + batch_bytes,
                batch_start_off, batch_start_off + batch_bytes,
                test_parallel_threads, false);
            handled = true;
        } else if (batch_bytes >= detail::DirectSpanPool::kMinDirectBytes) {
            if (!direct_) direct_ = std::make_unique<detail::DirectSpanPool>();
            build_iov_ends(iov_.size());
            handled = direct_->try_read_direct(
                fd, path, iov_.data(), iov_ends_.data(), iov_.size(), discard_.data(),
                batch_start_off, batch_bytes);
        }

        if (!handled) {
            if (iov_.size() == 1) {
                pread_full_throwing(fd, iov_[0].iov_base, iov_[0].iov_len, batch_start_off, path);
            } else {
                preadv_full_throwing(fd, iov_.data(), static_cast<int>(iov_.size()), batch_start_off, path);
            }
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
            if (drop_read_cache && batch_bytes >= 8192ULL) {
                const uint64_t drop_beg = (batch_start_off + 4095ULL) & ~4095ULL;
                const uint64_t drop_end = (batch_start_off + batch_bytes) & ~4095ULL;
                if (drop_end > drop_beg) {
                    (void)::posix_fadvise(
                        fd,
                        static_cast<off_t>(drop_beg),
                        static_cast<off_t>(drop_end - drop_beg),
                        POSIX_FADV_DONTNEED);
                }
            }
#else
            (void)drop_read_cache;
#endif
        }
        iov_.clear();
        batch_bytes = 0;
    }

    void read_spans_impl(int fd,
                         const std::string& path,
                         std::span<const FileByteSpan> spans,
                         uint64_t max_gap_bytes,
                         bool drop_read_cache,
                         int test_parallel_threads) {
        iov_.clear();
        uint64_t batch_start_off = 0;
        uint64_t next_file_off = 0;
        uint64_t batch_bytes = 0;

        const uint64_t eff_max_gap = std::min<uint64_t>(max_gap_bytes, kDefaultMaxBatchBytes);

        for (const FileByteSpan& s : spans) {
            if (s.len == 0) continue;
            if (s.len > kDefaultMaxBatchBytes) {
                flush_batch(fd, path, drop_read_cache, batch_start_off, batch_bytes, test_parallel_threads);
                struct iovec single_iov{s.dst, s.len};
                const uint64_t single_end = static_cast<uint64_t>(s.len);
                bool single_done = false;
                if (test_parallel_threads > 0) {
                    if (!direct_) direct_ = std::make_unique<detail::DirectSpanPool>();
                    direct_->run_parallel_pread(
                        fd, path, &single_iov, &single_end, 1, discard_.data(),
                        s.file_off, s.file_off + single_end,
                        s.file_off, s.file_off + single_end,
                        test_parallel_threads, false);
                    single_done = true;
                } else if (s.len >= detail::DirectSpanPool::kMinDirectBytes) {
                    if (!direct_) direct_ = std::make_unique<detail::DirectSpanPool>();
                    single_done = direct_->try_read_direct(
                        fd, path, &single_iov, &single_end, 1, discard_.data(),
                        s.file_off, single_end);
                }
                if (!single_done) {
                    pread_full_throwing(fd, s.dst, s.len, s.file_off, path);
                }
                continue;
            }

            bool start_new = iov_.empty();
            bool bridged_gap = false;
            if (!start_new) {
                if (s.file_off < next_file_off) {
                    start_new = true;
                } else if (s.file_off > next_file_off) {
                    const uint64_t gap_bytes = s.file_off - next_file_off;
                    if (gap_bytes <= eff_max_gap &&
                        iov_.size() + 2 <= static_cast<std::size_t>(kMaxIov) &&
                        batch_bytes + gap_bytes + s.len <= kDefaultMaxBatchBytes) {
                        if (discard_.size() < static_cast<std::size_t>(eff_max_gap)) {
                            // Allocated lazily on the first gap in this read_spans() call,
                            // before any iovec in iov_ references discard_.data().
                            discard_.resize(static_cast<std::size_t>(eff_max_gap));
                        }
                        iov_.push_back({discard_.data(), static_cast<std::size_t>(gap_bytes)});
                        batch_bytes += gap_bytes;
                        next_file_off = s.file_off;
                        bridged_gap = true;
                    } else {
                        start_new = true;
                    }
                }
            }

            if (!start_new && !bridged_gap) {
                const bool can_coalesce =
                    !iov_.empty() &&
                    iov_.back().iov_base != discard_.data() &&
                    static_cast<uint8_t*>(iov_.back().iov_base) + iov_.back().iov_len == s.dst;
                if (batch_bytes + s.len > kDefaultMaxBatchBytes ||
                    (!can_coalesce && iov_.size() + 1 > static_cast<std::size_t>(kMaxIov))) {
                    start_new = true;
                }
            }

            if (start_new) {
                flush_batch(fd, path, drop_read_cache, batch_start_off, batch_bytes, test_parallel_threads);
                batch_start_off = s.file_off;
                next_file_off = s.file_off;
            }

            if (!iov_.empty() &&
                iov_.back().iov_base != discard_.data() &&
                static_cast<uint8_t*>(iov_.back().iov_base) + iov_.back().iov_len == s.dst) {
                iov_.back().iov_len += s.len;
            } else {
                iov_.push_back({s.dst, s.len});
            }
            batch_bytes += s.len;
            next_file_off = s.file_off + s.len;
        }
        flush_batch(fd, path, drop_read_cache, batch_start_off, batch_bytes, test_parallel_threads);
    }

    AlignedRawBuffer<uint8_t, 64> discard_;
    std::vector<struct iovec> iov_;
    std::vector<uint64_t> iov_ends_;
    std::unique_ptr<detail::DirectSpanPool> direct_;
};

}  // namespace gcta_io

#endif  // GCTA_POSIX_SPAN_IO_HPP
