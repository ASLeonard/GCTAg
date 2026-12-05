#pragma once

#include "mem.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/mman.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <exception>
#include <mutex>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace gcta_io {

// Cap per-syscall I/O to 1 GiB (safely below INT_MAX on macOS/Darwin and
// 0x7ffff000 on Linux, where read()/pread()/write()/pwrite() cap or fail).
inline constexpr size_t kMaxIoChunkBytes = 1ULL << 30;

// Blocking read of exactly `count` bytes from `fd` into `buf`, retrying on
// EINTR and short reads. Throws std::runtime_error on EOF or hard error
// (safe inside worker threads; never calls LOGGER.e).
inline void read_exact_throwing(int fd, void* buf, size_t count, const std::string& path) {
    char* p = static_cast<char*>(buf);
    size_t done = 0;
    while (done < count) {
        const size_t step = std::min(kMaxIoChunkBytes, count - done);
        const ssize_t r = ::read(fd, p + done, step);
        if (r < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("read() failed on [" + path + "]: " + std::string(std::strerror(errno)));
        }
        if (r == 0) {
            throw std::runtime_error("unexpected EOF reading [" + path + "] (expected " +
                                     std::to_string(count) + " bytes, got " + std::to_string(done) + ").");
        }
        done += static_cast<size_t>(r);
    }
}

// pread-based counterpart to read_exact_throwing: reads exactly `count` bytes
// starting at `offset`, retrying on EINTR and short reads.
inline void read_exact_at_throwing(int fd, void* buf, size_t count, off_t offset, const std::string& path) {
    char* p = static_cast<char*>(buf);
    size_t done = 0;
    while (done < count) {
        const size_t step = std::min(kMaxIoChunkBytes, count - done);
        const ssize_t r = ::pread(fd, p + done, step, offset + static_cast<off_t>(done));
        if (r < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("pread() failed on [" + path + "]: " + std::string(std::strerror(errno)));
        }
        if (r == 0) {
            throw std::runtime_error("unexpected EOF reading [" + path + "] at offset " +
                                     std::to_string(static_cast<long long>(offset + static_cast<off_t>(done))) + ".");
        }
        done += static_cast<size_t>(r);
    }
}

// Blocking write of exactly `count` bytes from `buf` to `fd`, retrying on
// EINTR and short writes. Throws std::runtime_error on hard error.
inline void write_exact_throwing(int fd, const void* buf, size_t count, const std::string& path) {
    const char* p = static_cast<const char*>(buf);
    size_t done = 0;
    while (done < count) {
        const size_t step = std::min(kMaxIoChunkBytes, count - done);
        const ssize_t w = ::write(fd, p + done, step);
        if (w < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("write() failed on [" + path + "]: " + std::string(std::strerror(errno)));
        }
        if (w == 0) {
            throw std::runtime_error("write() made zero progress on [" + path + "].");
        }
        done += static_cast<size_t>(w);
    }
}

// pwrite-based counterpart to write_exact_throwing: writes exactly `count`
// bytes at `offset`, retrying on EINTR and short writes.
inline void pwrite_exact_throwing(int fd, const void* buf, size_t count, off_t offset, const std::string& path) {
    const char* p = static_cast<const char*>(buf);
    size_t done = 0;
    while (done < count) {
        const size_t step = std::min(kMaxIoChunkBytes, count - done);
        const ssize_t w = ::pwrite(fd, p + done, step, offset + static_cast<off_t>(done));
        if (w < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("pwrite() failed on [" + path + "]: " + std::string(std::strerror(errno)));
        }
        if (w == 0) {
            throw std::runtime_error("pwrite() made zero progress on [" + path + "].");
        }
        done += static_cast<size_t>(w);
    }
}

// Deterministic 64-bit FNV-1a hash over arbitrary bytes (never returns 0).
inline uint64_t hash_bytes(const void* data, size_t len) noexcept {
    constexpr uint64_t kPrime = 1099511628211ULL;
    uint64_t h = 1469598103934665603ULL;
    const auto* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= kPrime;
    }
    return h != 0 ? h : 1ULL;
}

// Deterministic 64-bit FNV-1a hash over ordered sample IDs ("FID\tIID"), each
// terminated by '\n' (byte-identical to MLMA_stream.cpp's v2 id_hash). Never 0.
inline uint64_t hash_sample_ids(const std::vector<std::string>& ids) noexcept {
    constexpr uint64_t kPrime = 1099511628211ULL;
    uint64_t h = 1469598103934665603ULL;
    for (const std::string& s : ids) {
        for (const unsigned char c : s) {
            h ^= c;
            h *= kPrime;
        }
        h ^= static_cast<unsigned char>('\n');
        h *= kPrime;
    }
    return h != 0 ? h : 1ULL;
}

inline std::string hash_hex(uint64_t h) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return std::string(buf);
}

// ---------------------------------------------------------------------------
// AsyncSeqWriter
//
// HPC-safe double-buffered sequential POSIX writer: strictly 1 dedicated
// std::jthread writes 64-byte-aligned slots in FIFO order while the caller
// prepares/packs the next slot. Zero mmap, zero posix_fadvise, zero mbind.
// ---------------------------------------------------------------------------
class AsyncSeqWriter {
public:
    AsyncSeqWriter(const std::string& path, size_t slot_bytes, off_t initial_offset = 0)
        : path_(path), owns_fd_(true)
    {
        int flags = O_WRONLY | O_CREAT | O_TRUNC;
#ifdef O_CLOEXEC
        flags |= O_CLOEXEC;
#endif
        fd_ = ::open(path_.c_str(), flags, 0644);
        if (fd_ < 0) {
            throw std::runtime_error("cannot open [" + path_ + "] for writing: " + std::string(std::strerror(errno)));
        }
        if (initial_offset > 0) {
            if (::lseek(fd_, initial_offset, SEEK_SET) == static_cast<off_t>(-1)) {
                const int err = errno;
                ::close(fd_);
                fd_ = -1;
                throw std::runtime_error("lseek() failed on [" + path_ + "]: " + std::string(std::strerror(err)));
            }
        }
        init_slots_and_start(slot_bytes);
    }

    AsyncSeqWriter(int fd, std::string path, size_t slot_bytes, bool take_ownership = false)
        : fd_(fd), path_(std::move(path)), owns_fd_(take_ownership)
    {
        if (fd_ < 0) {
            throw std::runtime_error("AsyncSeqWriter: invalid file descriptor for [" + path_ + "].");
        }
        init_slots_and_start(slot_bytes);
    }

    AsyncSeqWriter(const AsyncSeqWriter&) = delete;
    AsyncSeqWriter& operator=(const AsyncSeqWriter&) = delete;

    ~AsyncSeqWriter() noexcept {
        if (!finished_) {
            {
                std::lock_guard<std::mutex> lock(mu_);
                aborting_ = true;
                closing_ = true;
            }
            writer_.request_stop();
            work_cv_.notify_all();
            if (writer_.joinable()) {
                writer_.join();
            }
            if (owns_fd_ && fd_ >= 0) {
                ::close(fd_);
            }
            fd_ = -1;
            finished_ = true;
        }
    }

    // Acquire the next free aligned slot buffer (blocks only if both slots are
    // currently queued/in-flight). Caller may resize the returned buffer if a
    // single chunk exceeds the initial slot_bytes.
    AlignedRawBuffer<char, 64>& acquire_slot() {
        if (finished_) {
            throw std::logic_error("AsyncSeqWriter::acquire_slot called after finish().");
        }
        if (held_slot_ != -1) {
            throw std::logic_error("AsyncSeqWriter::acquire_slot called while a slot is already acquired.");
        }
        std::unique_lock<std::mutex> lock(mu_);
        space_cv_.wait(lock, [&]() {
            return failed_ || !slot_queued_[0] || !slot_queued_[1];
        });
        if (failed_) {
            std::rethrow_exception(io_error_);
        }
        const int cand = !slot_queued_[next_slot_] ? next_slot_ : (1 - next_slot_);
        next_slot_ = 1 - cand;
        held_slot_ = cand;
        return slots_[static_cast<size_t>(cand)];
    }

    char* acquire_slot(size_t& cap_out) {
        AlignedRawBuffer<char, 64>& buf = acquire_slot();
        cap_out = buf.size();
        return buf.data();
    }

    // Hand the currently acquired slot (containing `nbytes` bytes) to the
    // sequential writer thread.
    void submit_slot(size_t nbytes) {
        if (finished_) {
            throw std::logic_error("AsyncSeqWriter::submit_slot called after finish().");
        }
        if (held_slot_ < 0) {
            throw std::logic_error("AsyncSeqWriter::submit_slot called without an acquired slot.");
        }
        const int slot = held_slot_;
        if (nbytes > slots_[static_cast<size_t>(slot)].size()) {
            throw std::out_of_range("AsyncSeqWriter::submit_slot nbytes exceeds slot buffer size.");
        }
        {
            std::lock_guard<std::mutex> lock(mu_);
            held_slot_ = -1;
            if (failed_) {
                std::rethrow_exception(io_error_);
            }
            if (nbytes == 0) {
                return;
            }
            slot_queued_[static_cast<size_t>(slot)] = true;
            slot_len_[static_cast<size_t>(slot)] = nbytes;
            ring_[static_cast<size_t>(ring_tail_)] = slot;
            ring_tail_ = (ring_tail_ + 1) & 1;
            ++ring_count_;
        }
        work_cv_.notify_one();
    }

    // Wait until all submitted slots have been written to disk; rethrows any
    // writer I/O error.
    void drain() {
        std::unique_lock<std::mutex> lock(mu_);
        space_cv_.wait(lock, [&]() {
            return failed_ || (ring_count_ == 0 && !writer_busy_);
        });
        if (failed_) {
            std::rethrow_exception(io_error_);
        }
    }

    // Drain all pending sequential writes, then pwrite() a fixed region (e.g.
    // finalized header + diagonal array at offset 0) without altering the
    // sequential file offset.
    void pwrite_after_drain(off_t offset, const void* buf, size_t count) {
        if (finished_) {
            throw std::logic_error("AsyncSeqWriter::pwrite_after_drain called after finish().");
        }
        drain();
        if (count > 0) {
            pwrite_exact_throwing(fd_, buf, count, offset, path_);
        }
    }

    // Drain all queued slots, join writer thread, close fd (if owned), and
    // rethrow any I/O error.
    void finish() {
        if (finished_) return;
        {
            std::lock_guard<std::mutex> lock(mu_);
            closing_ = true;
        }
        work_cv_.notify_all();
        if (writer_.joinable()) {
            writer_.join();
        }
        int close_err = 0;
        if (owns_fd_ && fd_ >= 0) {
            if (::close(fd_) != 0) {
                close_err = errno;
            }
        }
        fd_ = -1;
        finished_ = true;
        held_slot_ = -1;
        slots_[0].reset();
        slots_[1].reset();
        if (failed_) {
            std::rethrow_exception(io_error_);
        }
        if (close_err != 0) {
            throw std::runtime_error("close() failed on [" + path_ + "]: " + std::string(std::strerror(close_err)));
        }
    }

    int fd() const noexcept { return fd_; }
    const std::string& path() const noexcept { return path_; }
    size_t slot_capacity() const noexcept { return slots_[0].size(); }

private:
    void init_slots_and_start(size_t slot_bytes) {
        const size_t cap = std::max<size_t>(1, slot_bytes);
        try {
            slots_[0].resize(cap);
            slots_[1].resize(cap);
            writer_ = std::jthread([this](std::stop_token st) { writer_loop(st); });
        } catch (...) {
            if (owns_fd_ && fd_ >= 0) {
                ::close(fd_);
            }
            fd_ = -1;
            finished_ = true;
            throw;
        }
    }

    void writer_loop(std::stop_token st) {
        while (true) {
            int slot = -1;
            size_t nbytes = 0;
            {
                std::unique_lock<std::mutex> lock(mu_);
                work_cv_.wait(lock, st, [&]() {
                    return ring_count_ > 0 || closing_ || aborting_ || failed_;
                });
                if (aborting_ || failed_) return;
                if (ring_count_ == 0) {
                    if (closing_ || st.stop_requested()) return;
                    continue;
                }
                slot = ring_[static_cast<size_t>(ring_head_)];
                ring_head_ = (ring_head_ + 1) & 1;
                --ring_count_;
                nbytes = slot_len_[static_cast<size_t>(slot)];
                writer_busy_ = true;
            }
            try {
                if (nbytes > 0) {
                    write_exact_throwing(fd_, slots_[static_cast<size_t>(slot)].data(), nbytes, path_);
                }
            } catch (...) {
                {
                    std::lock_guard<std::mutex> lock(mu_);
                    io_error_ = std::current_exception();
                    failed_ = true;
                    writer_busy_ = false;
                    slot_queued_[static_cast<size_t>(slot)] = false;
                }
                space_cv_.notify_all();
                return;
            }
            {
                std::lock_guard<std::mutex> lock(mu_);
                writer_busy_ = false;
                slot_queued_[static_cast<size_t>(slot)] = false;
            }
            space_cv_.notify_all();
        }
    }

    int fd_ = -1;
    std::string path_;
    bool owns_fd_ = false;

    std::array<AlignedRawBuffer<char, 64>, 2> slots_;
    std::array<bool, 2> slot_queued_{false, false};
    std::array<size_t, 2> slot_len_{0, 0};
    std::array<int, 2> ring_{0, 0};
    int ring_head_ = 0;
    int ring_tail_ = 0;
    int ring_count_ = 0;
    int next_slot_ = 0;
    int held_slot_ = -1;

    bool writer_busy_ = false;
    bool closing_ = false;
    bool aborting_ = false;
    bool finished_ = false;
    bool failed_ = false;
    std::exception_ptr io_error_;

    std::mutex mu_;
    std::condition_variable_any work_cv_;
    std::condition_variable_any space_cv_;
    std::jthread writer_;
};

// ---------------------------------------------------------------------------
// AsyncSeqReader
//
// HPC-safe double-buffered sequential POSIX reader: strictly 1 dedicated
// std::jthread reads contiguous chunks via pread() into 2 aligned slots while
// the caller unpacks/processes the previous slot. Zero mmap, zero posix_fadvise.
// ---------------------------------------------------------------------------
class AsyncSeqReader {
public:
    AsyncSeqReader(int fd, std::string path, off_t start_off, uint64_t total_bytes,
                   size_t slot_bytes, bool take_ownership = false, int read_threads = 0)
        : fd_(fd), path_(std::move(path)), owns_fd_(take_ownership),
          requested_read_threads_(read_threads)
    {
        if (fd_ < 0) {
            throw std::runtime_error("AsyncSeqReader: invalid file descriptor for [" + path_ + "].");
        }
        const size_t step = std::max<size_t>(1, slot_bytes);
        uint64_t done = 0;
        while (done < total_bytes) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(step, total_bytes - done));
            chunks_.emplace_back(start_off + static_cast<off_t>(done), n);
            done += n;
        }
        init_slots_and_start(std::min<size_t>(step, static_cast<size_t>(std::min<uint64_t>(step, total_bytes))));
    }

    AsyncSeqReader(int fd, std::string path, std::vector<std::pair<off_t, size_t>> chunks,
                   size_t max_slot_bytes = 0, bool take_ownership = false, int read_threads = 0)
        : fd_(fd), path_(std::move(path)), owns_fd_(take_ownership),
          requested_read_threads_(read_threads), chunks_(std::move(chunks))
    {
        if (fd_ < 0) {
            throw std::runtime_error("AsyncSeqReader: invalid file descriptor for [" + path_ + "].");
        }
        size_t cap = max_slot_bytes;
        if (cap == 0) {
            for (const auto& c : chunks_) {
                if (c.second > cap) cap = c.second;
            }
        }
        init_slots_and_start(cap);
    }

    AsyncSeqReader(const AsyncSeqReader&) = delete;
    AsyncSeqReader& operator=(const AsyncSeqReader&) = delete;

    ~AsyncSeqReader() noexcept {
        stop();
    }

    // Retrieve the next ready slot. Returns false cleanly at EOF; rethrows any
    // reader I/O exception. Auto-releases any previously held slot if the
    // caller has not already called release_slot().
    bool next_slot(const char*& data, size_t& len) {
        if (held_slot_ != -1) {
            release_slot();
        }
        std::unique_lock<std::mutex> lock(mu_);
        ready_cv_.wait(lock, [&]() {
            return failed_ || ring_count_ > 0 || eof_;
        });
        if (failed_) {
            std::rethrow_exception(io_error_);
        }
        if (ring_count_ == 0) {
            data = nullptr;
            len = 0;
            return false;
        }
        const int slot = ring_[static_cast<size_t>(ring_head_)];
        ring_head_ = (ring_head_ + 1) & 1;
        --ring_count_;
        held_slot_ = slot;
        data = slots_[static_cast<size_t>(slot)].data() + slot_data_off_[static_cast<size_t>(slot)];
        len = slot_len_[static_cast<size_t>(slot)];
        return true;
    }

    // Release the currently held slot so the background reader can reuse it.
    void release_slot() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (held_slot_ < 0) return;
            slot_busy_[static_cast<size_t>(held_slot_)] = false;
            held_slot_ = -1;
        }
        free_cv_.notify_one();
    }

    // Stop and join the reader thread and close fd (if owned). Idempotent.
    void stop() noexcept {
        if (stopped_) return;
        stopped_ = true;
        reader_.request_stop();
        free_cv_.notify_all();
        if (reader_.joinable()) {
            reader_.join();
        }
        held_slot_ = -1;
        direct_active_.store(false, std::memory_order_relaxed);
        if (direct_fd_ >= 0) {
            ::close(direct_fd_);
            direct_fd_ = -1;
        }
        if (owns_fd_ && fd_ >= 0) {
            ::close(fd_);
        }
        fd_ = -1;
        slots_[0].reset();
        slots_[1].reset();
        slot_data_off_ = {0, 0};
        chunks_.clear();
        chunks_.shrink_to_fit();
    }

    int fd() const noexcept { return fd_; }
    const std::string& path() const noexcept { return path_; }
    bool using_direct_io() const noexcept { return direct_active_.load(std::memory_order_relaxed); }
    int active_read_threads() const noexcept {
        return direct_active_.load(std::memory_order_relaxed) ? direct_threads_ : 1;
    }

private:
    static bool is_file_mostly_page_cached(int fd, uint64_t start_off, uint64_t end_off) noexcept {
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

    void init_slots_and_start(size_t max_slot_bytes) {
        if (chunks_.empty()) {
            eof_ = true;
            return;
        }
        const size_t cap = std::max<size_t>(1, max_slot_bytes) + 8192ULL;
        try {
#if defined(__linux__) && defined(O_DIRECT)
            uint64_t total_read_bytes = 0;
            uint64_t min_off = std::numeric_limits<uint64_t>::max();
            uint64_t max_end = 0;
            for (const auto& c : chunks_) {
                total_read_bytes += static_cast<uint64_t>(c.second);
                const uint64_t cbeg = static_cast<uint64_t>(std::max<off_t>(0, c.first));
                const uint64_t cend = cbeg + static_cast<uint64_t>(c.second);
                min_off = std::min(min_off, cbeg);
                max_end = std::max(max_end, cend);
            }
            const char* const dio_env = std::getenv("GCTA_IO_DIRECT");
            bool allow_direct = (dio_env == nullptr || std::strcmp(dio_env, "0") != 0);
            if (allow_direct && dio_env == nullptr &&
                total_read_bytes >= (64ULL << 20) && max_end > min_off &&
                is_file_mostly_page_cached(fd_, min_off, max_end)) {
                allow_direct = false;
            }
            if (allow_direct && total_read_bytes >= (64ULL << 20) && !path_.empty()) {
                int hw_threads = 1;
#ifdef _OPENMP
                hw_threads = std::max(1, omp_get_max_threads());
#else
                hw_threads = static_cast<int>(std::max<unsigned>(1u, std::thread::hardware_concurrency()));
#endif
                if (requested_read_threads_ > 0) {
                    direct_threads_ = std::clamp(requested_read_threads_, 1, 32);
                } else if (const char* rt_env = std::getenv("GCTA_IO_READ_THREADS");
                           rt_env != nullptr && *rt_env != '\0') {
                    const int env_rt = std::atoi(rt_env);
                    direct_threads_ = (env_rt > 0)
                        ? std::clamp(env_rt, 1, 32)
                        : auto_direct_io_threads(hw_threads);
                } else {
                    direct_threads_ = auto_direct_io_threads(hw_threads);
                }
                int dflags = O_RDONLY | O_DIRECT;
#ifdef O_CLOEXEC
                dflags |= O_CLOEXEC;
#endif
                const int dfd = ::open(path_.c_str(), dflags);
                if (dfd >= 0) {
                    direct_fd_ = dfd;
                    direct_active_.store(true, std::memory_order_relaxed);
                }
            }
#endif
            slots_[0].resize(cap);
            slots_[1].resize(cap);
            reader_ = std::jthread([this](std::stop_token st) { reader_loop(st); });
        } catch (...) {
            direct_active_.store(false, std::memory_order_relaxed);
            if (direct_fd_ >= 0) {
                ::close(direct_fd_);
                direct_fd_ = -1;
            }
            if (owns_fd_ && fd_ >= 0) {
                ::close(fd_);
            }
            fd_ = -1;
            stopped_ = true;
            throw;
        }
    }

    void reader_loop(std::stop_token st) {
        try {
#if defined(__linux__) && defined(O_DIRECT)
            struct DirectPool {
                int direct_fd = -1;
                std::string path;
                std::stop_token st;
                int num_workers = 0;

                std::mutex mu;
                std::condition_variable cv_work;
                std::condition_variable cv_done;
                uint64_t gen = 0;
                int active = 0;
                bool shutdown = false;

                char* job_buf = nullptr;
                uint64_t job_r_beg = 0;
                uint64_t job_f_end = 0;
                uint64_t job_mid_beg = 0;
                uint64_t job_first_aligned = 0;
                uint64_t job_r_end_aligned = 0;
                uint64_t job_num_tasks = 0;
                std::atomic<uint64_t> job_next_task{0};
                std::vector<std::exception_ptr> job_errs;
                std::vector<std::jthread> workers;

                DirectPool(int dfd, const std::string& p, std::stop_token stop_tok)
                    : direct_fd(dfd), path(p), st(stop_tok) {}

                ~DirectPool() noexcept {
                    {
                        std::lock_guard<std::mutex> lock(mu);
                        shutdown = true;
                        ++gen;
                    }
                    cv_work.notify_all();
                    workers.clear();
                }

                void ensure_workers(int W) {
                    if (num_workers > 0 || W <= 1) return;
                    num_workers = W;
                    job_errs.resize(static_cast<size_t>(W));
                    workers.reserve(static_cast<size_t>(W - 1));
                    for (int k = 1; k < W; ++k) {
                        workers.emplace_back([this, k]() { worker_loop(k); });
                    }
                }

                void read_slice(uint64_t s_beg, uint64_t s_end) const {
                    constexpr uint64_t kDioAlign = 4096ULL;
                    constexpr uint64_t kMaxDirectChunk = 64ULL << 20;
                    const uint64_t need_end = std::min(s_end, job_f_end);
                    uint64_t cur = s_beg;
                    while (cur < need_end && !st.stop_requested()) {
                        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(kMaxDirectChunk, s_end - cur));
                        char* const dst = job_buf + static_cast<size_t>(cur - job_r_beg);
                        const ssize_t r = ::pread(direct_fd, dst, chunk, static_cast<off_t>(cur));
                        if (r < 0) {
                            if (errno == EINTR) continue;
                            throw std::runtime_error("pread(O_DIRECT) failed on [" + path + "]: " + std::string(std::strerror(errno)));
                        }
                        if (r == 0) {
                            throw std::runtime_error("unexpected EOF in pread(O_DIRECT) on [" + path + "].");
                        }
                        if ((static_cast<uint64_t>(r) & (kDioAlign - 1ULL)) != 0 &&
                            cur + static_cast<uint64_t>(r) < need_end) {
                            throw std::runtime_error("unaligned short pread(O_DIRECT) on [" + path + "].");
                        }
                        cur += static_cast<uint64_t>(r);
                    }
                }

                void execute_tasks(int wid) {
                    constexpr uint64_t kWorkUnitBytes = 16ULL << 20;
                    try {
                        while (!st.stop_requested()) {
                            const uint64_t t = job_next_task.fetch_add(1ULL, std::memory_order_relaxed);
                            if (t >= job_num_tasks) break;
                            const uint64_t sb = (t == 0)
                                ? job_mid_beg
                                : (job_first_aligned + (t - 1ULL) * kWorkUnitBytes);
                            const uint64_t se = (t == 0)
                                ? job_first_aligned
                                : std::min<uint64_t>(job_r_end_aligned, sb + kWorkUnitBytes);
                            if (sb < se) {
                                read_slice(sb, se);
                            }
                        }
                    } catch (...) {
                        job_errs[static_cast<size_t>(wid)] = std::current_exception();
                    }
                }

                void worker_loop(int wid) {
                    uint64_t seen_gen = 0;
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

                void run_parallel(int W, char* buf, uint64_t r_beg, uint64_t f_end,
                                  uint64_t mid_beg, uint64_t r_end_aligned) {
                    constexpr uint64_t kWorkUnitBytes = 16ULL << 20;
                    const uint64_t first_aligned = std::min<uint64_t>(
                        r_end_aligned,
                        ((mid_beg + kWorkUnitBytes - 1ULL) / kWorkUnitBytes) * kWorkUnitBytes);
                    const uint64_t rem = (r_end_aligned > first_aligned) ? (r_end_aligned - first_aligned) : 0ULL;
                    const uint64_t tail_tasks = (rem + kWorkUnitBytes - 1ULL) / kWorkUnitBytes;
                    const uint64_t total_tasks = 1ULL + tail_tasks;

                    const int eff_W = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(W), total_tasks));
                    if (eff_W <= 1) {
                        job_buf = buf;
                        job_r_beg = r_beg;
                        job_f_end = f_end;
                        read_slice(mid_beg, r_end_aligned);
                        return;
                    }

                    ensure_workers(eff_W);
                    std::fill(job_errs.begin(), job_errs.end(), nullptr);
                    {
                        std::lock_guard<std::mutex> lock(mu);
                        job_buf = buf;
                        job_r_beg = r_beg;
                        job_f_end = f_end;
                        job_mid_beg = mid_beg;
                        job_first_aligned = first_aligned;
                        job_r_end_aligned = r_end_aligned;
                        job_num_tasks = total_tasks;
                        job_next_task.store(0ULL, std::memory_order_relaxed);
                        active = num_workers - 1;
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
            };
            DirectPool direct_pool(direct_fd_, path_, st);
#endif
            for (size_t idx = 0; idx < chunks_.size() && !st.stop_requested(); ++idx) {
                const int slot = static_cast<int>(idx & 1u);
                {
                    std::unique_lock<std::mutex> lock(mu_);
                    free_cv_.wait(lock, st, [&]() { return !slot_busy_[static_cast<size_t>(slot)]; });
                    if (st.stop_requested()) return;
                    slot_busy_[static_cast<size_t>(slot)] = true;
                }
                const auto [off, nbytes] = chunks_[idx];
                size_t data_off = 0;
                bool read_done = false;
#if defined(__linux__) && defined(O_DIRECT)
                if (direct_fd_ >= 0 && nbytes > 0) {
                    constexpr size_t kDioAlign       = 4096ULL;
                    constexpr size_t kMinDirectBytes = 32ULL << 20;

                    const uint64_t file_off = static_cast<uint64_t>(off);
                    const uint64_t R_beg = file_off & ~static_cast<uint64_t>(kDioAlign - 1ULL);
                    const size_t lead_skip = static_cast<size_t>(file_off - R_beg);
                    const uint64_t F_end = file_off + static_cast<uint64_t>(nbytes);
                    const uint64_t R_end_aligned =
                        (F_end + static_cast<uint64_t>(kDioAlign - 1ULL)) & ~static_cast<uint64_t>(kDioAlign - 1ULL);
                    const size_t read_len = static_cast<size_t>(R_end_aligned - R_beg);
                    if (slots_[static_cast<size_t>(slot)].size() < read_len) {
                        slots_[static_cast<size_t>(slot)].resize(read_len);
                    }
                    char* const buf = slots_[static_cast<size_t>(slot)].data();

                    uint64_t mid_beg = R_beg;
                    bool ok_direct = true;
                    if (!direct_probed_) {
                        ssize_t probe_r = -1;
                        do {
                            probe_r = ::pread(direct_fd_, buf, kDioAlign, static_cast<off_t>(R_beg));
                        } while (probe_r < 0 && errno == EINTR);
                        if (probe_r < 0) {
                            if (errno == EINVAL || errno == EOPNOTSUPP || errno == EPERM) {
                                direct_active_.store(false, std::memory_order_relaxed);
                                ::close(direct_fd_);
                                direct_fd_ = -1;
                                direct_pool.direct_fd = -1;
                                ok_direct = false;
                            } else {
                                throw std::runtime_error("pread(O_DIRECT) probe failed on [" + path_ + "]: " + std::string(std::strerror(errno)));
                            }
                        } else if (probe_r == 0) {
                            throw std::runtime_error("unexpected EOF reading [" + path_ + "].");
                        } else {
                            mid_beg = R_beg + static_cast<uint64_t>(probe_r);
                            if (static_cast<size_t>(probe_r) != kDioAlign && mid_beg < F_end) {
                                direct_active_.store(false, std::memory_order_relaxed);
                                ::close(direct_fd_);
                                direct_fd_ = -1;
                                direct_pool.direct_fd = -1;
                                ok_direct = false;
                            } else {
                                direct_probed_ = true;
                            }
                        }
                    }

                    if (ok_direct) {
                        const uint64_t mid_bytes = (R_end_aligned > mid_beg) ? (R_end_aligned - mid_beg) : 0ULL;
                        if (mid_bytes > 0 && mid_beg < F_end) {
                            const int W = (mid_bytes >= kMinDirectBytes) ? std::clamp(direct_threads_, 1, 32) : 1;
                            direct_pool.run_parallel(W, buf, R_beg, F_end, mid_beg, R_end_aligned);
                        }
                        data_off = lead_skip;
                        read_done = true;
                    }
                }
#endif
                if (!read_done) {
                    if (nbytes > slots_[static_cast<size_t>(slot)].size()) {
                        slots_[static_cast<size_t>(slot)].resize(nbytes);
                    }
                    if (nbytes > 0) {
                        read_exact_at_throwing(fd_, slots_[static_cast<size_t>(slot)].data(), nbytes, off, path_);
                    }
                }
                {
                    std::lock_guard<std::mutex> lock(mu_);
                    slot_data_off_[static_cast<size_t>(slot)] = data_off;
                    slot_len_[static_cast<size_t>(slot)] = nbytes;
                    ring_[static_cast<size_t>(ring_tail_)] = slot;
                    ring_tail_ = (ring_tail_ + 1) & 1;
                    ++ring_count_;
                }
                ready_cv_.notify_one();
            }
            {
                std::lock_guard<std::mutex> lock(mu_);
                eof_ = true;
            }
            ready_cv_.notify_all();
        } catch (...) {
            {
                std::lock_guard<std::mutex> lock(mu_);
                io_error_ = std::current_exception();
                failed_ = true;
            }
            ready_cv_.notify_all();
        }
    }

    int fd_ = -1;
    int direct_fd_ = -1;
    std::string path_;
    bool owns_fd_ = false;
    int requested_read_threads_ = 0;
    int direct_threads_ = 1;
    std::atomic<bool> direct_active_{false};
    bool direct_probed_ = false;
    std::vector<std::pair<off_t, size_t>> chunks_;

    std::array<HugeAlignedBuffer<char, 4096>, 2> slots_;
    std::array<bool, 2> slot_busy_{false, false};
    std::array<size_t, 2> slot_data_off_{0, 0};
    std::array<size_t, 2> slot_len_{0, 0};
    std::array<int, 2> ring_{0, 0};
    int ring_head_ = 0;
    int ring_tail_ = 0;
    int ring_count_ = 0;
    int held_slot_ = -1;

    bool eof_ = false;
    bool failed_ = false;
    bool stopped_ = false;
    std::exception_ptr io_error_;

    std::mutex mu_;
    std::condition_variable_any ready_cv_;
    std::condition_variable_any free_cv_;
    std::jthread reader_;
};

} // namespace gcta_io
