/*
   GCTA: a tool for Genome-wide Complex Trait Analysis

   Mocks the same memory allocation api cross platform

   Developed by Zhili Zheng<zhilizheng@outlook.com>

   This file is distributed in the hope that it will be useful,
   but WITHOUT ANY WARRANTY; without even the implied warranty of
   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
   GNU General Public License for more details.

   A copy of the GNU General Public License is attached along with this program.
   If not, see <http://www.gnu.org/licenses/>.
*/

#ifndef GCTA2_MEM_HPP
#define GCTA2_MEM_HPP

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>
#ifdef __linux__
#include <charconv>
#include <cstdlib>
#include <fstream>
#include <string>
#include <string_view>
#include <sys/mman.h>
#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif
#endif

// ---------------------------------------------------------------------------
// AlignedAllocator<T, Align>
//
// Standard C++17/20 over-aligned allocator backed by ::operator new/delete
// with std::align_val_t. Guarantees Align-byte alignment for std::vector
// buffers passed to plink2/SIMD/BLAS code and hits jemalloc/amdalloc's
// sized+aligned fast path on deallocation.
// ---------------------------------------------------------------------------
template <typename T, std::size_t Align = 64>
struct AlignedAllocator {
    static_assert(Align >= alignof(T) && std::has_single_bit(Align),
                  "Alignment must be a power of two >= alignof(T)");

    using value_type = T;
    using is_always_equal = std::true_type;

    AlignedAllocator() noexcept = default;
    template <typename U>
    AlignedAllocator(const AlignedAllocator<U, Align>&) noexcept {}

    [[nodiscard]] T* allocate(std::size_t n) {
        if (n == 0) return nullptr;
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::bad_array_new_length();
        }
        return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t{Align}));
    }

    void deallocate(T* p, std::size_t n) noexcept {
        if (!p) return;
#if defined(__cpp_sized_deallocation)
        ::operator delete(p, n * sizeof(T), std::align_val_t{Align});
#else
        (void)n;
        ::operator delete(p, std::align_val_t{Align});
#endif
    }

    template <typename U>
    struct rebind {
        using other = AlignedAllocator<U, Align>;
    };
};

template <typename T, typename U, std::size_t A>
constexpr bool operator==(const AlignedAllocator<T, A>&, const AlignedAllocator<U, A>&) noexcept {
    return true;
}

template <typename T, typename U, std::size_t A>
constexpr bool operator!=(const AlignedAllocator<T, A>&, const AlignedAllocator<U, A>&) noexcept {
    return false;
}

// ---------------------------------------------------------------------------
// AlignedUniquePtr<T, Align> / make_aligned_uninitialized<T, Align>
//
// RAII owner for large uninitialized SIMD/cache-line-aligned buffers.
// Backed by ::operator new(std::align_val_t) so jemalloc/amdalloc's aligned
// fast path applies cleanly.
// Does NOT zero-fill or touch allocated pages, preserving OS lazy demand
// paging (critical for triangular/tiled GRM buffers where the upper triangle
// must stay un-faulted in physical RAM).
// ---------------------------------------------------------------------------
template <typename T, std::size_t Align = 64>
struct AlignedDeleter {
    static_assert(Align >= alignof(T) && std::has_single_bit(Align),
                  "Alignment must be a power of two >= alignof(T)");
    static_assert(std::is_trivially_destructible_v<T>,
                  "AlignedDeleter requires trivially destructible T");

    void operator()(T* p) const noexcept {
        if (p) {
            ::operator delete(p, std::align_val_t{Align});
        }
    }
};

template <typename T, std::size_t Align = 64>
using AlignedUniquePtr = std::unique_ptr<T[], AlignedDeleter<T, Align>>;

template <typename T, std::size_t Align = 64>
[[nodiscard]] AlignedUniquePtr<T, Align> make_aligned_uninitialized(std::size_t count) noexcept {
    static_assert(std::is_trivially_default_constructible_v<T> &&
                  std::is_trivially_destructible_v<T>,
                  "make_aligned_uninitialized requires trivial T");
    if (count == 0) return nullptr;
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) return nullptr;
    void* p = ::operator new(count * sizeof(T), std::align_val_t{Align}, std::nothrow);
    return AlignedUniquePtr<T, Align>{static_cast<T*>(p)};
}

// ---------------------------------------------------------------------------
// HugeAlignedBuffer<T, MinAlign> / make_huge_aligned_uninitialized<T, MinAlign>
//
// Move-only RAII uninitialized buffer backed by direct 2 MiB-aligned
// anonymous mmap + MADV_HUGEPAGE on Linux for allocations >= 16 MiB (decoupled
// from jemalloc thp:never so multi-GB arrays get 2 MiB TLB pages and cleanly
// munmap on release), falling back to MinAlign-aligned ::operator new for
// smaller allocations or non-Linux hosts.
// ---------------------------------------------------------------------------
template <typename T, std::size_t MinAlign = 64>
class HugeAlignedBuffer;

template <typename T, std::size_t MinAlign = 64>
[[nodiscard]] inline HugeAlignedBuffer<T, MinAlign> make_huge_aligned_uninitialized(std::size_t count) noexcept;

template <typename T, std::size_t MinAlign>
class HugeAlignedBuffer {
    static_assert(std::is_trivially_default_constructible_v<T> &&
                  std::is_trivially_destructible_v<T>,
                  "HugeAlignedBuffer requires trivial T");
    static_assert(MinAlign >= alignof(T) && std::has_single_bit(MinAlign),
                  "MinAlign must be a power of two >= alignof(T)");
public:
    static constexpr std::size_t kHugeAlignThreshold = 16ULL << 20;
    static constexpr std::size_t kHugeAlign          = 2ULL << 20;
    static constexpr std::size_t kMinAlign           = MinAlign;

    HugeAlignedBuffer() noexcept = default;
    ~HugeAlignedBuffer() { reset(); }

    HugeAlignedBuffer(const HugeAlignedBuffer&) = delete;
    HugeAlignedBuffer& operator=(const HugeAlignedBuffer&) = delete;

    HugeAlignedBuffer(HugeAlignedBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)),
          size_(std::exchange(other.size_, 0)),
          capacity_(std::exchange(other.capacity_, 0)),
          mmap_bytes_(std::exchange(other.mmap_bytes_, 0)),
          is_mmap_(std::exchange(other.is_mmap_, false)) {}

    HugeAlignedBuffer& operator=(HugeAlignedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = std::exchange(other.ptr_, nullptr);
            size_ = std::exchange(other.size_, 0);
            capacity_ = std::exchange(other.capacity_, 0);
            mmap_bytes_ = std::exchange(other.mmap_bytes_, 0);
            is_mmap_ = std::exchange(other.is_mmap_, false);
        }
        return *this;
    }

    [[nodiscard]] T* get() const noexcept { return ptr_; }
    [[nodiscard]] T* data() const noexcept { return ptr_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }

    T& operator[](std::size_t i) noexcept { return ptr_[i]; }
    const T& operator[](std::size_t i) const noexcept { return ptr_[i]; }

    void resize(std::size_t n) {
        if (n <= capacity_) {
            size_ = n;
            return;
        }
        // Release old allocation first to avoid transient 2x peak RSS.
        reset();
        HugeAlignedBuffer<T, MinAlign> fresh = make_huge_aligned_uninitialized<T, MinAlign>(n);
        if (!fresh) {
            throw std::bad_alloc();
        }
        *this = std::move(fresh);
    }

    void reset() noexcept {
        if (ptr_) {
#ifdef __linux__
            if (is_mmap_) {
                (void)::munmap(static_cast<void*>(ptr_), mmap_bytes_);
            } else {
#if defined(__cpp_sized_deallocation)
                ::operator delete(ptr_, capacity_ * sizeof(T), std::align_val_t{kMinAlign});
#else
                ::operator delete(ptr_, std::align_val_t{kMinAlign});
#endif
            }
#else
#if defined(__cpp_sized_deallocation)
            ::operator delete(ptr_, capacity_ * sizeof(T), std::align_val_t{kMinAlign});
#else
            ::operator delete(ptr_, std::align_val_t{kMinAlign});
#endif
#endif
            ptr_ = nullptr;
        }
        size_ = 0;
        capacity_ = 0;
        mmap_bytes_ = 0;
        is_mmap_ = false;
    }

    template <typename U, std::size_t A>
    friend HugeAlignedBuffer<U, A> make_huge_aligned_uninitialized(std::size_t count) noexcept;

private:
    T* ptr_ = nullptr;
    std::size_t size_ = 0;
    std::size_t capacity_ = 0;
    std::size_t mmap_bytes_ = 0;
    bool is_mmap_ = false;
};

template <typename T, std::size_t MinAlign>
[[nodiscard]] inline HugeAlignedBuffer<T, MinAlign> make_huge_aligned_uninitialized(std::size_t count) noexcept {
    static_assert(std::is_trivially_default_constructible_v<T> &&
                  std::is_trivially_destructible_v<T>,
                  "make_huge_aligned_uninitialized requires trivial T");
    static_assert(MinAlign >= alignof(T) && std::has_single_bit(MinAlign),
                  "MinAlign must be a power of two >= alignof(T)");
    HugeAlignedBuffer<T, MinAlign> out;
    if (count == 0) return out;
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) return out;

    const std::size_t bytes = count * sizeof(T);
    void* p = nullptr;
    std::size_t mapped_bytes = 0;
    bool mapped = false;
#ifdef __linux__
    if (bytes >= HugeAlignedBuffer<T, MinAlign>::kHugeAlignThreshold &&
        bytes <= std::numeric_limits<std::size_t>::max() - 4095ULL - HugeAlignedBuffer<T, MinAlign>::kHugeAlign) {
        const std::size_t aligned_bytes = (bytes + 4095ULL) & ~4095ULL;
        void* const raw = ::mmap(
            nullptr, aligned_bytes + HugeAlignedBuffer<T, MinAlign>::kHugeAlign, PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw != MAP_FAILED) {
            const std::uintptr_t raw_addr = reinterpret_cast<std::uintptr_t>(raw);
            const std::uintptr_t aligned_addr =
                (raw_addr + (HugeAlignedBuffer<T, MinAlign>::kHugeAlign - 1ULL)) &
                ~(HugeAlignedBuffer<T, MinAlign>::kHugeAlign - 1ULL);
            const std::size_t lead = static_cast<std::size_t>(aligned_addr - raw_addr);
            const std::size_t tail = HugeAlignedBuffer<T, MinAlign>::kHugeAlign - lead;
            if (lead > 0) (void)::munmap(raw, lead);
            if (tail > 0) (void)::munmap(reinterpret_cast<void*>(aligned_addr + aligned_bytes), tail);
            p = reinterpret_cast<void*>(aligned_addr);
            mapped_bytes = aligned_bytes;
            mapped = true;
#ifdef MADV_HUGEPAGE
            (void)::madvise(p, aligned_bytes, MADV_HUGEPAGE);
#endif
        }
    }
#endif
    if (!p) {
        p = ::operator new(bytes, std::align_val_t{MinAlign}, std::nothrow);
    }
    if (!p) return out;
    out.ptr_ = static_cast<T*>(p);
    out.size_ = count;
    out.capacity_ = count;
    out.mmap_bytes_ = mapped_bytes;
    out.is_mmap_ = mapped;
    return out;
}

// ---------------------------------------------------------------------------
// AlignedRawBuffer<T, Align>
//
// Lightweight RAII uninitialized aligned buffer with std::vector-like
// .data()/.size()/.resize() plus .reset(). Never zero-fills on resize
// (eliminating serial Core-0 page faults on multi-GB I/O or scratch buffers).
// Call .reset() to release the heap allocation (capacity() == 0), or
// .resize(0) to keep capacity for reuse. Note: growing beyond capacity()
// reallocates uninitialized storage and does NOT preserve previous contents.
// ---------------------------------------------------------------------------
template <typename T, std::size_t Align = 64>
class AlignedRawBuffer {
    static_assert(Align >= alignof(T) && std::has_single_bit(Align),
                  "Alignment must be a power of two >= alignof(T)");
    static_assert(std::is_trivially_default_constructible_v<T> &&
                  std::is_trivially_destructible_v<T>,
                  "AlignedRawBuffer requires trivial T");

public:
    using value_type = T;

    AlignedRawBuffer() noexcept = default;
    explicit AlignedRawBuffer(std::size_t count) {
        resize(count);
    }

    AlignedRawBuffer(const AlignedRawBuffer&) = delete;
    AlignedRawBuffer& operator=(const AlignedRawBuffer&) = delete;

    AlignedRawBuffer(AlignedRawBuffer&& other) noexcept
        : ptr_(std::move(other.ptr_)),
          size_(std::exchange(other.size_, 0)),
          capacity_(std::exchange(other.capacity_, 0)) {}

    AlignedRawBuffer& operator=(AlignedRawBuffer&& other) noexcept {
        if (this != &other) {
            ptr_ = std::move(other.ptr_);
            size_ = std::exchange(other.size_, 0);
            capacity_ = std::exchange(other.capacity_, 0);
        }
        return *this;
    }

    ~AlignedRawBuffer() = default;

    [[nodiscard]] T* data() noexcept { return ptr_.get(); }
    [[nodiscard]] const T* data() const noexcept { return ptr_.get(); }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

    T& operator[](std::size_t i) noexcept { return ptr_[i]; }
    const T& operator[](std::size_t i) const noexcept { return ptr_[i]; }

    T* begin() noexcept { return ptr_.get(); }
    const T* begin() const noexcept { return ptr_.get(); }
    T* end() noexcept { return ptr_.get() + size_; }
    const T* end() const noexcept { return ptr_.get() + size_; }

    void resize(std::size_t n) {
        if (n <= capacity_) {
            size_ = n;
            return;
        }
        // Release old allocation first to avoid transient 2x peak RSS.
        ptr_.reset();
        size_ = 0;
        capacity_ = 0;

        AlignedUniquePtr<T, Align> fresh = make_aligned_uninitialized<T, Align>(n);
        if (!fresh) {
            throw std::bad_alloc();
        }
        ptr_ = std::move(fresh);
        size_ = n;
        capacity_ = n;
    }

    void reset() noexcept {
        ptr_.reset();
        size_ = 0;
        capacity_ = 0;
    }

private:
    AlignedUniquePtr<T, Align> ptr_;
    std::size_t size_ = 0;
    std::size_t capacity_ = 0;
};

inline std::atomic<bool>& gcta_gpu_io_offload_flag() noexcept {
    static std::atomic<bool> active{false};
    return active;
}

inline void set_gpu_io_offload_active(bool v) noexcept {
    gcta_gpu_io_offload_flag().store(v, std::memory_order_relaxed);
}

inline bool is_gpu_io_offload_active() noexcept {
    return gcta_gpu_io_offload_flag().load(std::memory_order_relaxed);
}

// CPU-only runs keep conservative reader concurrency (hw/12 -> 2 threads on 24 cores,
// 16 on 192 cores); active GPU runs scale readers up to 2/3 of cores (16 on 24 cores).
inline int auto_direct_io_threads(int hw_threads) noexcept {
    const int hw = std::max(1, hw_threads);
    return is_gpu_io_offload_active()
        ? std::clamp((hw * 2) / 3, 1, 16)
        : std::clamp(hw / 12, 1, 16);
}

// Conservative estimate of remaining usable memory headroom in bytes on Linux
// (minimum across /proc/meminfo MemAvailable, cgroup v2/v1 limits, and Slurm
// node/CPU limits minus current VmRSS). Returns 0 if unknown or non-Linux.
#ifdef __linux__
namespace gcta_mem_detail {

inline bool parse_uint64_trimmed(std::string_view sv, uint64_t& out) noexcept
{
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    if (sv.empty()) return false;
    const char* const beg = sv.data();
    const char* const end = beg + sv.size();
    uint64_t val = 0;
    const auto [ptr, ec] = std::from_chars(beg, end, val, 10);
    if (ec != std::errc{} || ptr != end) return false;
    out = val;
    return true;
}

inline bool read_uint64_file(const std::string& path, uint64_t& out)
{
    std::ifstream in(path);
    if (!in) return false;
    std::string content;
    if (!std::getline(in, content)) return false;
    return parse_uint64_trimmed(content, out);
}

inline bool read_proc_kb_line(const char* path, std::string_view key, uint64_t& bytes_out)
{
    std::ifstream in(path);
    if (!in) return false;
    std::string line;
    while (std::getline(in, line)) {
        if (line.size() <= key.size() || std::string_view(line).substr(0, key.size()) != key) continue;
        std::string_view rest = std::string_view(line).substr(key.size());
        while (!rest.empty() && (rest.front() == ' ' || rest.front() == '\t')) rest.remove_prefix(1);
        const char* const beg = rest.data();
        const char* const end = beg + rest.size();
        uint64_t kb = 0;
        const auto [ptr, ec] = std::from_chars(beg, end, kb, 10);
        if (ec == std::errc{} && ptr != beg) {
            if (kb > (std::numeric_limits<uint64_t>::max() >> 10)) return false;
            bytes_out = kb << 10;
            return true;
        }
        return false;
    }
    return false;
}

inline bool read_env_uint64(const char* name, uint64_t& val) noexcept
{
    const char* const raw = std::getenv(name);
    if (raw == nullptr) return false;
    return parse_uint64_trimmed(raw, val);
}

} // namespace gcta_mem_detail
#endif

inline uint64_t detect_available_memory_bytes()
{
#if defined(__linux__)
    bool has_bound = false;
    uint64_t min_avail = std::numeric_limits<uint64_t>::max();
    auto tighten = [&](uint64_t headroom) noexcept {
        has_bound = true;
        min_avail = std::min(min_avail, headroom);
    };

    if (uint64_t mem_avail = 0;
        gcta_mem_detail::read_proc_kb_line("/proc/meminfo", "MemAvailable:", mem_avail)) {
        tighten(mem_avail);
    }

    bool found_cg_v2 = false;
    {
        std::ifstream cg_in("/proc/self/cgroup");
        std::string line;
        while (std::getline(cg_in, line)) {
            if (line.size() < 3 || line[0] != '0' || line[1] != ':' || line[2] != ':') continue;
            std::string rel = line.substr(3);
            while (!rel.empty() && (rel.back() == '\r' || rel.back() == '\n')) rel.pop_back();
            std::string dir = (rel.empty() || rel == "/")
                ? std::string("/sys/fs/cgroup")
                : (std::string("/sys/fs/cgroup") + rel);
            for (;;) {
                uint64_t max_b = 0;
                uint64_t cur_b = 0;
                if (gcta_mem_detail::read_uint64_file(dir + "/memory.max", max_b) &&
                    gcta_mem_detail::read_uint64_file(dir + "/memory.current", cur_b) &&
                    max_b > 0) {
                    found_cg_v2 = true;
                    tighten(max_b > cur_b ? (max_b - cur_b) : 0ULL);
                }
                if (dir == "/sys/fs/cgroup") break;
                const size_t slash = dir.rfind('/');
                if (slash == std::string::npos || slash < 13) break;
                dir.resize(slash);
            }
            break;
        }
    }
    if (!found_cg_v2) {
        uint64_t lim_b = 0;
        uint64_t cur_b = 0;
        if (gcta_mem_detail::read_uint64_file("/sys/fs/cgroup/memory/memory.limit_in_bytes", lim_b) &&
            gcta_mem_detail::read_uint64_file("/sys/fs/cgroup/memory/memory.usage_in_bytes", cur_b) &&
            lim_b > 0 && lim_b < (1ULL << 60)) {
            tighten(lim_b > cur_b ? (lim_b - cur_b) : 0ULL);
        }
    }

    uint64_t slurm_mib = 0;
    if (!gcta_mem_detail::read_env_uint64("SLURM_MEM_PER_NODE", slurm_mib)) {
        uint64_t mem_per_cpu = 0;
        uint64_t cpus = 0;
        if (gcta_mem_detail::read_env_uint64("SLURM_MEM_PER_CPU", mem_per_cpu) &&
            (gcta_mem_detail::read_env_uint64("SLURM_CPUS_ON_NODE", cpus) ||
             gcta_mem_detail::read_env_uint64("SLURM_CPUS_PER_TASK", cpus)) &&
            mem_per_cpu > 0 && cpus > 0 &&
            mem_per_cpu <= (std::numeric_limits<uint64_t>::max() / cpus)) {
            slurm_mib = mem_per_cpu * cpus;
        }
    }
    if (slurm_mib > 0 && slurm_mib <= (std::numeric_limits<uint64_t>::max() >> 20)) {
        const uint64_t slurm_bytes = slurm_mib << 20;
        uint64_t rss_bytes = 0;
        gcta_mem_detail::read_proc_kb_line("/proc/self/status", "VmRSS:", rss_bytes);
        tighten(slurm_bytes > rss_bytes ? (slurm_bytes - rss_bytes) : 0ULL);
    }

    return has_bound ? min_avail : 0ULL;
#else
    return 0ULL;
#endif
}

// These functions are only for test purpose, don't forget to remove calls
int getVMemKB();
int getMemKB();

int getVMPeakKB();
int getMemPeakKB();

#endif //GCTA2_MEM_HPP


