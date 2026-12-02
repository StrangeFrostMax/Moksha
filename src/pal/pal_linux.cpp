#if defined(__linux__) && (!defined(__ANDROID__) || defined(MOKSHA_INCLUDE_LINUX_SUBSTRATE))

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "src/pal/pal.h"
#include "src/core/types.h"

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <linux/futex.h>
#include <new>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#if !defined(SYS_futex) && defined(__NR_futex)
#define SYS_futex __NR_futex
#endif

#if __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#ifndef IORING_FEAT_SINGLE_MMAP
#define IORING_FEAT_SINGLE_MMAP (1U << 0)
#endif
#define MOKSHA_HAS_LINUX_URING_HDR 1
#else
#define MOKSHA_HAS_LINUX_URING_HDR 0
#endif

namespace moksha::pal {

void* vm_alloc(size_t size_bytes) {
    if (size_bytes == 0) return nullptr;
    const size_t aligned = align_up(size_bytes, kSectorSize);
    void* p = mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return nullptr;
#ifdef MADV_HUGEPAGE
    if (aligned >= (2ULL << 20)) {
        (void)madvise(p, aligned, MADV_HUGEPAGE);
    }
#endif
#if defined(PR_SET_VMA) && defined(PR_SET_VMA_ANON_NAME)
    (void)prctl(PR_SET_VMA, PR_SET_VMA_ANON_NAME, reinterpret_cast<unsigned long>(p),
                static_cast<unsigned long>(aligned), reinterpret_cast<unsigned long>("moksha_arena"));
#endif
    return p;
}

void vm_free(void* ptr, size_t size_bytes) {
    if (!ptr || size_bytes == 0) return;
    const size_t aligned = align_up(size_bytes, kSectorSize);
    (void)munmap(ptr, aligned);
}

size_t vm_discard(void* ptr, size_t size_bytes) {
    if (!ptr || size_bytes < kSectorSize) return 0;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t page_start = align_up_u64(addr, kSectorSize);
    const uintptr_t end = addr + size_bytes;
    if (end < page_start + kSectorSize) return 0;
    const size_t discard_len = ((end - page_start) / kSectorSize) * kSectorSize;
    if (madvise(reinterpret_cast<void*>(page_start), discard_len, MADV_DONTNEED) == 0) {
        return discard_len;
    }
    return 0;
}

void vm_prefetch_willneed(const void* ptr, size_t size_bytes) {
    if (!ptr || size_bytes == 0) return;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t page_start = addr & ~(static_cast<uintptr_t>(kSectorSize - 1));
    const size_t span = (addr - page_start) + size_bytes;
    (void)madvise(reinterpret_cast<void*>(page_start), span, MADV_WILLNEED);
}

bool file_open(const char* path, bool enable_mmap, bool try_direct_io, FileHandle* out_fh) {
    if (!path || !out_fh) return false;
    *out_fh = FileHandle{-1, -1, nullptr, 0, false};

    int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;

    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        return false;
    }
    out_fh->os_fd     = fd;
    out_fh->file_size = static_cast<uint64_t>(st.st_size);
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);

    if (enable_mmap) {
        void* base = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
        if (base != MAP_FAILED) {
            out_fh->mapped_base = base;
        }
    }

    if (try_direct_io) {
#ifdef O_DIRECT
        int dfd = ::open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (dfd >= 0) {
            out_fh->os_direct_fd     = dfd;
            out_fh->direct_io_active = true;
        }
#endif
    }
    return true;
}

bool file_enable_mmap(FileHandle* fh) {
    if (!fh || fh->os_fd < 0 || fh->file_size == 0) return false;
    if (fh->mapped_base) return true;
    void* base = ::mmap(nullptr, static_cast<size_t>(fh->file_size), PROT_READ, MAP_SHARED,
                        static_cast<int>(fh->os_fd), 0);
    if (base == MAP_FAILED) return false;
    fh->mapped_base = base;
    return true;
}

void file_drop_cache(const FileHandle* fh, uint64_t offset, size_t len) {
    if (!fh || fh->os_fd < 0 || len == 0 || fh->mapped_base != nullptr) return;
#if defined(POSIX_FADV_DONTNEED) && (!defined(__ANDROID__) || __ANDROID_API__ >= 21)
    const uint64_t page_off = offset & ~uint64_t(kSectorSize - 1);
    const uint64_t end_off  = offset + len;
    if (end_off <= page_off) return;
    const size_t page_len = static_cast<size_t>((end_off - page_off) & ~uint64_t(kSectorSize - 1));
    if (page_len > 0) {
        (void)posix_fadvise(static_cast<int>(fh->os_fd), static_cast<off_t>(page_off),
                            static_cast<off_t>(page_len), POSIX_FADV_DONTNEED);
    }
#else
    (void)offset;
#endif
}

void file_close(FileHandle* fh) {
    if (!fh) return;
    if (fh->mapped_base && fh->file_size > 0) {
        ::munmap(fh->mapped_base, static_cast<size_t>(fh->file_size));
        fh->mapped_base = nullptr;
    }
    if (fh->os_direct_fd >= 0) {
        ::close(static_cast<int>(fh->os_direct_fd));
        fh->os_direct_fd = -1;
    }
    if (fh->os_fd >= 0) {
        ::close(static_cast<int>(fh->os_fd));
        fh->os_fd = -1;
    }
    fh->file_size        = 0;
    fh->direct_io_active = false;
}

bool file_pread_sync(const FileHandle* fh, void* dst, size_t len, uint64_t offset, bool use_direct) {
    if (!fh || fh->os_fd < 0 || !dst) return false;
    if (len == 0) return true;
    if (offset > fh->file_size || len > fh->file_size - offset) return false;

    const bool aligned_for_direct =
        use_direct && fh->direct_io_active &&
        ((reinterpret_cast<uintptr_t>(dst) & (kSectorSize - 1)) == 0) &&
        ((offset & (kSectorSize - 1)) == 0) &&
        ((len & (kSectorSize - 1)) == 0);

    const int fd = aligned_for_direct ? static_cast<int>(fh->os_direct_fd) : static_cast<int>(fh->os_fd);
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t remaining = len;
    uint64_t cur_off = offset;

    while (remaining > 0) {
        ssize_t got = ::pread(fd, out, remaining, static_cast<off_t>(cur_off));
        if (got < 0) {
            if (errno == EINTR) continue;
            if (fd == fh->os_direct_fd) {
                // Seamless fallback to buffered fd if filesystem rejects O_DIRECT
                ssize_t got2 = ::pread(static_cast<int>(fh->os_fd), out, remaining, static_cast<off_t>(cur_off));
                if (got2 <= 0) return false;
                got = got2;
            } else {
                return false;
            }
        }
        if (got == 0) {
            return false; // Unexpected short read / truncated file — never fabricate zeroed weights!
        }
        out += got;
        cur_off += static_cast<uint64_t>(got);
        remaining -= static_cast<size_t>(got);
    }
    return true;
}

// ============================================================================
// AsyncIoQueue: Raw Linux io_uring Syscall Ring + Lock-Protected Worker Fallback
// ============================================================================
struct AsyncIoQueue {
    const FileHandle* fh            = nullptr;
    uint32_t          qdepth        = 32;
    uint32_t          in_flight     = 0;
    bool              use_uring     = false;

#if MOKSHA_HAS_LINUX_URING_HDR && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
    int               ring_fd       = -1;
    void*             sq_ring_ptr   = nullptr;
    size_t            sq_ring_sz    = 0;
    void*             cq_ring_ptr   = nullptr;
    size_t            cq_ring_sz    = 0;
    io_uring_sqe*     sqes          = nullptr;
    size_t            sqes_sz       = 0;

    uint32_t*         sq_head       = nullptr;
    uint32_t*         sq_tail       = nullptr;
    uint32_t*         sq_ring_mask  = nullptr;
    uint32_t*         sq_array      = nullptr;

    uint32_t*         cq_head       = nullptr;
    uint32_t*         cq_tail       = nullptr;
    uint32_t*         cq_ring_mask  = nullptr;
    io_uring_cqe*     cqes          = nullptr;
#endif
    bool              direct_disabled = false;
    std::atomic<bool> io_error{false};

    // Threaded pread fallback ring (used when container seccomp blocks io_uring)
    static constexpr uint32_t kMaxRing       = 256;
    static constexpr uint32_t kMaxUringSlots = 512;
    IoReadReq         uring_reqs[kMaxUringSlots]{};
    bool              uring_busy[kMaxUringSlots]{};
    uint32_t          uring_alloc_hint = 0;
    pthread_mutex_t   mtx           = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t    cv_work       = PTHREAD_COND_INITIALIZER;
    pthread_cond_t    cv_done       = PTHREAD_COND_INITIALIZER;
    pthread_t         workers[8]{};
    uint32_t          n_workers     = 0;
    bool              stop          = false;

    IoReadReq         req_ring[kMaxRing]{};
    uint32_t          req_head      = 0;
    uint32_t          req_tail      = 0;
    uint32_t          req_count     = 0;

    uint64_t          done_tags[kMaxRing]{};
    uint32_t          done_head     = 0;
    uint32_t          done_tail     = 0;
    uint32_t          done_count    = 0;
};

namespace {

void* io_worker_main(void* raw) {
    auto* q = static_cast<AsyncIoQueue*>(raw);
    for (;;) {
        pthread_mutex_lock(&q->mtx);
        while (!q->stop && q->req_count == 0) {
            pthread_cond_wait(&q->cv_work, &q->mtx);
        }
        if (q->stop && q->req_count == 0) {
            pthread_mutex_unlock(&q->mtx);
            return nullptr;
        }
        IoReadReq req = q->req_ring[q->req_head];
        q->req_head   = (q->req_head + 1) % AsyncIoQueue::kMaxRing;
        q->req_count--;
        pthread_mutex_unlock(&q->mtx);

        if (!file_pread_sync(q->fh, req.dst, req.len, req.offset, true)) {
            q->io_error.store(true, std::memory_order_relaxed);
        }

        pthread_mutex_lock(&q->mtx);
        q->done_tags[q->done_tail] = req.user_tag;
        q->done_tail               = (q->done_tail + 1) % AsyncIoQueue::kMaxRing;
        q->done_count++;
        pthread_cond_broadcast(&q->cv_done);
        pthread_mutex_unlock(&q->mtx);
    }
}

#if MOKSHA_HAS_LINUX_URING_HDR && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
bool try_init_uring(AsyncIoQueue* q, uint32_t entries) {
    io_uring_params p{};
    int rfd = static_cast<int>(syscall(__NR_io_uring_setup, entries, &p));
    if (rfd < 0) return false;

    size_t sq_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
    size_t cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
    if (p.features & IORING_FEAT_SINGLE_MMAP) {
        if (cq_sz > sq_sz) sq_sz = cq_sz;
        cq_sz = sq_sz;
    }

    void* sq_ptr = mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                        rfd, IORING_OFF_SQ_RING);
    if (sq_ptr == MAP_FAILED) {
        ::close(rfd);
        return false;
    }
    void* cq_ptr = sq_ptr;
    if (!(p.features & IORING_FEAT_SINGLE_MMAP)) {
        cq_ptr = mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                      rfd, IORING_OFF_CQ_RING);
        if (cq_ptr == MAP_FAILED) {
            munmap(sq_ptr, sq_sz);
            ::close(rfd);
            return false;
        }
    }

    size_t sqes_bytes = p.sq_entries * sizeof(io_uring_sqe);
    void* sqe_ptr = mmap(nullptr, sqes_bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                         rfd, IORING_OFF_SQES);
    if (sqe_ptr == MAP_FAILED) {
        if (cq_ptr != sq_ptr) munmap(cq_ptr, cq_sz);
        munmap(sq_ptr, sq_sz);
        ::close(rfd);
        return false;
    }

    q->ring_fd      = rfd;
    q->sq_ring_ptr  = sq_ptr;
    q->sq_ring_sz   = sq_sz;
    q->cq_ring_ptr  = (cq_ptr != sq_ptr) ? cq_ptr : nullptr;
    q->cq_ring_sz   = cq_sz;
    q->sqes         = static_cast<io_uring_sqe*>(sqe_ptr);
    q->sqes_sz      = sqes_bytes;

    auto* sb        = static_cast<uint8_t*>(sq_ptr);
    q->sq_head      = reinterpret_cast<uint32_t*>(sb + p.sq_off.head);
    q->sq_tail      = reinterpret_cast<uint32_t*>(sb + p.sq_off.tail);
    q->sq_ring_mask = reinterpret_cast<uint32_t*>(sb + p.sq_off.ring_mask);
    q->sq_array     = reinterpret_cast<uint32_t*>(sb + p.sq_off.array);

    auto* cb        = static_cast<uint8_t*>(cq_ptr);
    q->cq_head      = reinterpret_cast<uint32_t*>(cb + p.cq_off.head);
    q->cq_tail      = reinterpret_cast<uint32_t*>(cb + p.cq_off.tail);
    q->cq_ring_mask = reinterpret_cast<uint32_t*>(cb + p.cq_off.ring_mask);
    q->cqes         = reinterpret_cast<io_uring_cqe*>(cb + p.cq_off.cqes);
    q->use_uring    = true;
    return true;
}
#endif

} // namespace

AsyncIoQueue* io_queue_create(const FileHandle* fh, uint32_t queue_depth, uint32_t worker_threads) {
    if (!fh || fh->os_fd < 0) return nullptr;
    void* mem = vm_alloc(sizeof(AsyncIoQueue));
    if (!mem) return nullptr;
    auto* q = new (mem) AsyncIoQueue();
    q->fh     = fh;
    q->qdepth = (queue_depth < 8) ? 8 : ((queue_depth > 128) ? 128 : queue_depth);

#if MOKSHA_HAS_LINUX_URING_HDR && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
#if defined(__ANDROID__)
    // Android 12+ Zygote seccomp-bpf kills app UIDs (>= 10000) with SIGSYS on io_uring_setup
    // unless explicitly opted-in on non-sandboxed shell/root environments.
    const char* env_ur = std::getenv("MOKSHA_ANDROID_ENABLE_URING");
    const bool allow_uring = (::getuid() < 10000u) || (env_ur && std::strcmp(env_ur, "1") == 0);
#else
    const bool allow_uring = true;
#endif
    if (allow_uring && try_init_uring(q, q->qdepth * 2)) {
        return q;
    }
#endif

    if (worker_threads == 0) worker_threads = 2;
    if (worker_threads > 8) worker_threads = 8;
    for (uint32_t i = 0; i < worker_threads; ++i) {
        if (pthread_create(&q->workers[i], nullptr, &io_worker_main, q) == 0) {
            q->n_workers++;
        }
    }
    return q;
}

void io_queue_destroy(AsyncIoQueue* q) {
    if (!q) return;
    io_queue_WaitAll(q);

#if MOKSHA_HAS_LINUX_URING_HDR && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
    if (q->use_uring) {
        if (q->sqes) munmap(q->sqes, q->sqes_sz);
        if (q->cq_ring_ptr) munmap(q->cq_ring_ptr, q->cq_ring_sz);
        if (q->sq_ring_ptr) munmap(q->sq_ring_ptr, q->sq_ring_sz);
        if (q->ring_fd >= 0) ::close(q->ring_fd);
    }
#endif
    if (q->n_workers > 0) {
        pthread_mutex_lock(&q->mtx);
        q->stop = true;
        pthread_cond_broadcast(&q->cv_work);
        pthread_mutex_unlock(&q->mtx);
        for (uint32_t i = 0; i < q->n_workers; ++i) {
            pthread_join(q->workers[i], nullptr);
        }
    }
    pthread_mutex_destroy(&q->mtx);
    pthread_cond_destroy(&q->cv_work);
    pthread_cond_destroy(&q->cv_done);
    q->~AsyncIoQueue();
    vm_free(q, sizeof(AsyncIoQueue));
}

bool io_queue_submit(AsyncIoQueue* q, const IoReadReq* reqs, uint32_t n_reqs) {
    if (!q || !reqs) return false;
    if (n_reqs == 0) return true;

#if MOKSHA_HAS_LINUX_URING_HDR && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
    if (q->use_uring) {
        uint32_t submitted_total = 0;
        while (submitted_total < n_reqs) {
            uint32_t tail = __atomic_load_n(q->sq_tail, __ATOMIC_RELAXED);
            uint32_t head = __atomic_load_n(q->sq_head, __ATOMIC_ACQUIRE);
            const uint32_t mask = *q->sq_ring_mask;
            const uint32_t cap  = mask + 1;
            uint32_t batch = 0;

            bool no_free_slot = false;
            while (submitted_total < n_reqs && (tail - head) < cap) {
                uint32_t slot = AsyncIoQueue::kMaxUringSlots;
                for (uint32_t probe = 0; probe < AsyncIoQueue::kMaxUringSlots; ++probe) {
                    const uint32_t cand = (q->uring_alloc_hint + probe) & (AsyncIoQueue::kMaxUringSlots - 1);
                    if (!q->uring_busy[cand]) {
                        slot = cand;
                        q->uring_alloc_hint = (cand + 1) & (AsyncIoQueue::kMaxUringSlots - 1);
                        break;
                    }
                }
                if (slot >= AsyncIoQueue::kMaxUringSlots) {
                    no_free_slot = true;
                    break;
                }

                const IoReadReq& r = reqs[submitted_total++];
                const uint32_t idx = tail & mask;
                io_uring_sqe& sqe  = q->sqes[idx];
                std::memset(&sqe, 0, sizeof(sqe));

                const bool ok_direct =
                    q->fh->direct_io_active && !q->direct_disabled &&
                    ((reinterpret_cast<uintptr_t>(r.dst) & (kSectorSize - 1)) == 0) &&
                    ((r.offset & (kSectorSize - 1)) == 0) &&
                    ((r.len & (kSectorSize - 1)) == 0) &&
                    (r.offset + r.len <= q->fh->file_size);

                const size_t clamp_len =
                    (r.offset < q->fh->file_size)
                        ? ((r.offset + r.len <= q->fh->file_size)
                               ? r.len
                               : static_cast<size_t>(q->fh->file_size - r.offset))
                        : 0;
                if (clamp_len < r.len) {
                    std::memset(static_cast<uint8_t*>(r.dst) + clamp_len, 0, r.len - clamp_len);
                }

                q->uring_busy[slot] = true;
                q->uring_reqs[slot] = r;
                sqe.opcode    = 22; // IORING_OP_READ (Linux 5.6+)
                sqe.fd        = ok_direct ? static_cast<int>(q->fh->os_direct_fd)
                                          : static_cast<int>(q->fh->os_fd);
                sqe.off       = r.offset;
                sqe.addr      = reinterpret_cast<uint64_t>(r.dst);
                sqe.len       = static_cast<uint32_t>(clamp_len);
                sqe.user_data = static_cast<uint64_t>(slot);
                q->sq_array[idx] = idx;
                tail++;
                batch++;
            }

            __atomic_store_n(q->sq_tail, tail, __ATOMIC_RELEASE);
            if (batch > 0) {
                int ret;
                do {
                    ret = static_cast<int>(
                        syscall(__NR_io_uring_enter, q->ring_fd, batch, 0, 0, nullptr, 0));
                } while (ret < 0 && errno == EINTR);
                if (ret < 0) return false;
                q->in_flight += static_cast<uint32_t>(batch);
            } else if (no_free_slot) {
                return false;
            } else {
                ::sched_yield();
            }
        }
        return true;
    }
#endif

    pthread_mutex_lock(&q->mtx);
    for (uint32_t i = 0; i < n_reqs; ++i) {
        if ((q->req_count + q->done_count) >= AsyncIoQueue::kMaxRing) {
            pthread_mutex_unlock(&q->mtx);
            return false;
        }
        q->req_ring[q->req_tail] = reqs[i];
        q->req_tail              = (q->req_tail + 1) % AsyncIoQueue::kMaxRing;
        q->req_count++;
        q->in_flight++;
    }
    pthread_cond_broadcast(&q->cv_work);
    pthread_mutex_unlock(&q->mtx);
    return true;
}

uint32_t io_queue_reap(AsyncIoQueue* q, uint32_t min_complete, uint64_t* out_tags, uint32_t max_tags) {
    if (!q || q->in_flight == 0 || max_tags == 0) return 0;
    if (min_complete > q->in_flight) min_complete = q->in_flight;

#if MOKSHA_HAS_LINUX_URING_HDR && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
    if (q->use_uring) {
        uint32_t reaped = 0;
        const uint32_t mask = *q->cq_ring_mask;
        for (;;) {
            uint32_t head = __atomic_load_n(q->cq_head, __ATOMIC_RELAXED);
            uint32_t tail = __atomic_load_n(q->cq_tail, __ATOMIC_ACQUIRE);
            while (head != tail && reaped < max_tags) {
                const io_uring_cqe& cqe = q->cqes[head & mask];
                const uint32_t slot = static_cast<uint32_t>(cqe.user_data) & (AsyncIoQueue::kMaxUringSlots - 1);
                const IoReadReq req = q->uring_reqs[slot];
                q->uring_busy[slot] = false;
                const size_t clamp_len =
                    (req.offset < q->fh->file_size)
                        ? ((req.offset + req.len <= q->fh->file_size)
                               ? req.len
                               : static_cast<size_t>(q->fh->file_size - req.offset))
                        : 0;

                if (cqe.res < 0) {
                    if (cqe.res == -EINVAL) {
                        q->direct_disabled = true;
                    }
                    if (!file_pread_sync(q->fh, req.dst, req.len, req.offset, false)) {
                        q->io_error.store(true, std::memory_order_relaxed);
                    }
                } else if (static_cast<size_t>(cqe.res) < clamp_len) {
                    const size_t got = static_cast<size_t>(cqe.res);
                    if (!file_pread_sync(q->fh, static_cast<uint8_t*>(req.dst) + got,
                                         clamp_len - got, req.offset + got, false)) {
                        q->io_error.store(true, std::memory_order_relaxed);
                    }
                }

                if (out_tags) out_tags[reaped] = req.user_tag;
                reaped++;
                head++;
                q->in_flight--;
            }
            __atomic_store_n(q->cq_head, head, __ATOMIC_RELEASE);
            if (reaped >= min_complete || reaped >= max_tags || q->in_flight == 0) break;

            const uint32_t wait_nr = min_complete - reaped;
            int ret = static_cast<int>(
                syscall(__NR_io_uring_enter, q->ring_fd, 0, wait_nr, IORING_ENTER_GETEVENTS, nullptr, 0));
            if (ret < 0 && errno != EINTR) {
                q->io_error.store(true, std::memory_order_relaxed);
                // Rescue any orphaned in-flight SQEs via synchronous fallback so callers never spin forever
                for (uint32_t slot = 0; slot < AsyncIoQueue::kMaxUringSlots && reaped < max_tags; ++slot) {
                    if (!q->uring_busy[slot]) continue;
                    const IoReadReq req = q->uring_reqs[slot];
                    q->uring_busy[slot] = false;
                    (void)file_pread_sync(q->fh, req.dst, req.len, req.offset, false);
                    if (out_tags) out_tags[reaped] = req.user_tag;
                    reaped++;
                    if (q->in_flight > 0) q->in_flight--;
                }
                break;
            }
        }
        return reaped;
    }
#endif

    uint32_t reaped = 0;
    pthread_mutex_lock(&q->mtx);
    while (q->done_count < min_complete && q->in_flight > 0) {
        pthread_cond_wait(&q->cv_done, &q->mtx);
    }
    while (q->done_count > 0 && reaped < max_tags) {
        if (out_tags) out_tags[reaped] = q->done_tags[q->done_head];
        q->done_head = (q->done_head + 1) % AsyncIoQueue::kMaxRing;
        q->done_count--;
        q->in_flight--;
        reaped++;
    }
    pthread_mutex_unlock(&q->mtx);
    return reaped;
}

void io_queue_WaitAll(AsyncIoQueue* q) {
    if (!q) return;
    uint64_t tags[32];
    while (q->in_flight > 0) {
        if (io_queue_reap(q, 1, tags, 32) == 0) break;
    }
}

uint32_t io_queue_in_flight(const AsyncIoQueue* q) {
    return q ? q->in_flight : 0u;
}

bool io_queue_uses_kernel_ring(const AsyncIoQueue* q) {
    return q ? q->use_uring : false;
}

bool io_queue_consume_error(AsyncIoQueue* q) {
    return q ? q->io_error.exchange(false, std::memory_order_relaxed) : false;
}

void futex_wait(volatile uint32_t* addr, uint32_t expected_val) {
    (void)syscall(SYS_futex, const_cast<uint32_t*>(addr), FUTEX_WAIT_PRIVATE, expected_val,
                  nullptr, nullptr, 0);
}

void futex_wake_all(volatile uint32_t* addr) {
    (void)syscall(SYS_futex, const_cast<uint32_t*>(addr), FUTEX_WAKE_PRIVATE, 0x7FFFFFFF,
                  nullptr, nullptr, 0);
}

void futex_wake_one(volatile uint32_t* addr) {
    (void)syscall(SYS_futex, const_cast<uint32_t*>(addr), FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
}

uint64_t monotonic_ns() noexcept {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

uint64_t system_total_ram_bytes() noexcept {
    long pages = sysconf(_SC_PHYS_PAGES);
    long psize = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && psize > 0) {
        return static_cast<uint64_t>(pages) * static_cast<uint64_t>(psize);
    }
    return 16ULL << 30;
}

uint64_t system_avail_ram_bytes() noexcept {
    FILE* fp = std::fopen("/proc/meminfo", "r");
    if (fp) {
        char line[128];
        while (std::fgets(line, sizeof(line), fp)) {
            unsigned long long kb = 0;
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                std::fclose(fp);
                return kb * 1024ULL;
            }
        }
        std::fclose(fp);
    }
#if defined(_SC_AVPHYS_PAGES)
    long av_pages = sysconf(_SC_AVPHYS_PAGES);
    long psize    = sysconf(_SC_PAGE_SIZE);
    if (av_pages > 0 && psize > 0) {
        return static_cast<uint64_t>(av_pages) * static_cast<uint64_t>(psize);
    }
#endif
    return system_total_ram_bytes() / 2;
}

} // namespace moksha::pal

#endif // __linux__ && !__ANDROID__
