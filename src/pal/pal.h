#ifndef MOKSHA_PAL_H
#define MOKSHA_PAL_H

#include <cstddef>
#include <cstdint>

namespace moksha::pal {

// ============================================================================
// Cross-Platform OS Abstraction Layer (Linux, Windows, Android)
// Zero third-party libraries. Supports:
//   - 4096B page-aligned virtual memory allocation & mzCache page discard
//   - Zero-copy read-only mmap & O_DIRECT / FILE_FLAG_NO_BUFFERING DMA handles
//   - Batched async scatter/gather I/O queue (Linux io_uring / preadv fallback,
//     Win32 IoRing / Overlapped IOCP, Android io_uring / preadv)
//   - Futex / WaitOnAddress zero-power thread parking
//   - High-resolution monotonic clock & system RAM availability probe
// ============================================================================

void*    vm_alloc(size_t size_bytes);
void     vm_free(void* ptr, size_t size_bytes);
// Discards physical pages backing [ptr, ptr + size_bytes) while retaining virtual address space
// (Linux/Android MADV_DONTNEED, Windows MEM_RESET). Returns bytes reclaimed.
size_t   vm_discard(void* ptr, size_t size_bytes);
void     vm_prefetch_willneed(const void* ptr, size_t size_bytes);

struct FileHandle {
    intptr_t os_fd;
    intptr_t os_direct_fd;
    void*    mapped_base;
    uint64_t file_size;
    bool     direct_io_active;
};

bool     file_open(const char* path, bool enable_mmap, bool try_direct_io, FileHandle* out_fh);
bool     file_enable_mmap(FileHandle* fh);
void     file_drop_cache(const FileHandle* fh, uint64_t offset, size_t len);
void     file_close(FileHandle* fh);
bool     file_pread_sync(const FileHandle* fh, void* dst, size_t len, uint64_t offset, bool use_direct);

struct IoReadReq {
    void*    dst;
    uint64_t offset;
    size_t   len;
    uint64_t user_tag;
};

struct AsyncIoQueue;

AsyncIoQueue* io_queue_create(const FileHandle* fh, uint32_t queue_depth, uint32_t worker_threads);
void          io_queue_destroy(AsyncIoQueue* q);

// Submit a batch of extent reads in a single syscall/batch (QD up to queue_depth)
bool          io_queue_submit(AsyncIoQueue* q, const IoReadReq* reqs, uint32_t n_reqs);
// Block until at least min_complete completions arrive; writes user_tags to out_tags and returns count
uint32_t      io_queue_reap(AsyncIoQueue* q, uint32_t min_complete, uint64_t* out_tags, uint32_t max_tags);
// Drain all in-flight operations
void          io_queue_WaitAll(AsyncIoQueue* q);
uint32_t      io_queue_in_flight(const AsyncIoQueue* q);
bool          io_queue_uses_kernel_ring(const AsyncIoQueue* q);
bool          io_queue_consume_error(AsyncIoQueue* q);

// Futex synchronization on a 32-bit atomic word
void     futex_wait(volatile uint32_t* addr, uint32_t expected_val);
void     futex_wake_all(volatile uint32_t* addr);
void     futex_wake_one(volatile uint32_t* addr);

uint64_t monotonic_ns() noexcept;
uint64_t system_total_ram_bytes() noexcept;
uint64_t system_avail_ram_bytes() noexcept;

} // namespace moksha::pal

#endif // MOKSHA_PAL_H
