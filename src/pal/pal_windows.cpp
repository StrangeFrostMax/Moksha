#if defined(_WIN32)

#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <synchapi.h>
#if defined(_MSC_VER)
#pragma comment(lib, "Synchronization.lib")
#endif
#include "src/pal/pal.h"
#include "src/core/types.h"
#include <cstring>

namespace moksha::pal {

void* vm_alloc(size_t size_bytes) {
    if (size_bytes == 0) return nullptr;
    return VirtualAlloc(nullptr, align_up(size_bytes, kSectorSize), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
}

void vm_free(void* ptr, size_t /*size_bytes*/) {
    if (ptr) VirtualFree(ptr, 0, MEM_RELEASE);
}

size_t vm_discard(void* ptr, size_t size_bytes) {
    if (!ptr || size_bytes < kSectorSize) return 0;
    const uintptr_t addr  = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t start = align_up_u64(addr, kSectorSize);
    const uintptr_t end   = addr + size_bytes;
    if (end < start + kSectorSize) return 0;
    const size_t len = ((end - start) / kSectorSize) * kSectorSize;
    if (VirtualAlloc(reinterpret_cast<void*>(start), len, MEM_RESET, PAGE_READWRITE) != nullptr) {
        return len;
    }
    return 0;
}

void vm_prefetch_willneed(const void* ptr, size_t size_bytes) {
    if (!ptr || size_bytes == 0) return;
    WIN32_MEMORY_RANGE_ENTRY entry{};
    entry.VirtualAddress = const_cast<void*>(ptr);
    entry.NumberOfBytes  = size_bytes;
    PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0);
}

bool file_open(const char* path, bool enable_mmap, bool try_direct_io, FileHandle* out_fh) {
    if (!path || !out_fh) return false;
    *out_fh = FileHandle{-1, -1, nullptr, 0, false};

    // Open primary handle with FILE_FLAG_OVERLAPPED is avoided so sync pread works cleanly;
    // open a dedicated overlapped handle in os_direct_fd for true async IOCP!
    HANDLE hFile = CreateFileA(path, GENERIC_READ,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               nullptr, OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) return false;

    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(hFile, &sz) || sz.QuadPart <= 0) {
        CloseHandle(hFile);
        return false;
    }
    out_fh->os_fd     = reinterpret_cast<intptr_t>(hFile);
    out_fh->file_size = static_cast<uint64_t>(sz.QuadPart);

    if (enable_mmap) {
        HANDLE hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (hMap) {
            void* view = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
            CloseHandle(hMap);
            out_fh->mapped_base = view;
        }
    }

    const DWORD async_flags = try_direct_io ? (FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED)
                                            : FILE_FLAG_OVERLAPPED;
    HANDLE hAsync = CreateFileA(path, GENERIC_READ,
                                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                nullptr, OPEN_EXISTING,
                                async_flags, nullptr);
    if (hAsync != INVALID_HANDLE_VALUE) {
        out_fh->os_direct_fd     = reinterpret_cast<intptr_t>(hAsync);
        out_fh->direct_io_active = try_direct_io;
    }
    return true;
}

bool file_enable_mmap(FileHandle* fh) {
    if (!fh || fh->os_fd == -1 || fh->file_size == 0) return false;
    if (fh->mapped_base) return true;
    HANDLE hFile = reinterpret_cast<HANDLE>(fh->os_fd);
    HANDLE hMap  = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hMap) return false;
    void* view = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(hMap);
    if (!view) return false;
    fh->mapped_base = view;
    return true;
}

void file_drop_cache(const FileHandle* /*fh*/, uint64_t /*offset*/, size_t /*len*/) {
    // Win32 streaming uses FILE_FLAG_NO_BUFFERING on os_direct_fd, bypassing OS cache manager.
}

void file_close(FileHandle* fh) {
    if (!fh) return;
    if (fh->mapped_base) {
        UnmapViewOfFile(fh->mapped_base);
        fh->mapped_base = nullptr;
    }
    if (fh->os_direct_fd != -1) {
        CloseHandle(reinterpret_cast<HANDLE>(fh->os_direct_fd));
        fh->os_direct_fd = -1;
    }
    if (fh->os_fd != -1) {
        CloseHandle(reinterpret_cast<HANDLE>(fh->os_fd));
        fh->os_fd = -1;
    }
    fh->file_size        = 0;
    fh->direct_io_active = false;
}

bool file_pread_sync(const FileHandle* fh, void* dst, size_t len, uint64_t offset, bool /*use_direct*/) {
    if (!fh || fh->os_fd == -1 || !dst) return false;
    if (len == 0) return true;
    if (offset > fh->file_size || len > fh->file_size - offset) return false;
    HANDLE h     = reinterpret_cast<HANDLE>(fh->os_fd);
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t rem   = len;
    uint64_t off = offset;
    while (rem > 0) {
        OVERLAPPED ov{};
        ov.Offset     = static_cast<DWORD>(off & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(off >> 32);
        DWORD chunk   = (rem > 0x40000000ULL) ? 0x40000000U : static_cast<DWORD>(rem);
        DWORD got     = 0;
        if (!ReadFile(h, out, chunk, &got, &ov)) {
            if (GetLastError() != ERROR_IO_PENDING || !GetOverlappedResult(h, &ov, &got, TRUE)) {
                return false;
            }
        }
        if (got == 0) {
            return false; // Short read / truncated file — never fabricate zeroed weights!
        }
        out += got;
        off += got;
        rem -= got;
    }
    return true;
}

// ============================================================================
// Genuine Asynchronous Win32 Overlapped IOCP Queue (Zero Caller-Thread Stalls)
// ============================================================================
struct AsyncIoQueue {
    static constexpr uint32_t kMaxSlots = 256;
    struct OpSlot {
        OVERLAPPED ov;
        uint64_t   user_tag;
        IoReadReq  req;
        bool       active;
    };

    const FileHandle* fh                = nullptr;
    HANDLE            iocp              = nullptr;
    bool              skip_port_on_sync = false;
    bool              io_error          = false;
    uint32_t          in_flight         = 0;
    OpSlot            slots[kMaxSlots]{};
    uint64_t          sync_done[kMaxSlots]{};
    uint32_t          sync_head         = 0;
    uint32_t          sync_cnt          = 0;
};

AsyncIoQueue* io_queue_create(const FileHandle* fh, uint32_t /*queue_depth*/, uint32_t /*worker_threads*/) {
    if (!fh) return nullptr;
    auto* q = static_cast<AsyncIoQueue*>(vm_alloc(sizeof(AsyncIoQueue)));
    if (!q) return nullptr;
    q->fh = fh;
    if (fh->os_direct_fd != -1) {
        HANDLE hd = reinterpret_cast<HANDLE>(fh->os_direct_fd);
        q->iocp   = CreateIoCompletionPort(hd, nullptr, 0, 0);
        if (q->iocp) {
            q->skip_port_on_sync =
                (SetFileCompletionNotificationModes(hd, FILE_SKIP_COMPLETION_PORT_ON_SUCCESS) != FALSE);
        }
    }
    return q;
}

void io_queue_destroy(AsyncIoQueue* q) {
    if (!q) return;
    io_queue_WaitAll(q);
    if (q->iocp) CloseHandle(q->iocp);
    vm_free(q, sizeof(AsyncIoQueue));
}

bool io_queue_submit(AsyncIoQueue* q, const IoReadReq* reqs, uint32_t n_reqs) {
    if (!q || !reqs) return false;
    for (uint32_t i = 0; i < n_reqs; ++i) {
        const IoReadReq& r = reqs[i];
        const bool aligned_ok =
            !q->fh->direct_io_active ||
            (((reinterpret_cast<uintptr_t>(r.dst) & (kSectorSize - 1)) == 0) &&
             ((r.offset & (kSectorSize - 1)) == 0) &&
             ((r.len & (kSectorSize - 1)) == 0) &&
             (r.offset + r.len <= q->fh->file_size));

        int slot_idx = -1;
        if (q->iocp && aligned_ok && r.len <= 0x7FFFFFFFU && q->in_flight < AsyncIoQueue::kMaxSlots) {
            for (uint32_t s = 0; s < AsyncIoQueue::kMaxSlots; ++s) {
                if (!q->slots[s].active) {
                    slot_idx = static_cast<int>(s);
                    break;
                }
            }
        }

        if (slot_idx >= 0) {
            AsyncIoQueue::OpSlot& sl = q->slots[slot_idx];
            std::memset(&sl.ov, 0, sizeof(OVERLAPPED));
            sl.ov.Offset     = static_cast<DWORD>(r.offset & 0xFFFFFFFFULL);
            sl.ov.OffsetHigh = static_cast<DWORD>(r.offset >> 32);
            sl.user_tag      = r.user_tag;
            sl.req           = r;
            sl.active        = true;

            DWORD got = 0;
            BOOL ok   = ReadFile(reinterpret_cast<HANDLE>(q->fh->os_direct_fd),
                                 r.dst, static_cast<DWORD>(r.len), &got, &sl.ov);
            if (ok) {
                if (static_cast<size_t>(got) < r.len) {
                    if (!file_pread_sync(q->fh, static_cast<uint8_t*>(r.dst) + got,
                                         r.len - static_cast<size_t>(got),
                                         r.offset + static_cast<uint64_t>(got), false)) {
                        q->io_error = true;
                    }
                }
                if (q->skip_port_on_sync) {
                    sl.active = false;
                    const uint32_t tail = (q->sync_head + q->sync_cnt) % AsyncIoQueue::kMaxSlots;
                    q->sync_done[tail]  = r.user_tag;
                    q->sync_cnt++;
                    q->in_flight++;
                    continue;
                }
                q->in_flight++;
                continue;
            } else if (GetLastError() == ERROR_IO_PENDING) {
                q->in_flight++;
                continue;
            }
            sl.active = false;
        }

        // Unaligned tail or exhausted IOCP slots -> buffered fallback read
        if (q->sync_cnt >= AsyncIoQueue::kMaxSlots) return false;
        if (!file_pread_sync(q->fh, r.dst, r.len, r.offset, false)) {
            q->io_error = true;
        }
        const uint32_t tail = (q->sync_head + q->sync_cnt) % AsyncIoQueue::kMaxSlots;
        q->sync_done[tail]  = r.user_tag;
        q->sync_cnt++;
        q->in_flight++;
    }
    return true;
}

uint32_t io_queue_reap(AsyncIoQueue* q, uint32_t min_complete, uint64_t* out_tags, uint32_t max_tags) {
    if (!q || q->in_flight == 0 || max_tags == 0) return 0;
    if (min_complete > q->in_flight) min_complete = q->in_flight;

    uint32_t reaped = 0;
    while (q->sync_cnt > 0 && reaped < max_tags) {
        if (out_tags) out_tags[reaped] = q->sync_done[q->sync_head];
        q->sync_head = (q->sync_head + 1) % AsyncIoQueue::kMaxSlots;
        q->sync_cnt--;
        q->in_flight--;
        reaped++;
    }

    while (q->iocp && q->in_flight > 0 && reaped < max_tags) {
        const DWORD timeout_ms = (reaped < min_complete) ? INFINITE : 0;
        DWORD bytes      = 0;
        ULONG_PTR key    = 0;
        LPOVERLAPPED pov = nullptr;
        BOOL ok = GetQueuedCompletionStatus(q->iocp, &bytes, &key, &pov, timeout_ms);
        if (!pov) {
            if (!ok && GetLastError() == WAIT_TIMEOUT) break;
            break;
        }
        auto* sl = reinterpret_cast<AsyncIoQueue::OpSlot*>(pov);
        const IoReadReq req = sl->req;
        if (!ok || static_cast<size_t>(bytes) < req.len) {
            if (!file_pread_sync(q->fh, req.dst, req.len, req.offset, false)) {
                q->io_error = true;
            }
        }
        if (out_tags) out_tags[reaped] = sl->user_tag;
        sl->active = false;
        q->in_flight--;
        reaped++;
    }
    return reaped;
}

void io_queue_WaitAll(AsyncIoQueue* q) {
    uint64_t tags[32];
    while (q && q->in_flight > 0) {
        if (io_queue_reap(q, 1, tags, 32) == 0) break;
    }
}

uint32_t io_queue_in_flight(const AsyncIoQueue* q) {
    return q ? q->in_flight : 0u;
}

bool io_queue_uses_kernel_ring(const AsyncIoQueue* q) {
    return q && q->iocp != nullptr;
}

bool io_queue_consume_error(AsyncIoQueue* q) {
    if (!q) return false;
    const bool err = q->io_error;
    q->io_error    = false;
    return err;
}

void futex_wait(volatile uint32_t* addr, uint32_t expected_val) {
    uint32_t cmp = expected_val;
    WaitOnAddress(addr, &cmp, sizeof(uint32_t), INFINITE);
}

void futex_wake_all(volatile uint32_t* addr) { WakeByAddressAll(const_cast<uint32_t*>(addr)); }
void futex_wake_one(volatile uint32_t* addr) { WakeByAddressSingle(const_cast<uint32_t*>(addr)); }

uint64_t monotonic_ns() noexcept {
    LARGE_INTEGER freq{}, cnt{};
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return static_cast<uint64_t>((static_cast<double>(cnt.QuadPart) * 1e9) / static_cast<double>(freq.QuadPart));
}

uint64_t system_total_ram_bytes() noexcept {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    return GlobalMemoryStatusEx(&ms) ? ms.ullTotalPhys : (16ULL << 30);
}

uint64_t system_avail_ram_bytes() noexcept {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    return GlobalMemoryStatusEx(&ms) ? ms.ullAvailPhys : (8ULL << 30);
}

} // namespace moksha::pal

#endif // _WIN32
