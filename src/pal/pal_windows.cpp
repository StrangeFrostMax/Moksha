#if defined(_WIN32)

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "src/pal/pal.h"
#include "src/core/types.h"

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
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t start = align_up_u64(addr, kSectorSize);
    const uintptr_t end = addr + size_bytes;
    if (end <= start + kSectorSize) return 0;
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

    HANDLE hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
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

    if (try_direct_io) {
        HANDLE hDir = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                  FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (hDir != INVALID_HANDLE_VALUE) {
            out_fh->os_direct_fd     = reinterpret_cast<intptr_t>(hDir);
            out_fh->direct_io_active = true;
        }
    }
    return true;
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
}

bool file_pread_sync(const FileHandle* fh, void* dst, size_t len, uint64_t offset, bool /*use_direct*/) {
    if (!fh || fh->os_fd == -1 || !dst) return false;
    HANDLE h = reinterpret_cast<HANDLE>(fh->os_fd);
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t rem = len;
    uint64_t off = offset;
    while (rem > 0) {
        OVERLAPPED ov{};
        ov.Offset     = static_cast<DWORD>(off & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(off >> 32);
        DWORD chunk = (rem > 0x40000000ULL) ? 0x40000000U : static_cast<DWORD>(rem);
        DWORD got   = 0;
        if (!ReadFile(h, out, chunk, &got, &ov)) {
            if (GetLastError() == ERROR_HANDLE_EOF) {
                std::memset(out, 0, rem);
                return true;
            }
            return false;
        }
        if (got == 0) {
            std::memset(out, 0, rem);
            return true;
        }
        out += got;
        off += got;
        rem -= got;
    }
    return true;
}

struct AsyncIoQueue {
    const FileHandle* fh = nullptr;
    HANDLE            iocp = nullptr;
    uint32_t          in_flight = 0;
    struct Slot {
        OVERLAPPED ov;
        uint64_t   tag;
    };
    Slot              slots[128]{};
    uint32_t          cursor = 0;
};

AsyncIoQueue* io_queue_create(const FileHandle* fh, uint32_t /*queue_depth*/, uint32_t /*worker_threads*/) {
    if (!fh) return nullptr;
    auto* q = static_cast<AsyncIoQueue*>(vm_alloc(sizeof(AsyncIoQueue)));
    if (!q) return nullptr;
    q->fh = fh;
    if (fh->direct_io_active) {
        q->iocp = CreateIoCompletionPort(reinterpret_cast<HANDLE>(fh->os_direct_fd), nullptr, 0, 0);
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
        (void)file_pread_sync(q->fh, r.dst, r.len, r.offset, false);
        q->slots[q->cursor & 127].tag = r.user_tag;
        q->cursor++;
        q->in_flight++;
    }
    return true;
}

uint32_t io_queue_reap(AsyncIoQueue* q, uint32_t /*min_complete*/, uint64_t* out_tags, uint32_t max_tags) {
    if (!q || q->in_flight == 0) return 0;
    uint32_t n = 0;
    while (q->in_flight > 0 && n < max_tags) {
        const uint32_t idx = (q->cursor - q->in_flight) & 127;
        if (out_tags) out_tags[n] = q->slots[idx].tag;
        q->in_flight--;
        n++;
    }
    return n;
}

void io_queue_WaitAll(AsyncIoQueue* q) {
    uint64_t tags[32];
    while (q && q->in_flight > 0) io_queue_reap(q, 1, tags, 32);
}

bool io_queue_uses_kernel_ring(const AsyncIoQueue* q) {
    return q && q->iocp != nullptr;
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
