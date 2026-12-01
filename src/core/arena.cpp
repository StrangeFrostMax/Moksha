#include "src/core/arena.h"
#include "src/pal/pal.h"

namespace moksha {

bool StaticArena::init(size_t capacity_bytes) noexcept {
    release();
    const size_t aligned_cap = align_up(capacity_bytes, kSectorSize);
    void* mem = pal::vm_alloc(aligned_cap);
    if (!mem) return false;
    base_     = static_cast<uint8_t*>(mem);
    capacity_ = aligned_cap;
    offset_   = 0;
    frozen_   = false;
    return true;
}

void StaticArena::release() noexcept {
    if (base_) {
        pal::vm_free(base_, capacity_);
        base_     = nullptr;
        capacity_ = 0;
        offset_   = 0;
        frozen_   = false;
    }
}

void* StaticArena::alloc(size_t bytes, size_t alignment) noexcept {
    MOKSHA_ASSERT(!frozen_, "StaticArena::alloc called after freeze() — hot-path heap rule violated!");
    if (bytes == 0) bytes = alignment;
    const size_t aligned_off = align_up(offset_, alignment);
    if (aligned_off + bytes > capacity_) {
        return nullptr;
    }
    void* ptr = base_ + aligned_off;
    offset_   = aligned_off + bytes;
    std::memset(ptr, 0, bytes);
    return ptr;
}

} // namespace moksha
