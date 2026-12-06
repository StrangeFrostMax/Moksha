#include "src/core/arena.h"
#include "src/pal/pal.h"

namespace moksha {

bool StaticArena::init(size_t capacity_bytes) noexcept {
    release();
    if (capacity_bytes == 0 || capacity_bytes > (~static_cast<size_t>(0)) - kSectorSize) {
        oom_ = true;
        return false;
    }
    const size_t aligned_cap = align_up(capacity_bytes, kSectorSize);
    void* mem = pal::vm_alloc(aligned_cap);
    if (!mem) {
        oom_ = true;
        return false;
    }
    base_     = static_cast<uint8_t*>(mem);
    capacity_ = aligned_cap;
    offset_   = 0;
    frozen_   = false;
    oom_      = false;
    fail_bytes_ = 0;
    fail_align_ = 0;
    return true;
}

void StaticArena::release() noexcept {
    if (base_) {
        pal::vm_free(base_, capacity_);
        base_     = nullptr;
        capacity_ = 0;
        offset_   = 0;
        frozen_   = false;
        oom_      = false;
    }
}

void* StaticArena::alloc(size_t bytes, size_t alignment) noexcept {
    MOKSHA_ASSERT(!frozen_, "StaticArena::alloc called after freeze() — hot-path heap rule violated!");
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        oom_ = true;
        fail_bytes_ = 0;  // structural: the alignment itself was invalid
        fail_align_ = alignment;
        return nullptr;
    }
    if (bytes == 0) bytes = alignment;
    if (offset_ > (~static_cast<size_t>(0)) - alignment) {
        oom_ = true;
        fail_bytes_ = bytes;
        fail_align_ = alignment;
        return nullptr;
    }
    const size_t aligned_off = align_up(offset_, alignment);
    if (bytes > capacity_ || aligned_off > capacity_ - bytes) {
        oom_ = true;
        fail_bytes_ = bytes;
        fail_align_ = alignment;
        return nullptr;
    }
    void* ptr = base_ + aligned_off;
    offset_   = aligned_off + bytes;
    std::memset(ptr, 0, bytes);
    return ptr;
}

} // namespace moksha
