#ifndef MOKSHA_CORE_ARENA_H
#define MOKSHA_CORE_ARENA_H

#include "src/core/types.h"

namespace moksha {

// ============================================================================
// StaticArena — Demoscene Pre-Planned Virtual Arena
// Enforces the core Moksha invariant: ZERO dynamic heap allocations on the
// inference hot path. Once freeze() is called at the end of moksha_open(),
// any subsequent alloc() call aborts immediately.
// ============================================================================
class StaticArena {
public:
    StaticArena() noexcept = default;
    ~StaticArena() noexcept { release(); }

    StaticArena(const StaticArena&) = delete;
    StaticArena& operator=(const StaticArena&) = delete;

    bool init(size_t capacity_bytes) noexcept;
    void release() noexcept;

    void* alloc(size_t bytes, size_t alignment = kCacheLine) noexcept;

    template <typename T>
    T* alloc_array(size_t count, size_t alignment = kCacheLine) noexcept {
        if (count == 0) return nullptr;
        if (count > (~static_cast<size_t>(0)) / sizeof(T)) {
            oom_ = true;
            return nullptr;
        }
        void* p = alloc(count * sizeof(T), alignment);
        return static_cast<T*>(p);
    }

    // Sub-arena scratch mark/rewind for deterministic prefill/decode workspace reuse
    size_t mark() const noexcept { return offset_; }
    void   rewind(size_t saved_mark) noexcept {
        MOKSHA_ASSERT(saved_mark <= offset_, "StaticArena::rewind out of order");
        offset_ = saved_mark;
    }

    void   freeze() noexcept { frozen_ = true; }
    bool   is_frozen() const noexcept { return frozen_; }
    bool   had_oom() const noexcept { return oom_; }

    uint8_t* base() const noexcept { return base_; }
    size_t   used() const noexcept { return offset_; }
    size_t   capacity() const noexcept { return capacity_; }
    // Free bytes left. A refused allocation is only diagnosable if the reader can see
    // how far short it fell: "out of arena" plus "asked for N B, had M B left, capacity C"
    // is a one-line fix, while "out of arena" alone is a bisection. See oom_detail().
    size_t   remaining() const noexcept { return (capacity_ > offset_) ? (capacity_ - offset_) : 0; }
    // The last allocation that failed: bytes asked for (0 if the failure was structural,
    // e.g. an overflow check) and alignment. Populated only on failure.
    size_t   failed_bytes() const noexcept { return fail_bytes_; }
    size_t   failed_align() const noexcept { return fail_align_; }

private:
    uint8_t* base_     = nullptr;
    size_t   capacity_ = 0;
    size_t   offset_   = 0;
    bool     frozen_   = false;
    bool     oom_      = false;
    size_t   fail_bytes_ = 0;
    size_t   fail_align_ = 0;
};

} // namespace moksha

#endif // MOKSHA_CORE_ARENA_H
