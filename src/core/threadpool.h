#ifndef MOKSHA_CORE_THREADPOOL_H
#define MOKSHA_CORE_THREADPOOL_H

#include "src/core/types.h"
#include <atomic>
#if !defined(_WIN32)
#include <pthread.h>
#endif

namespace moksha {

using TileTaskFn = void (*)(uint32_t tile_idx, uint32_t thread_idx, void* ctx);

// ============================================================================
// Asymmetric Spin-Then-Futex Persistent Worker Pool + Atomic Tile Dispenser
// Zero heap allocations per dispatch. Fast P-cores naturally pull more 64-row
// micro-tiles than E-cores via relaxed fetch_add, eliminating stragglers.
// ============================================================================
class ThreadPool {
public:
    static constexpr uint32_t kMaxThreads = 64;

    ThreadPool() noexcept = default;
    ~ThreadPool() noexcept { shutdown(); }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    bool init(uint32_t num_threads, const int32_t* cpu_affinity_ids = nullptr) noexcept;
    void shutdown() noexcept;

    uint32_t num_threads() const noexcept { return num_threads_; }

    // Execute total_tiles [0 .. total_tiles) across persistent worker pool + calling thread 0
    void parallel_for_tiles(uint32_t total_tiles, TileTaskFn fn, void* ctx) noexcept;

private:
    struct WorkerArg {
        ThreadPool* pool;
        uint32_t    thread_idx;
        int32_t     cpu_id;
    };

#if defined(_WIN32)
    static unsigned long __stdcall worker_entry_win(void* raw) noexcept;
    void*                    threads_[kMaxThreads]{};
#else
    static void*             worker_entry(void* raw) noexcept;
    pthread_t                threads_[kMaxThreads]{};
#endif
    void                     worker_loop(uint32_t thread_idx) noexcept;

    uint32_t                 num_threads_ = 1;
    bool                     running_     = false;
    WorkerArg                args_[kMaxThreads]{};

    MOKSHA_ALIGN64 std::atomic<uint32_t> work_cursor_{0};
    uint32_t                             total_tiles_ = 0;
    TileTaskFn                           task_fn_     = nullptr;
    void*                                task_ctx_    = nullptr;

    MOKSHA_ALIGN64 std::atomic<uint32_t> generation_{0};
    MOKSHA_ALIGN64 std::atomic<uint32_t> active_workers_{0};
    MOKSHA_ALIGN64 std::atomic<uint32_t> sleeping_workers_{0};
    MOKSHA_ALIGN64 std::atomic<uint32_t> master_waiting_{0};
    MOKSHA_ALIGN64 std::atomic<bool>     stop_flag_{false};
};

void threadpool_stats(uint64_t* dispatches, uint64_t* futex_waits) noexcept;

} // namespace moksha

#endif // MOKSHA_CORE_THREADPOOL_H
