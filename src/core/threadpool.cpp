#include "src/core/threadpool.h"
#include "src/pal/pal.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define MOKSHA_CPU_PAUSE() _mm_pause()
#elif defined(__aarch64__)
#define MOKSHA_CPU_PAUSE() __asm__ __volatile__("yield" ::: "memory")
#else
#define MOKSHA_CPU_PAUSE() ((void)0)
#endif

#if defined(__linux__) || defined(__ANDROID__)
#include <sched.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

static std::atomic<uint64_t> g_tp_dispatches{0};
static std::atomic<uint64_t> g_tp_futex_waits{0};

namespace moksha {

bool ThreadPool::init(uint32_t num_threads, const int32_t* cpu_affinity_ids) noexcept {
    shutdown();
    if (num_threads == 0) num_threads = 1;
    if (num_threads > kMaxThreads) num_threads = kMaxThreads;
    num_threads_ = num_threads;
    stop_flag_.store(false, std::memory_order_relaxed);
    generation_.store(0, std::memory_order_relaxed);
    active_workers_.store(0, std::memory_order_relaxed);
    sleeping_workers_.store(0, std::memory_order_relaxed);
    master_waiting_.store(0, std::memory_order_relaxed);

    // Pin calling thread 0 to primary performance core when affinity is requested
    if (cpu_affinity_ids && cpu_affinity_ids[0] >= 0) {
#if defined(_WIN32)
        if (cpu_affinity_ids[0] < 64) {
            (void)SetThreadAffinityMask(GetCurrentThread(), 1ULL << cpu_affinity_ids[0]);
        }
#elif defined(__linux__) || defined(__ANDROID__)
        if (cpu_affinity_ids[0] < CPU_SETSIZE) {
            cpu_set_t cpuset;
            CPU_ZERO(&cpuset);
            CPU_SET(cpu_affinity_ids[0], &cpuset);
#if defined(__ANDROID__)
            (void)sched_setaffinity(0, sizeof(cpu_set_t), &cpuset);
#else
            (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
#endif
        }
#endif
    }

    if (num_threads_ == 1) {
        running_ = true;
        return true;
    }

    for (uint32_t i = 1; i < num_threads_; ++i) {
        args_[i].pool       = this;
        args_[i].thread_idx = i;
        args_[i].cpu_id     = cpu_affinity_ids ? cpu_affinity_ids[i] : -1;
#if defined(_WIN32)
        HANDLE h = CreateThread(nullptr, 0, &ThreadPool::worker_entry_win, &args_[i], 0, nullptr);
        if (!h) {
            num_threads_ = i;
            break;
        }
        threads_[i] = reinterpret_cast<void*>(h);
#else
        if (pthread_create(&threads_[i], nullptr, &ThreadPool::worker_entry, &args_[i]) != 0) {
            num_threads_ = i;
            break;
        }
#endif
    }
    running_ = true;
    return true;
}

void ThreadPool::shutdown() noexcept {
    if (!running_) return;
    if (num_threads_ > 1) {
        stop_flag_.store(true, std::memory_order_release);
        generation_.fetch_add(1, std::memory_order_acq_rel);
        pal::futex_wake_all(reinterpret_cast<volatile uint32_t*>(&generation_));
        for (uint32_t i = 1; i < num_threads_; ++i) {
#if defined(_WIN32)
            if (threads_[i]) {
                WaitForSingleObject(reinterpret_cast<HANDLE>(threads_[i]), INFINITE);
                CloseHandle(reinterpret_cast<HANDLE>(threads_[i]));
                threads_[i] = nullptr;
            }
#else
            pthread_join(threads_[i], nullptr);
#endif
        }
    }
    running_     = false;
    num_threads_ = 1;
}

#if defined(_WIN32)
unsigned long __stdcall ThreadPool::worker_entry_win(void* raw) noexcept {
    auto* arg = static_cast<WorkerArg*>(raw);
    if (arg->cpu_id >= 0 && arg->cpu_id < 64) {
        (void)SetThreadAffinityMask(GetCurrentThread(), 1ULL << arg->cpu_id);
    }
    arg->pool->worker_loop(arg->thread_idx);
    return 0;
}
#else
void* ThreadPool::worker_entry(void* raw) noexcept {
    auto* arg = static_cast<WorkerArg*>(raw);
#if defined(__linux__) || defined(__ANDROID__)
    if (arg->cpu_id >= 0 && arg->cpu_id < CPU_SETSIZE) {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(arg->cpu_id, &cpuset);
#if defined(__ANDROID__)
        (void)sched_setaffinity(0, sizeof(cpu_set_t), &cpuset);
#else
        (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
#endif
    }
#endif
    arg->pool->worker_loop(arg->thread_idx);
    return nullptr;
}
#endif

void ThreadPool::worker_loop(uint32_t thread_idx) noexcept {
    uint32_t seen_gen = 0;
    for (;;) {
        // Active userspace spin (~2048 pauses) then Dekker-fenced zero-power futex park
        uint32_t cur_gen = generation_.load(std::memory_order_acquire);
        if (cur_gen == seen_gen) {
            for (int spin = 0; spin < 2048; ++spin) {
                MOKSHA_CPU_PAUSE();
                cur_gen = generation_.load(std::memory_order_acquire);
                if (cur_gen != seen_gen) break;
            }
            if (cur_gen == seen_gen) {
                sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
                while ((cur_gen = generation_.load(std::memory_order_seq_cst)) == seen_gen) {
                    if (stop_flag_.load(std::memory_order_acquire)) {
                        sleeping_workers_.fetch_sub(1, std::memory_order_relaxed);
                        return;
                    }
                    g_tp_futex_waits.fetch_add(1, std::memory_order_relaxed);
                    pal::futex_wait(reinterpret_cast<volatile uint32_t*>(&generation_), seen_gen);
                }
                sleeping_workers_.fetch_sub(1, std::memory_order_relaxed);
            }
        }
        if (stop_flag_.load(std::memory_order_acquire)) return;
        seen_gen = cur_gen;

        const uint32_t n_tiles = total_tiles_;
        TileTaskFn     fn      = task_fn_;
        void*          ctx     = task_ctx_;

        for (;;) {
            const uint32_t tile = work_cursor_.fetch_add(1, std::memory_order_relaxed);
            if (tile >= n_tiles) break;
            fn(tile, thread_idx, ctx);
        }

        if (active_workers_.fetch_sub(1, std::memory_order_seq_cst) == 1) {
            if (master_waiting_.load(std::memory_order_seq_cst) != 0) {
                pal::futex_wake_one(reinterpret_cast<volatile uint32_t*>(&active_workers_));
            }
        }
    }
}

void ThreadPool::parallel_for_tiles(uint32_t total_tiles, TileTaskFn fn, void* ctx) noexcept {
    if (total_tiles == 0) return;
    g_tp_dispatches.fetch_add(1, std::memory_order_relaxed);
    if (num_threads_ <= 1 || total_tiles == 1) {
        for (uint32_t t = 0; t < total_tiles; ++t) {
            fn(t, 0, ctx);
        }
        return;
    }

    task_fn_     = fn;
    task_ctx_    = ctx;
    total_tiles_ = total_tiles;
    work_cursor_.store(0, std::memory_order_relaxed);
    active_workers_.store(num_threads_ - 1, std::memory_order_relaxed);

    generation_.fetch_add(1, std::memory_order_seq_cst);
    if (sleeping_workers_.load(std::memory_order_seq_cst) != 0) {
        pal::futex_wake_all(reinterpret_cast<volatile uint32_t*>(&generation_));
    }

    // Thread 0 participates directly in pulling micro-tiles
    for (;;) {
        const uint32_t tile = work_cursor_.fetch_add(1, std::memory_order_relaxed);
        if (tile >= total_tiles) break;
        fn(tile, 0, ctx);
    }

    // Spin-then-futex wait for remaining workers (zero syscalls in hot active window)
    for (int spin = 0; spin < 2048; ++spin) {
        if (active_workers_.load(std::memory_order_acquire) == 0) return;
        MOKSHA_CPU_PAUSE();
    }
    master_waiting_.store(1, std::memory_order_seq_cst);
    uint32_t rem;
    while ((rem = active_workers_.load(std::memory_order_seq_cst)) != 0) {
        g_tp_futex_waits.fetch_add(1, std::memory_order_relaxed);
        pal::futex_wait(reinterpret_cast<volatile uint32_t*>(&active_workers_), rem);
    }
    master_waiting_.store(0, std::memory_order_relaxed);
}


void threadpool_stats(uint64_t* dispatches, uint64_t* futex_waits) noexcept {
    if (dispatches) *dispatches = g_tp_dispatches.load(std::memory_order_relaxed);
    if (futex_waits) *futex_waits = g_tp_futex_waits.load(std::memory_order_relaxed);
}

} // namespace moksha

