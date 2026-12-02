#if defined(__ANDROID__)

// Android NDK shares Linux kernel syscalls (mmap, MADV_DONTNEED, PR_SET_VMA_ANON_NAME,
// seccomp-safe io_uring/pread64 LPE worker fallback, futex, /proc/meminfo) while keeping
// __ANDROID__ defined for Bionic libc / sched_setaffinity / Zygote seccomp compatibility.
#define MOKSHA_INCLUDE_LINUX_SUBSTRATE 1
#include "src/pal/pal_linux.cpp"
#undef MOKSHA_INCLUDE_LINUX_SUBSTRATE

#endif // __ANDROID__
