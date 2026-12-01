#if defined(__ANDROID__)

// Android NDK shares Linux kernel syscalls (mmap, MADV_DONTNEED, io_uring/pread, futex, /proc/meminfo)
// while keeping __ANDROID__ defined for Bionic libc / sched_setaffinity compatibility.
#define MOKSHA_INCLUDE_LINUX_SUBSTRATE 1
#include "src/pal/pal_linux.cpp"
#undef MOKSHA_INCLUDE_LINUX_SUBSTRATE

#endif // __ANDROID__
