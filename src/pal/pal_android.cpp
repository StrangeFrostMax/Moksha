#if defined(__ANDROID__)

// Android NDK shares the Linux syscall/POSIX substrate (mmap, MADV_DONTNEED, pread, futex, /proc/meminfo)
// with mobile lmkd trim hooks exposed through moksha_trim_memory().
#define MOKSHA_BUILDING_ANDROID_PAL 1
#undef __ANDROID__
#include "src/pal/pal_linux.cpp"
#define __ANDROID__ 1

#endif // __ANDROID__
