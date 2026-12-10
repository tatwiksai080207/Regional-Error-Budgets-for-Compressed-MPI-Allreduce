#ifndef WAVE_PROFILE_PROBE_H
#define WAVE_PROFILE_PROBE_H

#include <stdint.h>
#include <time.h>
#include <omp.h>

enum { CPR, DPR, HPR, WAIT, PROFILE_FIELDS, PROFILE_THREADS = 32 };
typedef struct __attribute__((aligned(64))) {
    double ms[PROFILE_FIELDS];
} profile_thread_t;
extern int profiling;
extern profile_thread_t profile_threads[PROFILE_THREADS];

static inline uint64_t profile_cpu_now(void) {
    if (!profiling) return 0;
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return (uint64_t)ts.tv_sec * 1000000000U + (uint64_t)ts.tv_nsec;
}

static inline void profile_cpu_end(int region, uint64_t start) {
    if (profiling) {
        uint64_t elapsed = profile_cpu_now() - start;
        profile_threads[omp_get_thread_num()].ms[region] += elapsed * 1e-6;
    }
}

#endif
