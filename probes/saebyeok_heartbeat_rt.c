/* SPDX-License-Identifier: Apache-2.0 */
/*
 * SAEBYEOK P1 Native Static-Allocation Real-Time Heartbeat Daemon (C11)
 *
 * Zero heap allocation in hot loop, zero GC, zero fork(), absolute monotonic deadline
 * via clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, ...).
 *
 * Build:
 *   gcc -std=c11 -O2 -Wall -Wextra -Werror probes/saebyeok_heartbeat_rt.c -o target/release/saebyeok_heartbeat_rt
 *
 * Usage:
 *   saebyeok_heartbeat_rt --hz 10 --max-ticks 100 --measure-jitter
 */

#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MIN_HZ 1.0
#define MAX_HZ 100.0
#define NS_PER_SEC 1000000000LL
#define MAX_JITTER_SAMPLES 4096

static volatile sig_atomic_t g_stop = 0;

static void handle_sig(int sig) {
    (void)sig;
    g_stop = 1;
}

static int64_t timespec_to_ns(const struct timespec *ts) {
    return (int64_t)ts->tv_sec * NS_PER_SEC + (int64_t)ts->tv_nsec;
}

static struct timespec ns_to_timespec(int64_t ns) {
    struct timespec ts;
    ts.tv_sec = (time_t)(ns / NS_PER_SEC);
    ts.tv_nsec = (long)(ns % NS_PER_SEC);
    return ts;
}

static int cmp_i64(const void *a, const void *b) {
    int64_t va = *(const int64_t *)a;
    int64_t vb = *(const int64_t *)b;
    return (va > vb) - (va < vb);
}

int main(int argc, char **argv) {
    double hz = 10.0;
    uint64_t max_ticks = 0;
    bool measure_jitter = false;
    bool quiet = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--hz") == 0 && i + 1 < argc) {
            char *endp = NULL;
            const char *raw = argv[++i];
            errno = 0;
            hz = strtod(raw, &endp);
            if (errno != 0 || endp == raw || *endp != '\0') {
                fprintf(stderr, "SAEBYEOK_HB_RT_ERROR: invalid --hz '%s'\n", raw);
                return 2;
            }
        } else if (strcmp(argv[i], "--max-ticks") == 0 && i + 1 < argc) {
            char *endp = NULL;
            const char *raw = argv[++i];
            if (raw[0] == '\0' || !isdigit((unsigned char)raw[0])) {
                fprintf(stderr, "SAEBYEOK_HB_RT_ERROR: invalid --max-ticks '%s'\n", raw);
                return 2;
            }
            errno = 0;
            max_ticks = strtoull(raw, &endp, 10);
            if (errno != 0 || endp == raw || *endp != '\0') {
                fprintf(stderr, "SAEBYEOK_HB_RT_ERROR: invalid --max-ticks '%s'\n", raw);
                return 2;
            }
        } else if (strcmp(argv[i], "--measure-jitter") == 0) {
            measure_jitter = true;
        } else if (strcmp(argv[i], "--quiet") == 0) {
            quiet = true;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printf("Usage: saebyeok_heartbeat_rt [--hz 1..100] [--max-ticks N] [--measure-jitter] [--quiet]\n");
            return 0;
        } else {
            fprintf(stderr, "SAEBYEOK_HB_RT_ERROR: unknown argument '%s'\n", argv[i]);
            return 2;
        }
    }

    if (!isfinite(hz) || !(hz >= MIN_HZ && hz <= MAX_HZ)) {
        fprintf(stderr, "SAEBYEOK_HB_RT_ERROR: --hz must be finite in [1, 100]\n");
        return 2;
    }

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handle_sig;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    const int64_t period_ns = (int64_t)(NS_PER_SEC / hz);
    struct timespec now_ts;
    if (clock_gettime(CLOCK_MONOTONIC, &now_ts) != 0) {
        fprintf(stderr, "SAEBYEOK_HB_RT_ERROR: clock_gettime failed (errno=%d)\n", errno);
        return 1;
    }

    static int64_t jitter_ns_buf[MAX_JITTER_SAMPLES];
    size_t jitter_count = 0;
    int64_t max_jitter_ns = 0;

    int64_t next_deadline_ns = timespec_to_ns(&now_ts) + period_ns;
    uint32_t seq = 0;

    while (!g_stop) {
        struct timespec target = ns_to_timespec(next_deadline_ns);
        int rc;
        do {
            rc = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &target, NULL);
        } while (rc == EINTR && !g_stop);
        if (g_stop) {
            break;
        }
        if (rc != 0) {
            fprintf(stderr, "SAEBYEOK_HB_RT_ERROR: clock_nanosleep failed (rc=%d)\n", rc);
            return 1;
        }

        struct timespec wake_ts;
        clock_gettime(CLOCK_MONOTONIC, &wake_ts);
        int64_t wake_ns = timespec_to_ns(&wake_ts);
        int64_t jitter_ns = wake_ns - next_deadline_ns;
        if (jitter_ns < 0) {
            jitter_ns = -jitter_ns;
        }
        if (jitter_ns > max_jitter_ns) {
            max_jitter_ns = jitter_ns;
        }
        if (measure_jitter && jitter_count < MAX_JITTER_SAMPLES) {
            jitter_ns_buf[jitter_count++] = jitter_ns;
        }

        seq += 1;
        if (!quiet && !measure_jitter) {
            printf("{\"seq\":%" PRIu32 ",\"mono_ns\":%" PRId64 ",\"jitter_ns\":%" PRId64 ",\"source_id\":\"ai_gate\"}\n",
                   seq, wake_ns, jitter_ns);
            fflush(stdout);
        }

        if (max_ticks > 0 && (uint64_t)seq >= max_ticks) {
            break;
        }

        next_deadline_ns += period_ns;
        if (wake_ns > next_deadline_ns + period_ns) {
            int64_t missed = (wake_ns - next_deadline_ns) / period_ns;
            next_deadline_ns += missed * period_ns;
        }
    }

    if (measure_jitter && jitter_count > 0) {
        qsort(jitter_ns_buf, jitter_count, sizeof(int64_t), cmp_i64);
        int64_t p50 = jitter_ns_buf[jitter_count / 2];
        int64_t p99 = jitter_ns_buf[(jitter_count * 99) / 100];
        printf(
            "SAEBYEOK_HB_RT_JITTER samples=%zu hz=%.1f p50_us=%.1f p99_us=%.1f max_us=%.1f\n",
            jitter_count,
            hz,
            (double)p50 / 1000.0,
            (double)p99 / 1000.0,
            (double)max_jitter_ns / 1000.0
        );
    }
    return 0;
}
