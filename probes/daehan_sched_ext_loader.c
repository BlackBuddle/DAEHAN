// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
// Userspace read-only DHARB001 SHM consumer & sched_ext loader boundary (never invokes sudo).

#include <errno.h>
#include <fcntl.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#if defined(_WIN32)
#include <io.h>
#define DAEHAN_OPEN_RO(p) _open((p), _O_RDONLY | _O_BINARY)
#define DAEHAN_READ(fd, buf, n) _read((fd), (buf), (unsigned int)(n))
#define DAEHAN_CLOSE(fd) _close((fd))
#else
#include <unistd.h>
#define DAEHAN_OPEN_RO(p) open((p), O_RDONLY)
#define DAEHAN_READ(fd, buf, n) read((fd), (buf), (n))
#define DAEHAN_CLOSE(fd) close((fd))
#endif

#define DAEHAN_ARBITER_SHM_SIZE    64u
#define DAEHAN_ARBITER_SHM_VERSION 1u
#define DAEHAN_ARBITER_CRC_OFFSET  60u

struct daehan_arbiter_shm_frame {
    uint8_t  magic[8];
    uint32_t version;
    uint32_t flags;
    uint64_t seq_write;
    uint16_t causal_scores_q8[4];
    int16_t  vram_target_delta_chunks;
    uint8_t  cpu_ai_core_pct;
    uint8_t  power_state;
    uint32_t lease_ttl_ms;
    uint64_t evicted_bytes_last_tick;
    uint8_t  reserved[12];
    uint32_t crc32c;
} __attribute__((aligned(64)));

_Static_assert(sizeof(struct daehan_arbiter_shm_frame) == 64, "ArbiterShmFrame must be 64 B");
_Static_assert(_Alignof(struct daehan_arbiter_shm_frame) == 64, "ArbiterShmFrame must align 64 B");
_Static_assert(offsetof(struct daehan_arbiter_shm_frame, magic) == 0, "magic offset");
_Static_assert(offsetof(struct daehan_arbiter_shm_frame, version) == 8, "version offset");
_Static_assert(offsetof(struct daehan_arbiter_shm_frame, flags) == 12, "flags offset");
_Static_assert(offsetof(struct daehan_arbiter_shm_frame, seq_write) == 16, "seq_write offset");
_Static_assert(offsetof(struct daehan_arbiter_shm_frame, causal_scores_q8) == 24, "scores offset");
_Static_assert(offsetof(struct daehan_arbiter_shm_frame, vram_target_delta_chunks) == 32, "delta offset");
_Static_assert(offsetof(struct daehan_arbiter_shm_frame, cpu_ai_core_pct) == 34, "cpu_pct offset");
_Static_assert(offsetof(struct daehan_arbiter_shm_frame, power_state) == 35, "power offset");
_Static_assert(offsetof(struct daehan_arbiter_shm_frame, lease_ttl_ms) == 36, "ttl offset");
_Static_assert(offsetof(struct daehan_arbiter_shm_frame, evicted_bytes_last_tick) == 40, "evict offset");
_Static_assert(offsetof(struct daehan_arbiter_shm_frame, reserved) == 48, "reserved offset");
_Static_assert(offsetof(struct daehan_arbiter_shm_frame, crc32c) == 60, "crc32c offset");

/* Pure C11 Castagnoli CRC32C matching daehan_contract::crc32c (poly 0x82F63B78). */
static uint32_t daehan_crc32c(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 1u) ? ((crc >> 1) ^ 0x82F63B78u) : (crc >> 1);
        }
    }
    return ~crc;
}

static uint16_t rd_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t rd_u64_le(const uint8_t *p) {
    return (uint64_t)rd_u32_le(p) | ((uint64_t)rd_u32_le(p + 4) << 32);
}

static int verify_shm_file(const char *path, struct daehan_arbiter_shm_frame *out) {
    int fd = DAEHAN_OPEN_RO(path);
    if (fd < 0) {
        fprintf(stderr, "error: cannot open '%s' read-only (errno=%d)\n", path, errno);
        return 2;
    }
    uint8_t buf[DAEHAN_ARBITER_SHM_SIZE];
    size_t got = 0;
    while (got < DAEHAN_ARBITER_SHM_SIZE) {
        long n = (long)DAEHAN_READ(fd, buf + got, DAEHAN_ARBITER_SHM_SIZE - got);
        if (n <= 0) {
            DAEHAN_CLOSE(fd);
            fprintf(stderr, "error: short read (%zu/64 bytes) from '%s'\n", got, path);
            return 3;
        }
        got += (size_t)n;
    }
    uint8_t extra = 0;
    if (DAEHAN_READ(fd, &extra, 1) > 0) {
        DAEHAN_CLOSE(fd);
        fprintf(stderr, "error: '%s' exceeds exact 64-byte frame size\n", path);
        return 4;
    }
    DAEHAN_CLOSE(fd);

    if (memcmp(buf, "DHARB001", 8) != 0) {
        fprintf(stderr, "error: invalid magic (expected DHARB001)\n");
        return 5;
    }
    uint32_t version = rd_u32_le(buf + 8);
    if (version != DAEHAN_ARBITER_SHM_VERSION) {
        fprintf(stderr, "error: unsupported version %u\n", version);
        return 6;
    }
    uint64_t seq = rd_u64_le(buf + 16);
    if ((seq & 1ULL) != 0ULL) {
        fprintf(stderr, "error: odd seq_write=%llu (writer active)\n", (unsigned long long)seq);
        return 7;
    }
    if (buf[34] > 100u) {
        fprintf(stderr, "error: cpu_ai_core_pct=%u > 100\n", (unsigned)buf[34]);
        return 8;
    }
    uint32_t stored_crc = rd_u32_le(buf + DAEHAN_ARBITER_CRC_OFFSET);
    uint32_t calc_crc = daehan_crc32c(buf, DAEHAN_ARBITER_CRC_OFFSET);
    if (stored_crc != calc_crc) {
        fprintf(stderr, "error: CRC32C mismatch (stored=0x%08x calc=0x%08x)\n", stored_crc, calc_crc);
        return 9;
    }
    memcpy(out->magic, buf, 8);
    out->version = version;
    out->flags = rd_u32_le(buf + 12);
    out->seq_write = seq;
    for (int i = 0; i < 4; ++i) {
        out->causal_scores_q8[i] = rd_u16_le(buf + 24 + i * 2);
    }
    out->vram_target_delta_chunks = (int16_t)rd_u16_le(buf + 32);
    out->cpu_ai_core_pct = buf[34];
    out->power_state = buf[35];
    out->lease_ttl_ms = rd_u32_le(buf + 36);
    out->evicted_bytes_last_tick = rd_u64_le(buf + 40);
    memcpy(out->reserved, buf + 48, 12);
    out->crc32c = stored_crc;
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 3 && strcmp(argv[1], "--verify-shm") == 0) {
        struct daehan_arbiter_shm_frame frame;
        int rc = verify_shm_file(argv[2], &frame);
        if (rc != 0) {
            return rc;
        }
        printf(
            "DHARB001 OK seq=%llu flags=0x%x delta=%d cpu_pct=%u power=%u ttl_ms=%u crc=0x%08x\n",
            (unsigned long long)frame.seq_write,
            frame.flags,
            (int)frame.vram_target_delta_chunks,
            (unsigned)frame.cpu_ai_core_pct,
            (unsigned)frame.power_state,
            frame.lease_ttl_ms,
            frame.crc32c
        );
        return 0;
    }
    if (argc >= 2 && strcmp(argv[1], "--attach") == 0) {
#if !defined(_WIN32)
        if (geteuid() != 0) {
            fprintf(stderr, "refused: --attach requires manual CAP_BPF/root authorization\n");
            return 13;
        }
#endif
        fprintf(stderr, "refused: sched_ext BPF kernel attach requires Linux 6.12+ libbpf host\n");
        return 14;
    }
    fprintf(stderr, "usage: %s --verify-shm <arbiter.shm> | --attach <arbiter.shm>\n", argv[0]);
    return 1;
}
