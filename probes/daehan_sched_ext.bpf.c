// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
// Deterministic minimal Linux sched_ext BPF policy skeleton reading the 64 B DHARB001
// ArbiterShmFrame from a single-entry BPF array map (0 neural math in kernel).

#include <stddef.h>
#include <stdint.h>

#define DAEHAN_ARBITER_SHM_VERSION 1u
#define FLAG_LEASE_PINNED          (1u << 0)
#define FLAG_SEAT0_HUMAN_ACTIVE    (1u << 1)
#define FLAG_HARD_FLOOR            (1u << 2)
#define FLAG_RT_ROBOT_ACTIVE       (1u << 3)
#define FLAG_POLICY_OVERRIDE       (1u << 4)

#define DSQ_AI_PINNED              0x44480001ULL
#define DSQ_SEAT0_UI               0x44480002ULL
#define DSQ_DEFAULT                0x44480003ULL

#define SLICE_UI_BURST_NS          2000000ULL   /* 2 ms light UI priority burst */
#define SLICE_AI_BASE_NS           4000000ULL   /* 4 ms baseline AI quantum */
#define SLICE_DEFAULT_NS           5000000ULL   /* 5 ms general quantum */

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

struct daehan_scx_decision {
    uint64_t dsq_id;
    uint64_t slice_ns;
    uint8_t  pin_avx512_pcore;
};

/* Pure deterministic O(1) scheduling rule shared by BPF enqueue hook & host verification. */
static __inline struct daehan_scx_decision daehan_scx_route_task(
    const struct daehan_arbiter_shm_frame *cfg,
    uint8_t is_ai_worker,
    uint8_t is_seat0_ui_task
) {
    struct daehan_scx_decision out = { DSQ_DEFAULT, SLICE_DEFAULT_NS, 0u };
    if (!cfg || cfg->version != DAEHAN_ARBITER_SHM_VERSION || (cfg->seq_write & 1ULL) != 0ULL) {
        return out;
    }
    if (is_seat0_ui_task && (cfg->flags & FLAG_SEAT0_HUMAN_ACTIVE)) {
        out.dsq_id = DSQ_SEAT0_UI;
        out.slice_ns = SLICE_UI_BURST_NS;
        out.pin_avx512_pcore = 0u;
        return out;
    }
    if (is_ai_worker && (cfg->flags & (FLAG_LEASE_PINNED | FLAG_RT_ROBOT_ACTIVE))) {
        uint64_t pct = cfg->cpu_ai_core_pct <= 100u ? (uint64_t)cfg->cpu_ai_core_pct : 100u;
        out.dsq_id = DSQ_AI_PINNED;
        out.slice_ns = SLICE_AI_BASE_NS + (pct * 40000ULL);
        out.pin_avx512_pcore = 1u;
        return out;
    }
    return out;
}

#ifdef __BPF__
#include <bpf/bpf_helpers.h>

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, uint32_t);
    __type(value, struct daehan_arbiter_shm_frame);
} arbiter_cfg_map SEC(".maps");

SEC("struct_ops/daehan_scx_enqueue")
int daehan_scx_enqueue(uint32_t is_ai_worker, uint32_t is_seat0_ui_task) {
    uint32_t key = 0;
    const struct daehan_arbiter_shm_frame *cfg = bpf_map_lookup_elem(&arbiter_cfg_map, &key);
    struct daehan_scx_decision d = daehan_scx_route_task(
        cfg, (uint8_t)(is_ai_worker != 0), (uint8_t)(is_seat0_ui_task != 0)
    );
    return (int)(d.dsq_id & 0xFFu);
}

char _license[] SEC("license") = "GPL";
#endif
