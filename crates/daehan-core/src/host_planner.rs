// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure zero-I/O cross-PC execution planner (`plan_host_execution`) and anti-self-loop
//! non-NVIDIA companion `/health` identity verifier (`docs/INVARIANTS.md` Clauses 8 & 16;
//! `#![forbid(unsafe_code)]`, `0` OS/socket/FS imports).

use daehan_contract::{
    CpuIsaTier, GpuDeviceSummary, GpuVendorKind, HippocampusTier, HostProfile, ModelArchSpec,
    WeightQuantKind,
};

use crate::general_90tps::compute_free_vram_floor_mib;
use crate::json_mini::{parse_json, JsonValue};

/// Reserved live `daehan-openai` loopback port (`127.0.0.1:8080`) — unconditionally excluded from companion probing.
pub const DAEHAN_RESERVED_OPENAI_PORT: u16 = 8080;
/// Reserved `daehanctl-bridge` loopback port (`127.0.0.1:8088`) — unconditionally excluded from companion probing.
pub const DAEHAN_RESERVED_BRIDGE_PORT: u16 = 8088;
/// Standard loopback `Ollama` companion port (`127.0.0.1:11434`).
pub const DEFAULT_OLLAMA_COMPANION_PORT: u16 = 11_434;
/// Standard non-colliding `llama-server` companion port (`127.0.0.1:8081`).
pub const DEFAULT_LLAMA_SERVER_COMPANION_PORT: u16 = 8081;
/// Minimum discrete NVIDIA VRAM capacity eligible for `NativeCudaHeterogeneous` (`2,048 MiB`).
pub const MIN_CUDA_HETEROGENEOUS_VRAM_MIB: u64 = 2048;
/// Maximum fraction of `ram_available_mib` budgeted for CPU-SIMD workers (`70%`, `spec.md` §2.2).
pub const MAX_CPU_SIMD_RAM_AVAIL_PCT: u64 = 70;

mod contract_ext {
    pub const CHUNK_MIB_U64: u64 = 64;
}
use contract_ext::CHUNK_MIB_U64 as SIXTY_FOUR_MIB;

/// Verified local non-DAEHAN companion runtime flavor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VerifiedCompanionKind {
    Ollama,
    LlamaServer,
    GenericOpenAiCompanion,
}

impl VerifiedCompanionKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ollama => "ollama",
            Self::LlamaServer => "llama-server",
            Self::GenericOpenAiCompanion => "openai-companion",
        }
    }
}

/// Fail-closed verdict from anti-self-loop companion port + `/health` identity verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompanionVerifyVerdict {
    VerifiedCompanion {
        kind: VerifiedCompanionKind,
        base_url: String,
        server_version: String,
    },
    RejectedSelfLoopOrReservedPort {
        reason: &'static str,
    },
    RejectedNonLoopbackHost,
    RejectedDaehanSelfIdentity,
    RejectedUnhealthyHttpStatus(u16),
    RejectedUnrecognizedIdentity,
}

impl CompanionVerifyVerdict {
    #[must_use]
    pub const fn is_verified(&self) -> bool {
        matches!(self, Self::VerifiedCompanion { .. })
    }
}

/// Selected compute execution backend plan produced by [`plan_host_execution`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ComputeBackendPlan {
    /// NVIDIA CUDA (`cc_major >= 7`, `vram_total_mib >= 2048`) heterogeneous GPU `W4` trunk +
    /// `64 MiB`-chunked `4-bit` expert cache + multi-core CPU SIMD cold pool.
    NativeCudaHeterogeneous {
        gpu_index: u32,
        sm_arch: u32,
        vram_total_mib: u64,
        vram_free_floor_mib: u64,
        vram_usable_budget_mib: u64,
        trunk_quant: WeightQuantKind,
        expert_quant: WeightQuantKind,
        estimated_trunk_mib: u64,
        expert_cache_chunks_64mib: usize,
        slots_per_chunk: usize,
        resident_expert_slots: usize,
        stream_ffn_from_mmap: bool,
        cpu_cold_worker_threads: u32,
        cpu_simd_isa: CpuIsaTier,
    },
    /// Zero-dGPU (`0 GiB` VRAM / iGPU-only / unverified non-NVIDIA fallback) pure multi-core
    /// row-striped unified `4-bit` integer SIMD execution inside air-gapped `daehand`.
    NativeCpuSimd {
        isa: CpuIsaTier,
        worker_threads: u32,
        ram_budget_mib: u64,
        weight_quant: WeightQuantKind,
    },
    /// Non-NVIDIA discrete GPU (`AmdRocm`, `IntelXe`, `AppleMetal`) routed via `daehanctl` to a
    /// verified non-DAEHAN local companion server (`!= :8080`, `!= :8088`, `!= --bind`).
    AutoExternalCompanion {
        companion_kind: VerifiedCompanionKind,
        companion_base_url: String,
        gpu_vendor: GpuVendorKind,
        fallback_cpu_isa: CpuIsaTier,
        fallback_ram_budget_mib: u64,
    },
}

/// Complete deterministic host execution plan (`U1-1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostExecutionPlan {
    pub compute_plan: ComputeBackendPlan,
    pub hippocampus_tier: HippocampusTier,
    pub headless_pointer_actuation_blocked: bool,
    pub candidate_companion_probe_urls: Vec<String>,
    pub cpu_ram_ceiling_mib: u64,
}

/// Parse `(host_lower, port)` from an `http://host:port[/...]` or `host:port` endpoint string.
#[must_use]
pub fn parse_endpoint_host_port(raw: &str) -> Option<(String, u16)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let without_scheme = if let Some(rest) = trimmed.strip_prefix("http://") {
        rest
    } else if trimmed.contains("://") {
        // Non-HTTP (e.g. https:// external cloud) is not a loopback companion endpoint.
        return None;
    } else {
        trimmed
    };
    let authority = without_scheme.split('/').next()?;
    if authority.is_empty() {
        return None;
    }
    if let Some(bracketed) = authority.strip_prefix('[') {
        let (ipv6, after) = bracketed.split_once(']')?;
        let port_str = after.strip_prefix(':')?;
        let port = port_str.parse::<u16>().ok()?;
        if port == 0 {
            return None;
        }
        return Some((format!("[{}]", ipv6.to_ascii_lowercase()), port));
    }
    let (host, port_str) = authority.rsplit_once(':')?;
    if host.is_empty() || host.contains(':') {
        return None;
    }
    let port = port_str.parse::<u16>().ok()?;
    if port == 0 {
        return None;
    }
    Some((host.to_ascii_lowercase(), port))
}

#[must_use]
fn is_loopback_host(host_lower: &str) -> bool {
    matches!(
        host_lower,
        "127.0.0.1" | "[::1]" | "localhost" | "127.0.0.2"
    )
}

/// True if `candidate_url` targets a reserved DAEHAN port (`8080`, `8088`), matches `self_bind_addr`,
/// fails parsing, or targets a non-loopback host (`spec.md` §2.2 anti-self-loop invariant).
#[must_use]
pub fn is_excluded_daehan_companion_endpoint(
    candidate_url: &str,
    self_bind_addr: Option<&str>,
) -> bool {
    let Some((host, port)) = parse_endpoint_host_port(candidate_url) else {
        return true;
    };
    if !is_loopback_host(&host) {
        return true;
    }
    if port == DAEHAN_RESERVED_OPENAI_PORT || port == DAEHAN_RESERVED_BRIDGE_PORT {
        return true;
    }
    if let Some(bind_raw) = self_bind_addr {
        if let Some((_, self_port)) = parse_endpoint_host_port(bind_raw) {
            if port == self_port {
                return true;
            }
        } else if let Ok(only_port) = bind_raw.trim().parse::<u16>() {
            if port == only_port {
                return true;
            }
        }
    }
    false
}

/// Pure zero-I/O validator for a companion `/health` or `/api/version` HTTP response (`spec.md` §2.2).
///
/// 1. Unconditionally blocks `:8080`, `:8088`, `self_bind_addr`, and non-loopback hosts.
/// 2. Rejects any header or JSON payload advertising DAEHAN (`X-Daehan-Server`, `"server":"daehanctl"`,
///    `"owned_by":"daehan"`, `"daehand"`, `"daehan-gated"`).
/// 3. Requires HTTP `200` and a recognizable non-DAEHAN companion JSON payload (`Ollama` `version` or
///    `llama-server` `status: "ok"` / `slots_idle` / explicit non-DAEHAN `server`).
#[must_use]
pub fn verify_non_daehan_companion_identity(
    candidate_url: &str,
    self_bind_addr: Option<&str>,
    http_status: u16,
    headers: &[(&str, &str)],
    body: &str,
) -> CompanionVerifyVerdict {
    let Some((host, port)) = parse_endpoint_host_port(candidate_url) else {
        return CompanionVerifyVerdict::RejectedSelfLoopOrReservedPort {
            reason: "unparseable or non-http companion URL",
        };
    };
    if !is_loopback_host(&host) {
        return CompanionVerifyVerdict::RejectedNonLoopbackHost;
    }
    if port == DAEHAN_RESERVED_OPENAI_PORT || port == DAEHAN_RESERVED_BRIDGE_PORT {
        return CompanionVerifyVerdict::RejectedSelfLoopOrReservedPort {
            reason: "reserved DAEHAN loopback port (8080/8088) excluded",
        };
    }
    if let Some(bind_raw) = self_bind_addr {
        if let Some((_, self_port)) = parse_endpoint_host_port(bind_raw) {
            if port == self_port {
                return CompanionVerifyVerdict::RejectedSelfLoopOrReservedPort {
                    reason: "candidate port collides with daehanctl --bind port",
                };
            }
        }
    }

    for &(h_name, h_val) in headers {
        if h_name.eq_ignore_ascii_case("x-daehan-server")
            || h_name.to_ascii_lowercase().starts_with("x-daehan-")
            || h_val.to_ascii_lowercase().contains("daehan")
        {
            return CompanionVerifyVerdict::RejectedDaehanSelfIdentity;
        }
    }

    let body_lower = body.to_ascii_lowercase();
    if body_lower.contains("daehanctl")
        || body_lower.contains("\"daehan\"")
        || body_lower.contains("daehand")
        || body_lower.contains("daehan-gated")
    {
        return CompanionVerifyVerdict::RejectedDaehanSelfIdentity;
    }

    if http_status != 200 {
        return CompanionVerifyVerdict::RejectedUnhealthyHttpStatus(http_status);
    }

    let Ok(JsonValue::Object(map)) = parse_json(body) else {
        return CompanionVerifyVerdict::RejectedUnrecognizedIdentity;
    };

    if let Some(srv) = map.get("server").and_then(JsonValue::as_str) {
        if srv.to_ascii_lowercase().contains("daehan") {
            return CompanionVerifyVerdict::RejectedDaehanSelfIdentity;
        }
    }
    if let Some(owner) = map.get("owned_by").and_then(JsonValue::as_str) {
        if owner.to_ascii_lowercase().contains("daehan") {
            return CompanionVerifyVerdict::RejectedDaehanSelfIdentity;
        }
    }

    let base_url = format!("http://{host}:{port}");
    // 1. Ollama `/api/version` returns `{"version":"0.x.y"}`
    if let Some(ver) = map.get("version").and_then(JsonValue::as_str) {
        if !ver.trim().is_empty() {
            return CompanionVerifyVerdict::VerifiedCompanion {
                kind: VerifiedCompanionKind::Ollama,
                base_url,
                server_version: ver.to_owned(),
            };
        }
    }
    // 2. llama.cpp `llama-server` `/health` returns `{"status":"ok", ...}` (or `slots_idle`)
    if let Some(status) = map.get("status").and_then(JsonValue::as_str) {
        if status.eq_ignore_ascii_case("ok") {
            let ver = map
                .get("server")
                .and_then(JsonValue::as_str)
                .unwrap_or("llama-server")
                .to_owned();
            let kind = if map.contains_key("slots_idle")
                || ver.to_ascii_lowercase().contains("llama")
                || port == DEFAULT_LLAMA_SERVER_COMPANION_PORT
            {
                VerifiedCompanionKind::LlamaServer
            } else {
                VerifiedCompanionKind::GenericOpenAiCompanion
            };
            return CompanionVerifyVerdict::VerifiedCompanion {
                kind,
                base_url,
                server_version: ver,
            };
        }
    }

    CompanionVerifyVerdict::RejectedUnrecognizedIdentity
}

/// Build non-colliding loopback companion probe candidate URLs excluding `:8080`, `:8088`, and `self_bind_addr`.
#[must_use]
pub fn default_companion_probe_urls(
    explicit_companion_url: Option<&str>,
    self_bind_addr: Option<&str>,
) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(custom) = explicit_companion_url {
        if !is_excluded_daehan_companion_endpoint(custom, self_bind_addr) {
            if let Some((h, p)) = parse_endpoint_host_port(custom) {
                out.push(format!("http://{h}:{p}"));
            }
        }
    }
    for default_url in [
        format!("http://127.0.0.1:{DEFAULT_OLLAMA_COMPANION_PORT}"),
        format!("http://127.0.0.1:{DEFAULT_LLAMA_SERVER_COMPANION_PORT}"),
    ] {
        if !is_excluded_daehan_companion_endpoint(&default_url, self_bind_addr)
            && !out.contains(&default_url)
        {
            out.push(default_url);
        }
    }
    out
}

fn compute_cpu_ram_budget_mib(host: &HostProfile) -> u64 {
    let avail = if host.ram_available_mib > 0 {
        host.ram_available_mib.min(host.ram_total_mib.max(host.ram_available_mib))
    } else {
        host.ram_total_mib
    };
    ((avail.saturating_mul(MAX_CPU_SIMD_RAM_AVAIL_PCT)) / 100).max(256)
}

fn select_best_nvidia_cuda_gpu(gpus: &[GpuDeviceSummary]) -> Option<&GpuDeviceSummary> {
    gpus.iter()
        .filter(|g| {
            g.vendor.supports_native_ptx70() && g.vram_total_mib >= MIN_CUDA_HETEROGENEOUS_VRAM_MIB
        })
        .max_by_key(|g| (u8::from(!g.is_integrated), g.vram_total_mib, g.sm_or_cu_count))
}

fn select_non_nvidia_accelerator(gpus: &[GpuDeviceSummary]) -> Option<&GpuDeviceSummary> {
    gpus.iter()
        .filter(|g| g.vendor.is_non_nvidia_accelerator() && (!g.is_integrated || g.vram_total_mib >= 2048))
        .max_by_key(|g| (u8::from(!g.is_integrated), g.vram_total_mib, g.sm_or_cu_count))
}

/// Deterministic zero-I/O host execution planner (`U1-1`, `spec.md` §2.2) without companion state.
#[must_use]
pub fn plan_host_execution(
    host: &HostProfile,
    arch: Option<&ModelArchSpec>,
) -> HostExecutionPlan {
    plan_host_execution_with_companion(host, arch, None, None, None)
}

/// Deterministic zero-I/O host execution planner (`U1-1`) incorporating `self_bind_addr`,
/// optional `--companion-url`, and verified non-DAEHAN companion `/health` proof.
#[must_use]
pub fn plan_host_execution_with_companion(
    host: &HostProfile,
    arch: Option<&ModelArchSpec>,
    self_bind_addr: Option<&str>,
    explicit_companion_url: Option<&str>,
    verified_companion: Option<&CompanionVerifyVerdict>,
) -> HostExecutionPlan {
    let hippocampus_tier = host.hippocampus_tier.enforce_fail_closed();
    let headless_pointer_actuation_blocked =
        host.display_server.is_headless() || host.monitors.is_empty();
    let cpu_ram_ceiling_mib = compute_cpu_ram_budget_mib(host);
    let worker_threads = host.physical_cores.max(1);
    let default_arch = ModelArchSpec::qwen4_35b_a3b();
    let spec = arch.unwrap_or(&default_arch);

    // 1. NVIDIA CUDA GPU (`cc_major >= 7`, `vram_total_mib >= 2048`)
    if let Some(gpu) = select_best_nvidia_cuda_gpu(&host.gpus) {
        let floor_mib = compute_free_vram_floor_mib(gpu.vram_total_mib as f64).ceil() as u64;
        let capacity_budget = gpu.vram_total_mib.saturating_sub(floor_mib);
        let usable_budget = if gpu.vram_free_mib > 0 && gpu.vram_free_mib < gpu.vram_total_mib {
            // Respect live free VRAM while never exceeding proportional total capacity ceiling.
            gpu.vram_free_mib
                .saturating_sub(floor_mib)
                .min(capacity_budget)
        } else {
            capacity_budget
        };

        let trunk_quant = spec.default_w4_trunk_quant();
        let expert_quant = spec.default_expert_quant();
        let estimated_trunk_mib = spec.estimate_w4_resident_trunk_vram_mib(trunk_quant);
        let slots_per_chunk = spec.expert_slots_per_64mib_chunk(expert_quant);
        let total_routed = spec.total_routed_experts();

        let (stream_ffn_from_mmap, expert_cache_chunks_64mib, resident_expert_slots) =
            if usable_budget < estimated_trunk_mib {
                // 2–6 GiB laptop dGPU: pin W4 attention/router within headroom and stream FFN via mmap.
                (true, 0usize, 0usize)
            } else if total_routed == 0 || slots_per_chunk == 0 {
                // Dense W4 model fits completely inside usable GPU VRAM budget.
                (false, 0usize, 0usize)
            } else {
                let remaining_for_cache_mib = usable_budget - estimated_trunk_mib;
                let max_needed_chunks = total_routed.div_ceil(slots_per_chunk);
                let affordable_chunks = (remaining_for_cache_mib / SIXTY_FOUR_MIB) as usize;
                let chunks = affordable_chunks.min(max_needed_chunks);
                let slots = chunks.saturating_mul(slots_per_chunk).min(total_routed);
                (false, chunks, slots)
            };

        return HostExecutionPlan {
            compute_plan: ComputeBackendPlan::NativeCudaHeterogeneous {
                gpu_index: gpu.device_index,
                sm_arch: gpu.vendor.nvidia_sm_arch().unwrap_or(70),
                vram_total_mib: gpu.vram_total_mib,
                vram_free_floor_mib: floor_mib,
                vram_usable_budget_mib: usable_budget,
                trunk_quant,
                expert_quant,
                estimated_trunk_mib,
                expert_cache_chunks_64mib,
                slots_per_chunk,
                resident_expert_slots,
                stream_ffn_from_mmap,
                cpu_cold_worker_threads: worker_threads,
                cpu_simd_isa: host.cpu_isa,
            },
            hippocampus_tier,
            headless_pointer_actuation_blocked,
            candidate_companion_probe_urls: Vec::new(),
            cpu_ram_ceiling_mib,
        };
    }

    // 2. Non-NVIDIA dGPU (`AmdRocm`, `IntelXe`, `AppleMetal`): probe non-self companions first
    if let Some(non_nv_gpu) = select_non_nvidia_accelerator(&host.gpus) {
        let candidate_urls = default_companion_probe_urls(explicit_companion_url, self_bind_addr);
        if let Some(CompanionVerifyVerdict::VerifiedCompanion {
            kind, base_url, ..
        }) = verified_companion
        {
            if !is_excluded_daehan_companion_endpoint(base_url, self_bind_addr) {
                return HostExecutionPlan {
                    compute_plan: ComputeBackendPlan::AutoExternalCompanion {
                        companion_kind: *kind,
                        companion_base_url: base_url.clone(),
                        gpu_vendor: non_nv_gpu.vendor.clone(),
                        fallback_cpu_isa: host.cpu_isa,
                        fallback_ram_budget_mib: cpu_ram_ceiling_mib,
                    },
                    hippocampus_tier,
                    headless_pointer_actuation_blocked,
                    candidate_companion_probe_urls: candidate_urls,
                    cpu_ram_ceiling_mib,
                };
            }
        }
        return HostExecutionPlan {
            compute_plan: ComputeBackendPlan::NativeCpuSimd {
                isa: host.cpu_isa,
                worker_threads,
                ram_budget_mib: cpu_ram_ceiling_mib,
                weight_quant: WeightQuantKind::Iq4Xs,
            },
            hippocampus_tier,
            headless_pointer_actuation_blocked,
            candidate_companion_probe_urls: candidate_urls,
            cpu_ram_ceiling_mib,
        };
    }

    // 3. Zero dGPU (`0 GiB` VRAM / iGPU-only) -> NativeCpuSimd inside air-gapped `daehand`
    HostExecutionPlan {
        compute_plan: ComputeBackendPlan::NativeCpuSimd {
            isa: host.cpu_isa,
            worker_threads,
            ram_budget_mib: cpu_ram_ceiling_mib,
            weight_quant: WeightQuantKind::Iq4Xs,
        },
        hippocampus_tier,
        headless_pointer_actuation_blocked,
        candidate_companion_probe_urls: Vec::new(),
        cpu_ram_ceiling_mib,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use daehan_contract::{DisplayServerKind, MonitorRect, HOST_PROFILE_SCHEMA_VERSION};

    fn make_host(
        gpus: Vec<GpuDeviceSummary>,
        cpu_isa: CpuIsaTier,
        display: DisplayServerKind,
        monitors: Vec<MonitorRect>,
        hippo: HippocampusTier,
    ) -> HostProfile {
        HostProfile {
            schema_version: HOST_PROFILE_SCHEMA_VERSION,
            os_family: "linux".to_owned(),
            cpu_isa,
            physical_cores: 8,
            logical_threads: 16,
            l3_cache_bytes: 16 * 1024 * 1024,
            ram_total_mib: 32_768,
            ram_available_mib: 24_000,
            gpus,
            display_server: display,
            monitors,
            hippocampus_tier: hippo,
        }
    }

    #[test]
    fn test_nvidia_48gib_12gib_4gib_and_0gib_cpu_simd_matrix() {
        let qwen4 = ModelArchSpec::qwen4_35b_a3b();

        // 1. 48 GiB NVIDIA GPU -> 100% 10,240 slots (256 chunks @ 40 slots/chunk) + >=12% floor
        let host_48 = make_host(
            vec![GpuDeviceSummary {
                device_index: 0,
                name: "RTX 6000 Ada".to_owned(),
                vendor: GpuVendorKind::NvidiaCuda {
                    cc_major: 8,
                    cc_minor: 9,
                    driver_cuda_version: 12_060,
                },
                vram_total_mib: 49_152,
                vram_free_mib: 49_152,
                sm_or_cu_count: 142,
                is_integrated: false,
            }],
            CpuIsaTier::Avx512VbmiVnni,
            DisplayServerKind::Headless,
            Vec::new(),
            HippocampusTier::VolatileRamOnly,
        );
        let plan_48 = plan_host_execution(&host_48, Some(&qwen4));
        assert!(plan_48.headless_pointer_actuation_blocked);
        match plan_48.compute_plan {
            ComputeBackendPlan::NativeCudaHeterogeneous {
                vram_free_floor_mib,
                slots_per_chunk,
                expert_cache_chunks_64mib,
                resident_expert_slots,
                stream_ffn_from_mmap,
                ..
            } => {
                assert!(vram_free_floor_mib >= 5898);
                assert_eq!(slots_per_chunk, 40);
                assert_eq!(expert_cache_chunks_64mib, 256);
                assert_eq!(resident_expert_slots, 10_240);
                assert!(!stream_ffn_from_mmap);
            }
            other => panic!("expected NativeCudaHeterogeneous, got {other:?}"),
        }

        // 2. 12 GiB NVIDIA GPU (`12,282 MiB`) -> 40 slots/chunk, >= 1,474 MiB floor, ~125..129 chunks
        let host_12 = make_host(
            vec![GpuDeviceSummary {
                device_index: 0,
                name: "RTX 4070 SUPER".to_owned(),
                vendor: GpuVendorKind::NvidiaCuda {
                    cc_major: 8,
                    cc_minor: 9,
                    driver_cuda_version: 12_060,
                },
                vram_total_mib: 12_282,
                vram_free_mib: 12_282,
                sm_or_cu_count: 56,
                is_integrated: false,
            }],
            CpuIsaTier::Avx512VbmiVnni,
            DisplayServerKind::Wayland {
                compositor: "mutter".to_owned(),
            },
            vec![MonitorRect {
                name: "DP-1".to_owned(),
                x: 0,
                y: 0,
                width: 2560,
                height: 1440,
                is_primary: true,
            }],
            HippocampusTier::VolatileRamOnly,
        );
        let plan_12 = plan_host_execution(&host_12, Some(&qwen4));
        assert!(!plan_12.headless_pointer_actuation_blocked);
        match plan_12.compute_plan {
            ComputeBackendPlan::NativeCudaHeterogeneous {
                vram_free_floor_mib,
                slots_per_chunk,
                expert_cache_chunks_64mib,
                resident_expert_slots,
                stream_ffn_from_mmap,
                ..
            } => {
                assert_eq!(vram_free_floor_mib, 1474);
                assert_eq!(slots_per_chunk, 40);
                assert!((120..=132).contains(&expert_cache_chunks_64mib));
                assert_eq!(resident_expert_slots, expert_cache_chunks_64mib * 40);
                assert!(!stream_ffn_from_mmap);
            }
            other => panic!("expected NativeCudaHeterogeneous, got {other:?}"),
        }

        // 3. 4 GiB laptop NVIDIA GPU (`4,096 MiB`) with 35B MoE -> 768 MiB floor; if trunk > 3328 or small cache
        let host_3g = make_host(
            vec![GpuDeviceSummary {
                device_index: 0,
                name: "RTX 3050 Laptop".to_owned(),
                vendor: GpuVendorKind::NvidiaCuda {
                    cc_major: 8,
                    cc_minor: 6,
                    driver_cuda_version: 12_040,
                },
                vram_total_mib: 3072,
                vram_free_mib: 3072,
                sm_or_cu_count: 16,
                is_integrated: false,
            }],
            CpuIsaTier::Avx2Fma,
            DisplayServerKind::Headless,
            Vec::new(),
            HippocampusTier::VolatileRamOnly,
        );
        let plan_3g = plan_host_execution(&host_3g, Some(&qwen4));
        match plan_3g.compute_plan {
            ComputeBackendPlan::NativeCudaHeterogeneous {
                vram_free_floor_mib,
                stream_ffn_from_mmap,
                expert_cache_chunks_64mib,
                ..
            } => {
                assert_eq!(vram_free_floor_mib, 768);
                assert!(stream_ffn_from_mmap);
                assert_eq!(expert_cache_chunks_64mib, 0);
            }
            other => panic!("expected laptop mmap streaming plan, got {other:?}"),
        }

        // 4. 0 GiB dGPU -> NativeCpuSimd <= 70% ram_available_mib
        let host_cpu = make_host(
            Vec::new(),
            CpuIsaTier::Avx2Fma,
            DisplayServerKind::Headless,
            Vec::new(),
            HippocampusTier::NocowFileArena {
                arena_path: "/state/hippo.arena".to_owned(),
                fs_type: "btrfs".to_owned(),
                nocow_verified: false,
                capacity_bytes: 256 * 1024 * 1024,
            },
        );
        let plan_cpu = plan_host_execution(&host_cpu, Some(&qwen4));
        assert_eq!(plan_cpu.hippocampus_tier, HippocampusTier::VolatileRamOnly);
        assert_eq!(
            plan_cpu.compute_plan,
            ComputeBackendPlan::NativeCpuSimd {
                isa: CpuIsaTier::Avx2Fma,
                worker_threads: 8,
                ram_budget_mib: 16_800,
                weight_quant: WeightQuantKind::Iq4Xs,
            }
        );
    }

    #[test]
    fn test_non_nvidia_companion_strictly_rejects_8080_8088_self_bind_and_daehan_headers() {
        assert!(is_excluded_daehan_companion_endpoint(
            "http://127.0.0.1:8080/health",
            None
        ));
        assert!(is_excluded_daehan_companion_endpoint(
            "http://127.0.0.1:8088/health",
            None
        ));
        assert!(is_excluded_daehan_companion_endpoint(
            "http://localhost:9099/health",
            Some("127.0.0.1:9099")
        ));
        assert!(is_excluded_daehan_companion_endpoint(
            "http://192.168.1.50:11434/api/version",
            None
        ));

        // Self-loop on :8080 MUST be rejected even with 200 OK
        assert!(matches!(
            verify_non_daehan_companion_identity(
                "http://127.0.0.1:8080/health",
                None,
                200,
                &[],
                r#"{"status":"ok"}"#
            ),
            CompanionVerifyVerdict::RejectedSelfLoopOrReservedPort { .. }
        ));

        // DAEHAN header or body on :8081 MUST be rejected
        assert_eq!(
            verify_non_daehan_companion_identity(
                "http://127.0.0.1:8081/health",
                Some("127.0.0.1:8088"),
                200,
                &[("X-Daehan-Server", "daehanctl/3.4")],
                r#"{"status":"ok"}"#
            ),
            CompanionVerifyVerdict::RejectedDaehanSelfIdentity
        );
        assert_eq!(
            verify_non_daehan_companion_identity(
                "http://127.0.0.1:8081/health",
                Some("127.0.0.1:8088"),
                200,
                &[],
                r#"{"status":"ok","server":"daehanctl"}"#
            ),
            CompanionVerifyVerdict::RejectedDaehanSelfIdentity
        );

        // Genuine Ollama on :11434 passes and activates AutoExternalCompanion on AMD host
        let verdict = verify_non_daehan_companion_identity(
            "http://127.0.0.1:11434/api/version",
            Some("127.0.0.1:8088"),
            200,
            &[("Content-Type", "application/json")],
            r#"{"version":"0.5.4"}"#,
        );
        assert!(verdict.is_verified());

        let amd_host = make_host(
            vec![GpuDeviceSummary {
                device_index: 0,
                name: "Radeon RX 7800 XT".to_owned(),
                vendor: GpuVendorKind::AmdRocm {
                    gfx_arch: "gfx1101".to_owned(),
                },
                vram_total_mib: 16_384,
                vram_free_mib: 15_000,
                sm_or_cu_count: 60,
                is_integrated: false,
            }],
            CpuIsaTier::Avx512F,
            DisplayServerKind::Headless,
            Vec::new(),
            HippocampusTier::VolatileRamOnly,
        );

        // Without verified companion -> falls back seamlessly to NativeCpuSimd
        let unverified_plan = plan_host_execution_with_companion(
            &amd_host,
            None,
            Some("127.0.0.1:8088"),
            Some("http://127.0.0.1:8080"),
            None,
        );
        assert!(matches!(
            unverified_plan.compute_plan,
            ComputeBackendPlan::NativeCpuSimd { .. }
        ));
        assert!(unverified_plan
            .candidate_companion_probe_urls
            .iter()
            .all(|u| !u.contains(":8080") && !u.contains(":8088")));

        // With verified Ollama companion -> selects AutoExternalCompanion
        let verified_plan = plan_host_execution_with_companion(
            &amd_host,
            None,
            Some("127.0.0.1:8088"),
            None,
            Some(&verdict),
        );
        assert!(matches!(
            verified_plan.compute_plan,
            ComputeBackendPlan::AutoExternalCompanion {
                companion_kind: VerifiedCompanionKind::Ollama,
                ..
            }
        ));
    }
}
