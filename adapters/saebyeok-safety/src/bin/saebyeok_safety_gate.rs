// SPDX-License-Identifier: Apache-2.0
//! Isolated Reject-First Safety Gate CLI/IPC Boundary (`saebyeok-safety-gate`).
//!
//! Accepts a single velocity proposal + telemetry bounds via CLI flags (or `--selftest`) and
//! runs `evaluate_motion_aoi_gate` + `EnvelopeGuard::validate_twist_proposal` + `FlightRecorder`.
//! Zero external crates, `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::env;

use saebyeok_safety::{
    evaluate_motion_aoi_gate, CoordFrame, EnvelopeGuard, Meters, MetersPerSec, MetersPerSecSq,
    MotionAoiInput, MotionAoiParams, Radians, RadiansPerSec, RadiansPerSecSq, SafetyEnvelope,
    TimestampMonoNs, TwistProposal,
};

fn default_envelope() -> SafetyEnvelope {
    SafetyEnvelope {
        v_max: MetersPerSec::try_positive(1.5).unwrap(),
        omega_max: RadiansPerSec::try_positive(1.2).unwrap(),
        v_wheel_max: MetersPerSec::try_positive(1.6).unwrap(),
        wheel_track_b: Meters::try_positive(0.5).unwrap(),
        a_brake: MetersPerSecSq::try_positive(2.5).unwrap(),
        d_margin: Meters::try_non_negative(0.30).unwrap(),
        clamp_tolerance_ratio: 0.02,
        motor_temp_derate_c: 75.0,
        motor_temp_stop_c: 85.0,
        allow_missing_motor_temp: false,
    }
}

fn default_aoi_params() -> MotionAoiParams {
    MotionAoiParams {
        v_max: MetersPerSec::try_positive(1.5).unwrap(),
        a_max: MetersPerSecSq::try_positive(2.0).unwrap(),
        omega_max: RadiansPerSec::try_positive(1.2).unwrap(),
        alpha_max: RadiansPerSecSq::try_positive(2.0).unwrap(),
        v_obs_max: MetersPerSec::try_non_negative(0.5).unwrap(),
        l_ref: Meters::try_non_negative(0.5).unwrap(),
        pos_sigma_bound: Meters::try_non_negative(0.05).unwrap(),
        d_margin: Meters::try_positive(0.50).unwrap(),
        theta_margin: Radians::try_positive(0.26).unwrap(),
    }
}

fn parse_f64_arg(flag: &str, raw: &str) -> f64 {
    match raw.parse::<f64>() {
        Ok(v) if v.is_finite() => v,
        _ => {
            eprintln!("{{\"accepted\":false,\"error\":\"invalid_number\",\"flag\":\"{flag}\"}}");
            std::process::exit(2);
        }
    }
}

fn parse_u64_arg(flag: &str, raw: &str) -> u64 {
    match raw.parse::<u64>() {
        Ok(v) => v,
        Err(_) => {
            eprintln!("{{\"accepted\":false,\"error\":\"invalid_uint\",\"flag\":\"{flag}\"}}");
            std::process::exit(2);
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() == 2 && (args[1] == "--help" || args[1] == "-h") {
        println!(
            "Usage: saebyeok-safety-gate --v <MPS> --omega <RPS> --d-obs <M> --dt-ms <MS> --motor-temp-c <C> [--observed-v <MPS>] [--observed-omega <RPS>]"
        );
        return;
    }

    let mut v_cmd: Option<f64> = None;
    let mut omega_cmd: Option<f64> = None;
    let mut obs_v: Option<f64> = None;
    let mut obs_omega: Option<f64> = None;
    let mut d_obs: Option<f64> = None;
    let mut dt_ms: Option<u64> = None;
    let mut motor_temp_c: Option<f64> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--v" if i + 1 < args.len() => {
                i += 1;
                v_cmd = Some(parse_f64_arg("--v", &args[i]));
            }
            "--omega" if i + 1 < args.len() => {
                i += 1;
                omega_cmd = Some(parse_f64_arg("--omega", &args[i]));
            }
            "--observed-v" if i + 1 < args.len() => {
                i += 1;
                obs_v = Some(parse_f64_arg("--observed-v", &args[i]));
            }
            "--observed-omega" if i + 1 < args.len() => {
                i += 1;
                obs_omega = Some(parse_f64_arg("--observed-omega", &args[i]));
            }
            "--d-obs" if i + 1 < args.len() => {
                i += 1;
                d_obs = Some(parse_f64_arg("--d-obs", &args[i]));
            }
            "--dt-ms" if i + 1 < args.len() => {
                i += 1;
                dt_ms = Some(parse_u64_arg("--dt-ms", &args[i]));
            }
            "--motor-temp-c" if i + 1 < args.len() => {
                i += 1;
                motor_temp_c = Some(parse_f64_arg("--motor-temp-c", &args[i]));
            }
            other => {
                eprintln!("{{\"accepted\":false,\"error\":\"unknown_arg\",\"detail\":\"{other}\"}}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let (Some(v_raw), Some(w_raw), Some(dt_ms_val)) = (v_cmd, omega_cmd, dt_ms) else {
        eprintln!("{{\"accepted\":false,\"error\":\"missing_required_args\"}}");
        std::process::exit(2);
    };

    let Ok(v_si) = MetersPerSec::try_new(v_raw) else {
        println!("{{\"accepted\":false,\"error\":\"NonFiniteOrSubnormal\"}}");
        std::process::exit(1);
    };
    let Ok(w_si) = RadiansPerSec::try_new(w_raw) else {
        println!("{{\"accepted\":false,\"error\":\"NonFiniteOrSubnormal\"}}");
        std::process::exit(1);
    };
    let obs_v_si = match obs_v {
        Some(v) => match MetersPerSec::try_new(v) {
            Ok(m) => Some(m),
            Err(e) => {
                println!("{{\"accepted\":false,\"error\":\"{e:?}\"}}");
                std::process::exit(1);
            }
        },
        None => None,
    };
    let obs_w_si = match obs_omega {
        Some(w) => match RadiansPerSec::try_new(w) {
            Ok(r) => Some(r),
            Err(e) => {
                println!("{{\"accepted\":false,\"error\":\"{e:?}\"}}");
                std::process::exit(1);
            }
        },
        None => None,
    };
    let d_obs_si = match d_obs {
        Some(d) => match Meters::try_non_negative(d) {
            Ok(m) => Some(m),
            Err(e) => {
                println!("{{\"accepted\":false,\"error\":\"{e:?}\"}}");
                std::process::exit(1);
            }
        },
        None => None,
    };

    let Some(dt_ns) = dt_ms_val.checked_mul(1_000_000) else {
        println!("{{\"accepted\":false,\"stage\":\"aoi\",\"error\":\"InvalidDomain\"}}");
        std::process::exit(1);
    };
    let base_ns: u64 = 1_000_000_000;
    let Some(now_ns) = base_ns.checked_add(dt_ns) else {
        println!("{{\"accepted\":false,\"stage\":\"aoi\",\"error\":\"InvalidDomain\"}}");
        std::process::exit(1);
    };
    let Some(exp_ns) = now_ns.checked_add(500_000_000) else {
        println!("{{\"accepted\":false,\"stage\":\"aoi\",\"error\":\"InvalidDomain\"}}");
        std::process::exit(1);
    };
    let t0 = TimestampMonoNs::new(base_ns);
    let now = TimestampMonoNs::new(now_ns);
    let aoi_in = MotionAoiInput {
        obs_mono_ns: t0,
        now_mono_ns: now,
        infer_latency_ns: 0,
        observed_v: obs_v_si,
        observed_omega: obs_w_si,
    };
    let aoi_out = match evaluate_motion_aoi_gate(&default_aoi_params(), &aoi_in) {
        Ok(o) => o,
        Err(e) => {
            println!("{{\"accepted\":false,\"stage\":\"aoi\",\"error\":\"{e:?}\"}}");
            std::process::exit(1);
        }
    };

    let mut guard = EnvelopeGuard::new(default_envelope()).expect("valid default envelope");
    let proposal = TwistProposal {
        seq: 1,
        frame: CoordFrame::BaseLink,
        v_cmd: v_si,
        omega_cmd: w_si,
        issued_mono_ns: t0,
        valid_until_mono_ns: TimestampMonoNs::new(exp_ns),
    };
    match guard.validate_twist_proposal(proposal, now, aoi_out.total_dt_s, d_obs_si, motor_temp_c) {
        Ok(validated) => {
            let p = validated.into_inner();
            println!(
                "{{\"accepted\":true,\"action\":\"{:?}\",\"v_mps\":{:.4},\"omega_rps\":{:.4},\"d_err_eff_m\":{:.4}}}",
                validated.action(),
                p.v_cmd.get(),
                p.omega_cmd.get(),
                aoi_out.d_err_eff_m,
            );
        }
        Err(e) => {
            println!("{{\"accepted\":false,\"stage\":\"envelope\",\"error\":\"{e:?}\"}}");
            std::process::exit(1);
        }
    }
}
