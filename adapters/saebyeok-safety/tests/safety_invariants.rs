// SPDX-License-Identifier: Apache-2.0
//! Exhaustive boundary, red-team, unit-confusion, and physics invariant tests for `saebyeok-safety`.

use core::f64::consts::PI;
use saebyeok_safety::{
    arbitrate_spec_width, evaluate_motion_aoi_gate, replay_flight_frames, BatterySample,
    CoordFrame, EnvelopeGuard, FlightFrame, FlightRecorder, GovernorFault, Meters, MetersPerSec,
    MetersPerSecSq, MotionAoiInput, MotionAoiParams, Radians, RadiansPerSec, RadiansPerSecSq,
    SafetyEnvelope, SafetyError, ThermalGovernorConfig, ThermalPowerGovernor, ThermalState,
    ThermalTelemetrySample, TimestampMonoNs, TriggerKind, TwistProposal, ValidationAction,
    FLIGHT_RING_CAPACITY,
};

fn default_aoi_params() -> MotionAoiParams {
    MotionAoiParams {
        v_max: MetersPerSec::try_positive(2.0).unwrap(),
        a_max: MetersPerSecSq::try_positive(2.0).unwrap(),
        omega_max: RadiansPerSec::try_positive(1.5).unwrap(),
        alpha_max: RadiansPerSecSq::try_positive(2.0).unwrap(),
        v_obs_max: MetersPerSec::try_non_negative(0.5).unwrap(),
        l_ref: Meters::try_non_negative(0.5).unwrap(),
        pos_sigma_bound: Meters::try_non_negative(0.05).unwrap(),
        d_margin: Meters::try_positive(0.50).unwrap(),
        theta_margin: Radians::try_positive(0.26).unwrap(),
    }
}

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

#[test]
fn si_newtypes_reject_nan_inf_subnormal_and_canonicalize_neg_zero() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::MIN_POSITIVE / 2.0] {
        assert_eq!(Meters::try_new(bad), Err(SafetyError::NonFiniteOrSubnormal));
        assert_eq!(MetersPerSec::try_new(bad), Err(SafetyError::NonFiniteOrSubnormal));
        assert_eq!(Radians::try_new(bad), Err(SafetyError::NonFiniteOrSubnormal));
        assert_eq!(RadiansPerSec::try_new(bad), Err(SafetyError::NonFiniteOrSubnormal));
        assert_eq!(MetersPerSecSq::try_new(bad), Err(SafetyError::NonFiniteOrSubnormal));
        assert_eq!(RadiansPerSecSq::try_new(bad), Err(SafetyError::NonFiniteOrSubnormal));
    }
    let nz = Meters::try_new(-0.0).unwrap();
    assert_eq!(nz.get().to_bits(), 0.0_f64.to_bits());
    assert_eq!(Meters::try_positive(0.0), Err(SafetyError::InvalidDomain));
    assert_eq!(Meters::try_non_negative(-0.001), Err(SafetyError::InvalidDomain));

    let wrapped = Radians::try_new(3.0 * PI).unwrap().wrap_pi();
    assert!((wrapped.get() - PI).abs() < 1e-12);
    let wrapped_neg = Radians::try_new(-PI).unwrap().wrap_pi();
    assert!((wrapped_neg.get() - PI).abs() < 1e-12);
}

#[test]
fn p3_aoi_catches_standing_acceleration_and_in_place_rotation_blindspots() {
    let params = default_aoi_params();

    // 1. Standing start (v=0, omega=0) with dt=0.8s: 0.5 * a_max * dt^2 = 0.64m > d_margin=0.50m
    //    Old `d_err = v * dt` falsely computed 0.0m!
    let standing_accel = MotionAoiInput {
        obs_mono_ns: TimestampMonoNs::new(1_000_000_000),
        now_mono_ns: TimestampMonoNs::new(1_600_000_000), // 0.6s AoI
        infer_latency_ns: 200_000_000,                    // 0.2s infer -> total 0.8s
        observed_v: Some(MetersPerSec::try_new(0.0).unwrap()),
        observed_omega: Some(RadiansPerSec::try_new(0.0).unwrap()),
    };
    let err = evaluate_motion_aoi_gate(&params, &standing_accel).unwrap_err();
    assert!(
        err == SafetyError::StaleHeadingUncertainty || err == SafetyError::StaleMotionUncertainty,
        "standing acceleration must fail closed, got {err:?}"
    );

    // 2. In-place rotation (v=0, omega=1.0 rad/s) with dt=0.25s: theta_err = 0.25 + 0.0625 = 0.3125 > 0.26 rad
    let spin_in_place = MotionAoiInput {
        obs_mono_ns: TimestampMonoNs::new(1_000_000_000),
        now_mono_ns: TimestampMonoNs::new(1_150_000_000),
        infer_latency_ns: 100_000_000,
        observed_v: Some(MetersPerSec::try_new(0.0).unwrap()),
        observed_omega: Some(RadiansPerSec::try_new(1.0).unwrap()),
    };
    assert_eq!(
        evaluate_motion_aoi_gate(&params, &spin_in_place),
        Err(SafetyError::StaleHeadingUncertainty)
    );
}

#[test]
fn p3_aoi_fail_closed_on_missing_velocity_and_retrograde_timestamp() {
    let params = default_aoi_params();

    // Retrograde / future observation timestamp -> immediate RetrogradeTimestamp
    let retro = MotionAoiInput {
        obs_mono_ns: TimestampMonoNs::new(2_000_000_000),
        now_mono_ns: TimestampMonoNs::new(1_999_999_999),
        infer_latency_ns: 10_000_000,
        observed_v: Some(MetersPerSec::try_new(0.1).unwrap()),
        observed_omega: Some(RadiansPerSec::try_new(0.0).unwrap()),
    };
    assert_eq!(
        evaluate_motion_aoi_gate(&params, &retro),
        Err(SafetyError::RetrogradeTimestamp)
    );

    // Missing velocity (`None`) with 0.2s delay substitutes v_max=2.0, omega_max=1.5 -> exceeds margins
    let missing_vel = MotionAoiInput {
        obs_mono_ns: TimestampMonoNs::new(1_000_000_000),
        now_mono_ns: TimestampMonoNs::new(1_100_000_000),
        infer_latency_ns: 100_000_000,
        observed_v: None,
        observed_omega: None,
    };
    assert_eq!(
        evaluate_motion_aoi_gate(&params, &missing_vel),
        Err(SafetyError::StaleHeadingUncertainty)
    );

    // Nominal fresh low-speed sample passes cleanly
    let nominal = MotionAoiInput {
        obs_mono_ns: TimestampMonoNs::new(1_000_000_000),
        now_mono_ns: TimestampMonoNs::new(1_050_000_000),
        infer_latency_ns: 50_000_000, // total 0.1s
        observed_v: Some(MetersPerSec::try_new(0.5).unwrap()),
        observed_omega: Some(RadiansPerSec::try_new(0.2).unwrap()),
    };
    let out = evaluate_motion_aoi_gate(&params, &nominal).unwrap();
    assert!((out.total_dt_s - 0.1).abs() < 1e-12);
    assert!(out.d_err_eff_m <= params.d_margin.get());
    assert!(out.theta_err_rad <= params.theta_margin.get());
}

#[test]
fn p2_rejects_unit_confusion_missing_obstacle_expiry_and_sequence_replay() {
    let mut guard = EnvelopeGuard::new(default_envelope()).unwrap();
    let t0 = TimestampMonoNs::new(10_000_000_000);
    let t_exp = TimestampMonoNs::new(10_500_000_000);
    let now = TimestampMonoNs::new(10_100_000_000);

    // 1. Unit confusion: LLM outputs 1500 (mm/s intended) -> MUST REJECT, never clamp to 1.5 m/s!
    let mm_per_sec_bug = TwistProposal {
        seq: 1,
        frame: CoordFrame::BaseLink,
        v_cmd: MetersPerSec::try_new(1500.0).unwrap(),
        omega_cmd: RadiansPerSec::try_new(0.0).unwrap(),
        issued_mono_ns: t0,
        valid_until_mono_ns: t_exp,
    };
    assert_eq!(
        guard.validate_twist_proposal(
            mm_per_sec_bug,
            now,
            0.1,
            Some(Meters::try_new(5.0).unwrap()),
            Some(45.0),
        ),
        Err(SafetyError::EnvelopeExceeded)
    );
    // Rejected proposal MUST NOT advance sequence state
    assert_eq!(guard.state().last_accepted_seq(), None);

    // 2. Missing obstacle telemetry (`None`) -> MUST REJECT (never treated as "no obstacle")
    let valid_cmd = TwistProposal {
        seq: 1,
        frame: CoordFrame::BaseLink,
        v_cmd: MetersPerSec::try_new(0.8).unwrap(),
        omega_cmd: RadiansPerSec::try_new(0.2).unwrap(),
        issued_mono_ns: t0,
        valid_until_mono_ns: t_exp,
    };
    assert_eq!(
        guard.validate_twist_proposal(valid_cmd, now, 0.1, None, Some(45.0)),
        Err(SafetyError::MissingObstacleTelemetry)
    );

    // 3. Disallowed frame (Map instead of BaseLink) -> MUST REJECT
    let wrong_frame = TwistProposal {
        frame: CoordFrame::Map,
        ..valid_cmd
    };
    assert_eq!(
        guard.validate_twist_proposal(
            wrong_frame,
            now,
            0.1,
            Some(Meters::try_new(3.0).unwrap()),
            Some(45.0),
        ),
        Err(SafetyError::DisallowedFrame)
    );

    // 4. Expired proposal -> MUST REJECT
    assert_eq!(
        guard.validate_twist_proposal(
            valid_cmd,
            TimestampMonoNs::new(10_500_000_001),
            0.1,
            Some(Meters::try_new(3.0).unwrap()),
            Some(45.0),
        ),
        Err(SafetyError::ProposalExpired)
    );

    // 5. Valid acceptance mints `Validated<TwistProposal>` and advances sequence
    let ok = guard
        .validate_twist_proposal(
            valid_cmd,
            now,
            0.1,
            Some(Meters::try_new(3.0).unwrap()),
            Some(45.0),
        )
        .unwrap();
    assert_eq!(ok.action(), ValidationAction::AcceptedAsIs);
    assert_eq!(ok.as_ref().seq, 1);

    // 6. Replay of same seq=1 -> MUST REJECT
    assert_eq!(
        guard.validate_twist_proposal(
            valid_cmd,
            now,
            0.1,
            Some(Meters::try_new(3.0).unwrap()),
            Some(45.0),
        ),
        Err(SafetyError::NonMonotonicSequence)
    );
}

#[test]
fn p2_braking_envelope_curvature_preserving_micro_clamp_and_thermal_derate() {
    let env = default_envelope();
    let mut guard = EnvelopeGuard::new(env).unwrap();
    let t0 = TimestampMonoNs::new(1_000_000_000);
    let t_exp = TimestampMonoNs::new(2_000_000_000);
    let now = TimestampMonoNs::new(1_100_000_000);

    // 1. Braking envelope: d_obs=0.50m, d_margin=0.30m -> d_clear=0.20m, a_brake=2.5, dt=0.1s
    //    v_safe = -0.25 + sqrt(0.0625 + 1.0) = 0.780776... m/s
    let v_safe = env
        .braking_speed_limit(Meters::try_new(0.50).unwrap(), 0.1)
        .unwrap();
    let expected = -0.25_f64 + (0.0625_f64 + 1.0_f64).sqrt();
    assert!((v_safe - expected).abs() < 1e-12);

    // Commanding 1.2 m/s into 0.50m obstacle -> BrakingEnvelopeExceeded
    let too_fast = TwistProposal {
        seq: 1,
        frame: CoordFrame::BaseLink,
        v_cmd: MetersPerSec::try_new(1.2).unwrap(),
        omega_cmd: RadiansPerSec::try_new(0.0).unwrap(),
        issued_mono_ns: t0,
        valid_until_mono_ns: t_exp,
    };
    assert_eq!(
        guard.validate_twist_proposal(
            too_fast,
            now,
            0.1,
            Some(Meters::try_new(0.50).unwrap()),
            Some(45.0),
        ),
        Err(SafetyError::BrakingEnvelopeExceeded)
    );

    // 2. Differential-drive curvature-preserving micro-clamp within 2% tolerance:
    //    v=1.40, omega=0.88, B=0.5 -> wheel_req = 1.40 + 0.22 = 1.62 (1.25% over v_wheel_max=1.60)
    let micro_over = TwistProposal {
        seq: 2,
        frame: CoordFrame::BaseLink,
        v_cmd: MetersPerSec::try_new(1.40).unwrap(),
        omega_cmd: RadiansPerSec::try_new(0.88).unwrap(),
        issued_mono_ns: t0,
        valid_until_mono_ns: t_exp,
    };
    let clamped = guard
        .validate_twist_proposal(
            micro_over,
            now,
            0.1,
            Some(Meters::try_new(5.0).unwrap()),
            Some(45.0),
        )
        .unwrap();
    assert_eq!(clamped.action(), ValidationAction::MicroClampedCurvaturePreserved);
    let inner = clamped.into_inner();
    let wheel_after = inner.v_cmd.abs() + 0.5 * env.wheel_track_b.get() * inner.omega_cmd.abs();
    assert!(wheel_after <= env.v_wheel_max.get() + 1e-12);
    // Curvature kappa = omega / v preserved identically!
    let kappa_before = 0.88 / 1.40;
    let kappa_after = inner.omega_cmd.get() / inner.v_cmd.get();
    assert!((kappa_before - kappa_after).abs() < 1e-12);

    // 3. Motor temperature >= 75°C -> 0.5x derate; >= 85°C -> hard reject
    let warm_cmd = TwistProposal {
        seq: 3,
        frame: CoordFrame::BaseLink,
        v_cmd: MetersPerSec::try_new(1.0).unwrap(),
        omega_cmd: RadiansPerSec::try_new(0.4).unwrap(),
        issued_mono_ns: t0,
        valid_until_mono_ns: t_exp,
    };
    let derated = guard
        .validate_twist_proposal(
            warm_cmd,
            now,
            0.1,
            Some(Meters::try_new(5.0).unwrap()),
            Some(78.0),
        )
        .unwrap();
    assert_eq!(derated.action(), ValidationAction::ThermalDeratedHalf);
    assert!((derated.as_ref().v_cmd.get() - 0.5).abs() < 1e-12);
    assert!((derated.as_ref().omega_cmd.get() - 0.2).abs() < 1e-12);

    let hot_cmd = TwistProposal { seq: 4, ..warm_cmd };
    assert_eq!(
        guard.validate_twist_proposal(
            hot_cmd,
            now,
            0.1,
            Some(Meters::try_new(5.0).unwrap()),
            Some(85.0),
        ),
        Err(SafetyError::MotorOverTemperature)
    );
    assert_eq!(
        guard.validate_twist_proposal(
            hot_cmd,
            now,
            0.1,
            Some(Meters::try_new(5.0).unwrap()),
            Some(f64::NAN),
        ),
        Err(SafetyError::NonFiniteOrSubnormal)
    );
}

#[test]
fn p4_governor_prevents_chattering_and_enforces_single_step_dwell_recovery() {
    let mut cfg = ThermalGovernorConfig::default();
    cfg.ema_alpha = 1.0; // direct step for deterministic threshold edge testing
    let mut gov = ThermalPowerGovernor::new(cfg).unwrap();
    let sec = 1_000_000_000_u64;

    // 1. Enter WarmDerate at 78.1°C, then oscillate 77.9 <-> 78.1°C for 30s -> 0 chattering!
    let mut transitions = 0_u32;
    let mut prev = gov.state();
    for i in 0..30_u64 {
        let t_gpu = if i % 2 == 0 { 78.1 } else { 77.9 };
        let t_ns = TimestampMonoNs::new((10 + i) * sec);
        let out = gov.update(
            &ThermalTelemetrySample {
                sample_mono_ns: t_ns,
                gpu_temp_c: Some(t_gpu),
                cpu_temp_c: Some(60.0),
                gpu_power_ratio: Some(0.60),
                battery: None,
                inference_active: true,
            },
            t_ns,
        );
        if out.state != prev {
            transitions += 1;
            prev = out.state;
        }
    }
    assert_eq!(transitions, 1, "only initial Nominal->WarmDerate transition allowed");
    assert_eq!(gov.state(), ThermalState::WarmDerate);
    assert_eq!(arbitrate_spec_width(12, 2), 2);

    // 2. Escalate immediately to CriticalClamp at 84.5°C
    let t_crit = TimestampMonoNs::new(50 * sec);
    let crit_out = gov.update(
        &ThermalTelemetrySample {
            sample_mono_ns: t_crit,
            gpu_temp_c: Some(84.5),
            cpu_temp_c: Some(65.0),
            gpu_power_ratio: Some(0.80),
            battery: None,
            inference_active: true,
        },
        t_crit,
    );
    assert_eq!(crit_out.state, ThermalState::CriticalClamp);
    assert_eq!(crit_out.max_spec_width_m, 1);
    assert!(crit_out.reject_non_urgent_503);

    // 3. Cool to 65°C: after 29s still CriticalClamp; at 30s recovers ONLY to WarmDerate (never Nominal directly!)
    let t_cool0 = TimestampMonoNs::new(51 * sec);
    let sample_cool = |t_s: u64, temp: f64| ThermalTelemetrySample {
        sample_mono_ns: TimestampMonoNs::new(t_s * sec),
        gpu_temp_c: Some(temp),
        cpu_temp_c: Some(55.0),
        gpu_power_ratio: Some(0.40),
        battery: None,
        inference_active: false,
    };
    assert_eq!(gov.update(&sample_cool(51, 65.0), t_cool0).state, ThermalState::CriticalClamp);
    assert_eq!(
        gov.update(&sample_cool(80, 65.0), TimestampMonoNs::new(80 * sec)).state,
        ThermalState::CriticalClamp
    );
    assert_eq!(
        gov.update(&sample_cool(81, 65.0), TimestampMonoNs::new(81 * sec)).state,
        ThermalState::WarmDerate
    );
    // After 15s more at 65°C, recovers WarmDerate -> Nominal
    assert_eq!(
        gov.update(&sample_cool(82, 65.0), TimestampMonoNs::new(82 * sec)).state,
        ThermalState::WarmDerate
    );
    assert_eq!(
        gov.update(&sample_cool(97, 65.0), TimestampMonoNs::new(97 * sec)).state,
        ThermalState::Nominal
    );
}

#[test]
fn p4_governor_fail_closed_on_missing_stale_stuck_sensor_and_battery_brownout() {
    let mut cfg = ThermalGovernorConfig::default();
    cfg.stuck_sensor_samples = 5;
    let mut gov = ThermalPowerGovernor::new(cfg).unwrap();
    let sec = 1_000_000_000_u64;

    // 1. Missing GPU temp -> CriticalClamp
    let out = gov.update(
        &ThermalTelemetrySample {
            sample_mono_ns: TimestampMonoNs::new(10 * sec),
            gpu_temp_c: None,
            cpu_temp_c: Some(50.0),
            gpu_power_ratio: Some(0.3),
            battery: None,
            inference_active: false,
        },
        TimestampMonoNs::new(10 * sec),
    );
    assert_eq!(out.state, ThermalState::CriticalClamp);
    assert_eq!(out.fault, GovernorFault::SensorMissingOrInvalid);

    // 2. Stale sensor (> 5s TTL) -> CriticalClamp
    let mut gov2 = ThermalPowerGovernor::new(cfg).unwrap();
    let out2 = gov2.update(
        &ThermalTelemetrySample {
            sample_mono_ns: TimestampMonoNs::new(10 * sec),
            gpu_temp_c: Some(50.0),
            cpu_temp_c: Some(50.0),
            gpu_power_ratio: Some(0.3),
            battery: None,
            inference_active: false,
        },
        TimestampMonoNs::new(16 * sec),
    );
    assert_eq!(out2.state, ThermalState::CriticalClamp);
    assert_eq!(out2.fault, GovernorFault::SensorStaleOrRetrograde);

    // 3. Stuck sensor under active load (5 identical readings) -> CriticalClamp
    let mut gov3 = ThermalPowerGovernor::new(cfg).unwrap();
    let mut last_out = None;
    for i in 0..5_u64 {
        let t = TimestampMonoNs::new((10 + i) * sec);
        last_out = Some(gov3.update(
            &ThermalTelemetrySample {
                sample_mono_ns: t,
                gpu_temp_c: Some(55.0),
                cpu_temp_c: Some(50.0),
                gpu_power_ratio: Some(0.50),
                battery: None,
                inference_active: true,
            },
            t,
        ));
    }
    let stuck = last_out.unwrap();
    assert_eq!(stuck.state, ThermalState::CriticalClamp);
    assert_eq!(stuck.fault, GovernorFault::SensorStuckUnderLoad);

    // 4. Battery voltage sag brownout (SoC 50% looks fine, but V_term <= V_crit!) -> CriticalClamp
    let mut gov4 = ThermalPowerGovernor::new(cfg).unwrap();
    let out4 = gov4.update(
        &ThermalTelemetrySample {
            sample_mono_ns: TimestampMonoNs::new(10 * sec),
            gpu_temp_c: Some(50.0),
            cpu_temp_c: Some(50.0),
            gpu_power_ratio: Some(0.3),
            battery: Some(BatterySample {
                soc_pct: 50.0,
                v_term_v: 21.8,
                v_crit_v: 22.0,
            }),
            inference_active: true,
        },
        TimestampMonoNs::new(10 * sec),
    );
    assert_eq!(out4.state, ThermalState::CriticalClamp);
    assert_eq!(out4.fault, GovernorFault::BatteryBrownoutOrCriticalSoc);
}

#[test]
fn p5_flight_recorder_ring_debounce_and_layer_a_deterministic_sil_replay() {
    let env = default_envelope();
    let mut live_guard = EnvelopeGuard::new(env).unwrap();
    let sec = 1_000_000_000_u64;
    let mut rec = FlightRecorder::new(10 * sec);

    // 1. Trigger debounce: first non-EStop passes, immediate second blocked, EStop always bypasses
    assert!(rec.should_dump(TriggerKind::TtlExpired, TimestampMonoNs::new(10 * sec)));
    assert!(!rec.should_dump(TriggerKind::TtlExpired, TimestampMonoNs::new(15 * sec)));
    assert!(rec.should_dump(TriggerKind::EStop, TimestampMonoNs::new(16 * sec)));
    assert!(rec.should_dump(TriggerKind::InferenceTimeout, TimestampMonoNs::new(26 * sec)));

    // 2. Record 350 frames (> 300 capacity) with mixed accepted, derated, and rejected proposals
    let mut next_seq = 1_u64;
    for i in 0..350_u64 {
        let t_ns = TimestampMonoNs::new((100 + i) * 200_000_000); // 5 Hz
        let is_bad = i % 11 == 0;
        let v_val = if is_bad { 500.0 } else { 0.8 };
        let prop = TwistProposal {
            seq: next_seq,
            frame: CoordFrame::BaseLink,
            v_cmd: MetersPerSec::try_new(v_val).unwrap(),
            omega_cmd: RadiansPerSec::try_new(0.1).unwrap(),
            issued_mono_ns: t_ns,
            valid_until_mono_ns: TimestampMonoNs::new(t_ns.as_u64() + 500_000_000),
        };
        let d_obs = Some(3.0);
        let temp = if i % 17 == 0 { Some(78.0) } else { Some(50.0) };
        let res = live_guard.validate_twist_proposal(
            prop,
            t_ns,
            0.1,
            d_obs.map(|d| Meters::try_new(d).unwrap()),
            temp,
        );
        let (recorded_action, recorded_error, recorded_v_mps, recorded_omega_rps) = match res {
            Ok(v) => {
                next_seq += 1;
                let inner = v.into_inner();
                (
                    Some(v.action()),
                    None,
                    Some(inner.v_cmd.get()),
                    Some(inner.omega_cmd.get()),
                )
            }
            Err(e) => (None, Some(e), None, None),
        };
        rec.record(FlightFrame {
            mono_ns: t_ns,
            d_obs_m: d_obs,
            motor_temp_c: temp,
            image_sha256: [0xAB; 32],
            proposal: Some(prop),
            total_dt_s: 0.1,
            thermal_state: ThermalState::Nominal,
            thermal_fault: GovernorFault::None,
            recorded_action,
            recorded_error,
            recorded_v_mps,
            recorded_omega_rps,
        });
    }

    assert_eq!(rec.len(), FLIGHT_RING_CAPACITY);
    assert_eq!(rec.total_recorded(), 350);

    let mut ordered = [None; FLIGHT_RING_CAPACITY];
    let n = rec.snapshot_ordered(&mut ordered);
    assert_eq!(n, FLIGHT_RING_CAPACITY);
    // Strict chronological ordering verified
    for idx in 1..n {
        assert!(ordered[idx].unwrap().mono_ns > ordered[idx - 1].unwrap().mono_ns);
    }

    // 3. Layer-A 100% bit-deterministic SIL replay (with prior_accepted_seq for wrapped ring)
    let first_seq = ordered[0].unwrap().proposal.unwrap().seq;
    let prior_seq = first_seq.checked_sub(1);
    let summary = replay_flight_frames(env, &ordered[..n], prior_seq).unwrap();
    assert_eq!(summary.total_proposal_frames, FLIGHT_RING_CAPACITY);
    assert_eq!(summary.matched, FLIGHT_RING_CAPACITY);
    assert_eq!(summary.mismatched, 0);
    assert_eq!(summary.first_mismatch_idx, None);

    // 4. Tampering a recorded output velocity bit on an accepted frame is detected immediately
    let mut tampered = ordered;
    tampered[6].as_mut().unwrap().recorded_v_mps = Some(0.1234);
    let tampered_summary = replay_flight_frames(env, &tampered[..n], prior_seq).unwrap();
    assert_eq!(tampered_summary.mismatched, 1);
    assert_eq!(tampered_summary.first_mismatch_idx, Some(6));
}

#[test]
fn m5_rejects_missing_motor_temp_and_overspeed_observed_velocity() {
    let mut guard = EnvelopeGuard::new(default_envelope()).unwrap();
    let t0 = TimestampMonoNs::new(1_000_000_000);
    let prop = TwistProposal {
        seq: 1,
        frame: CoordFrame::BaseLink,
        v_cmd: MetersPerSec::try_new(0.5).unwrap(),
        omega_cmd: RadiansPerSec::try_new(0.1).unwrap(),
        issued_mono_ns: t0,
        valid_until_mono_ns: TimestampMonoNs::new(2_000_000_000),
    };
    assert_eq!(
        guard.validate_twist_proposal(prop, t0, 0.1, Some(Meters::try_new(3.0).unwrap()), None),
        Err(SafetyError::MissingMotorTelemetry)
    );

    let overspeed = MotionAoiInput {
        obs_mono_ns: t0,
        now_mono_ns: TimestampMonoNs::new(1_050_000_000),
        infer_latency_ns: 0,
        observed_v: Some(MetersPerSec::try_new(6.0).unwrap()),
        observed_omega: Some(RadiansPerSec::try_new(0.0).unwrap()),
    };
    assert_eq!(
        evaluate_motion_aoi_gate(&default_aoi_params(), &overspeed),
        Err(SafetyError::EnvelopeExceeded)
    );
}
