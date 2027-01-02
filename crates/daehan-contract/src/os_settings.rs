// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure-Rust OS Control & Settings contract (`OsSettings`) shared across `daehanctl` and
//! loopback control surfaces (`0` unsafe, `0` OS I/O, `0` external crates).

use crate::guard_harness::{GuardMode, GuardProfile};

/// Coupled idle/reserve dial minimum VRAM reserve percentage (`12.0%`).
pub const OS_SETTINGS_MIN_RESERVE_PCT: f64 = 12.0;
/// Coupled idle/reserve dial maximum VRAM reserve percentage (`80.0%`).
pub const OS_SETTINGS_MAX_RESERVE_PCT: f64 = 80.0;
/// Default coupled reserve percentage (`12.0%`).
pub const OS_SETTINGS_DEFAULT_RESERVE_PCT: f64 = 12.0;

/// Minimum user idle timeout before idle reclaim triggers (`5 s`).
pub const OS_SETTINGS_MIN_IDLE_TIMEOUT_SECS: u64 = 5;
/// Maximum user idle timeout (`86400 s` = 24 hours).
pub const OS_SETTINGS_MAX_IDLE_TIMEOUT_SECS: u64 = 86_400;
/// Default user idle timeout (`180 s`).
pub const OS_SETTINGS_DEFAULT_IDLE_TIMEOUT_SECS: u64 = 180;

/// Default arbiter lease pin flag (`false`).
pub const OS_SETTINGS_DEFAULT_LEASE_PINNED: bool = false;

/// Minimum deep-sleep power idle threshold (`30 s`).
pub const OS_SETTINGS_MIN_POWER_DEEPSLEEP_SEC: u64 = 30;
/// Maximum deep-sleep power idle threshold (`86400 s`).
pub const OS_SETTINGS_MAX_POWER_DEEPSLEEP_SEC: u64 = 86_400;
/// Default deep-sleep power idle threshold (`600 s`).
pub const OS_SETTINGS_DEFAULT_POWER_DEEPSLEEP_SEC: u64 = 600;

/// Minimum allowed parallel AI workspaces (`1`).
pub const OS_SETTINGS_MIN_PARALLEL_WORKSPACES: u8 = 1;
/// Maximum allowed parallel AI workspaces (`8`).
pub const OS_SETTINGS_MAX_PARALLEL_WORKSPACES: u8 = 8;
/// Default parallel AI workspaces cap (`8`).
pub const OS_SETTINGS_DEFAULT_PARALLEL_WORKSPACES: u8 = 8;

/// Immutable human seat0 preemption invariant (`true`).
pub const OS_SETTINGS_DEFAULT_SEAT0_HUMAN_PREEMPT: bool = true;

/// Minimum fovea per-pixel luma diff threshold (`1`).
pub const OS_SETTINGS_MIN_FOVEA_DIFF_THRESHOLD: u8 = 1;
/// Maximum fovea per-pixel luma diff threshold (`64`).
pub const OS_SETTINGS_MAX_FOVEA_DIFF_THRESHOLD: u8 = 64;
/// Default fovea per-pixel luma diff threshold (`12`).
pub const OS_SETTINGS_DEFAULT_FOVEA_DIFF_THRESHOLD: u8 = 12;

/// Minimum fovea selected tile cap (`4`).
pub const OS_SETTINGS_MIN_FOVEA_MAX_TILES: u16 = 4;
/// Maximum fovea selected tile cap (`256`).
pub const OS_SETTINGS_MAX_FOVEA_MAX_TILES: u16 = 256;
/// Default fovea selected tile cap (`48`).
pub const OS_SETTINGS_DEFAULT_FOVEA_MAX_TILES: u16 = 48;

/// Default autonomous idle/night sleep consolidation flag (`true`).
pub const OS_SETTINGS_DEFAULT_AUTO_SLEEP_ENABLED: bool = true;

/// Minimum daily NVMe sleep consolidation write cap (`1 GB`).
pub const OS_SETTINGS_MIN_SLEEP_TBW_CAP_GB: u8 = 1;
/// Maximum daily NVMe sleep consolidation write cap (`16 GB`).
pub const OS_SETTINGS_MAX_SLEEP_TBW_CAP_GB: u8 = 16;
/// Default daily NVMe sleep consolidation write cap (`16 GB`).
pub const OS_SETTINGS_DEFAULT_SLEEP_TBW_CAP_GB: u8 = 16;

/// Allowed KV cache quantization wire modes.
pub const OS_SETTINGS_KV_QUANT_MODES: [&str; 2] = ["rht_int8", "f32"];
/// Default KV cache quantization wire mode.
pub const OS_SETTINGS_DEFAULT_KV_QUANT_MODE: &str = "rht_int8";

/// Allowed console/display theme orientations.
pub const OS_SETTINGS_THEME_ORIENTATIONS: [&str; 2] = ["landscape", "portrait"];
/// Default theme orientation.
pub const OS_SETTINGS_DEFAULT_THEME_ORIENTATION: &str = "landscape";

/// Allowed UI locale language tags.
pub const OS_SETTINGS_LANGUAGES: [&str; 2] = ["ko", "en"];
/// Default UI locale language tag.
pub const OS_SETTINGS_DEFAULT_LANGUAGE: &str = "ko";

/// Minimum accessibility font scale percentage (`100%`).
pub const OS_SETTINGS_MIN_FONT_SCALE_PCT: u16 = 100;
/// Maximum accessibility font scale percentage (`150%`).
pub const OS_SETTINGS_MAX_FONT_SCALE_PCT: u16 = 150;
/// Default accessibility font scale percentage (`100%`).
pub const OS_SETTINGS_DEFAULT_FONT_SCALE_PCT: u16 = 100;

/// Default high-contrast WCAG AAA mode flag (`false`).
pub const OS_SETTINGS_DEFAULT_HIGH_CONTRAST: bool = false;
/// Default reduced-motion animation preference (`false`).
pub const OS_SETTINGS_DEFAULT_REDUCE_MOTION: bool = false;
/// Default screen-reader live-region hints flag (`true`).
pub const OS_SETTINGS_DEFAULT_SCREEN_READER_HINTS: bool = true;
/// Default keyboard shortcut hints flag (`true`).
pub const OS_SETTINGS_DEFAULT_KEYBOARD_HINTS: bool = true;
/// Default Ubuntu GNOME a11y synchronization flag (`true`).
pub const OS_SETTINGS_DEFAULT_UBUNTU_A11Y_SYNC: bool = true;

/// Maximum number of sleep-excluded application identifiers (`32`).
pub const OS_SETTINGS_MAX_SLEEP_EXCLUDED_APPS: usize = 32;
/// Maximum character length of each sleep-excluded application identifier (`64`).
pub const OS_SETTINGS_MAX_SLEEP_EXCLUDED_APP_LEN: usize = 64;

/// Canonical user-editable DAEHAN v4.2 OS control plane settings.
#[derive(Debug, Clone, PartialEq)]
pub struct OsSettings {
    pub reserve_pct: f64,
    pub idle_timeout_secs: u64,
    pub lease_pinned: bool,
    pub power_deepsleep_sec: u64,
    pub guard_mode: GuardMode,
    pub max_parallel_workspaces: u8,
    pub seat0_human_preempt: bool,
    pub fovea_diff_threshold: u8,
    pub fovea_max_tiles: u16,
    pub auto_sleep_enabled: bool,
    pub sleep_tbw_cap_gb: u8,
    pub kv_quant_mode: String,
    pub theme_orientation: String,
    pub language: String,
    pub font_scale_pct: u16,
    pub high_contrast: bool,
    pub reduce_motion: bool,
    pub screen_reader_hints: bool,
    pub keyboard_hints: bool,
    pub ubuntu_a11y_sync: bool,
    pub sleep_excluded_apps: Vec<String>,
}

impl Default for OsSettings {
    fn default() -> Self {
        Self::default_for_profile(GuardProfile::Desktop)
    }
}

impl OsSettings {
    /// Construct canonical default settings for the given deployment [`GuardProfile`].
    #[must_use]
    pub fn default_for_profile(profile: GuardProfile) -> Self {
        Self {
            reserve_pct: OS_SETTINGS_DEFAULT_RESERVE_PCT,
            idle_timeout_secs: OS_SETTINGS_DEFAULT_IDLE_TIMEOUT_SECS,
            lease_pinned: OS_SETTINGS_DEFAULT_LEASE_PINNED,
            power_deepsleep_sec: OS_SETTINGS_DEFAULT_POWER_DEEPSLEEP_SEC,
            guard_mode: GuardMode::default_for_profile(profile),
            max_parallel_workspaces: OS_SETTINGS_DEFAULT_PARALLEL_WORKSPACES,
            seat0_human_preempt: OS_SETTINGS_DEFAULT_SEAT0_HUMAN_PREEMPT,
            fovea_diff_threshold: OS_SETTINGS_DEFAULT_FOVEA_DIFF_THRESHOLD,
            fovea_max_tiles: OS_SETTINGS_DEFAULT_FOVEA_MAX_TILES,
            auto_sleep_enabled: OS_SETTINGS_DEFAULT_AUTO_SLEEP_ENABLED,
            sleep_tbw_cap_gb: OS_SETTINGS_DEFAULT_SLEEP_TBW_CAP_GB,
            kv_quant_mode: OS_SETTINGS_DEFAULT_KV_QUANT_MODE.to_owned(),
            theme_orientation: OS_SETTINGS_DEFAULT_THEME_ORIENTATION.to_owned(),
            language: OS_SETTINGS_DEFAULT_LANGUAGE.to_owned(),
            font_scale_pct: OS_SETTINGS_DEFAULT_FONT_SCALE_PCT,
            high_contrast: OS_SETTINGS_DEFAULT_HIGH_CONTRAST,
            reduce_motion: OS_SETTINGS_DEFAULT_REDUCE_MOTION,
            screen_reader_hints: OS_SETTINGS_DEFAULT_SCREEN_READER_HINTS,
            keyboard_hints: OS_SETTINGS_DEFAULT_KEYBOARD_HINTS,
            ubuntu_a11y_sync: OS_SETTINGS_DEFAULT_UBUNTU_A11Y_SYNC,
            sleep_excluded_apps: Vec::new(),
        }
    }

    /// Validate all range, enum, finiteness, and safety invariants for `profile`.
    pub fn validate_for_profile(&self, profile: GuardProfile) -> Result<(), &'static str> {
        if !self.reserve_pct.is_finite()
            || self.reserve_pct < OS_SETTINGS_MIN_RESERVE_PCT
            || self.reserve_pct > OS_SETTINGS_MAX_RESERVE_PCT
        {
            return Err("reserve_pct must be a finite number in 12.0..=80.0");
        }
        if !(OS_SETTINGS_MIN_IDLE_TIMEOUT_SECS..=OS_SETTINGS_MAX_IDLE_TIMEOUT_SECS)
            .contains(&self.idle_timeout_secs)
        {
            return Err("idle_timeout_secs must be in 5..=86400");
        }
        if !(OS_SETTINGS_MIN_POWER_DEEPSLEEP_SEC..=OS_SETTINGS_MAX_POWER_DEEPSLEEP_SEC)
            .contains(&self.power_deepsleep_sec)
        {
            return Err("power_deepsleep_sec must be in 30..=86400");
        }
        if profile == GuardProfile::Saebyeok && self.guard_mode == GuardMode::Off {
            return Err("saebyeok_guard_off_forbidden");
        }
        if !(OS_SETTINGS_MIN_PARALLEL_WORKSPACES..=OS_SETTINGS_MAX_PARALLEL_WORKSPACES)
            .contains(&self.max_parallel_workspaces)
        {
            return Err("max_parallel_workspaces must be in 1..=8");
        }
        if !self.seat0_human_preempt {
            return Err("seat0_human_preempt invariant must remain true");
        }
        if !(OS_SETTINGS_MIN_FOVEA_DIFF_THRESHOLD..=OS_SETTINGS_MAX_FOVEA_DIFF_THRESHOLD)
            .contains(&self.fovea_diff_threshold)
        {
            return Err("fovea_diff_threshold must be in 1..=64");
        }
        if !(OS_SETTINGS_MIN_FOVEA_MAX_TILES..=OS_SETTINGS_MAX_FOVEA_MAX_TILES)
            .contains(&self.fovea_max_tiles)
        {
            return Err("fovea_max_tiles must be in 4..=256");
        }
        if !(OS_SETTINGS_MIN_SLEEP_TBW_CAP_GB..=OS_SETTINGS_MAX_SLEEP_TBW_CAP_GB)
            .contains(&self.sleep_tbw_cap_gb)
        {
            return Err("sleep_tbw_cap_gb must be in 1..=16");
        }
        if !OS_SETTINGS_KV_QUANT_MODES.contains(&self.kv_quant_mode.as_str()) {
            return Err("kv_quant_mode must be 'rht_int8' or 'f32'");
        }
        if !OS_SETTINGS_THEME_ORIENTATIONS.contains(&self.theme_orientation.as_str()) {
            return Err("theme_orientation must be 'landscape' or 'portrait'");
        }
        if !OS_SETTINGS_LANGUAGES.contains(&self.language.as_str()) {
            return Err("language must be 'ko' or 'en'");
        }
        if !(OS_SETTINGS_MIN_FONT_SCALE_PCT..=OS_SETTINGS_MAX_FONT_SCALE_PCT)
            .contains(&self.font_scale_pct)
        {
            return Err("font_scale_pct must be in 100..=150");
        }
        if self.sleep_excluded_apps.len() > OS_SETTINGS_MAX_SLEEP_EXCLUDED_APPS {
            return Err("sleep_excluded_apps must contain at most 32 entries");
        }
        for app in &self.sleep_excluded_apps {
            if app.chars().any(char::is_control) {
                return Err("sleep_excluded_apps entries must not contain control characters");
            }
            let trimmed = app.trim();
            if trimmed.is_empty()
                || trimmed.chars().count() > OS_SETTINGS_MAX_SLEEP_EXCLUDED_APP_LEN
            {
                return Err("sleep_excluded_apps entries must be non-empty and <= 64 chars");
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_os_settings_profile_defaults_and_validation() {
        let desk = OsSettings::default_for_profile(GuardProfile::Desktop);
        assert_eq!(desk.guard_mode, GuardMode::Audit);
        assert!((desk.reserve_pct - 12.0).abs() < 1e-9);
        assert_eq!(desk.idle_timeout_secs, 180);
        assert!(!desk.lease_pinned);
        assert_eq!(desk.power_deepsleep_sec, 600);
        assert_eq!(desk.max_parallel_workspaces, 8);
        assert!(desk.seat0_human_preempt);
        assert_eq!(desk.fovea_diff_threshold, 12);
        assert_eq!(desk.fovea_max_tiles, 48);
        assert!(desk.auto_sleep_enabled);
        assert_eq!(desk.sleep_tbw_cap_gb, 16);
        assert_eq!(desk.kv_quant_mode, "rht_int8");
        assert_eq!(desk.theme_orientation, "landscape");
        assert_eq!(desk.language, "ko");
        assert_eq!(desk.font_scale_pct, 100);
        assert!(!desk.high_contrast);
        assert!(!desk.reduce_motion);
        assert!(desk.screen_reader_hints);
        assert!(desk.keyboard_hints);
        assert!(desk.ubuntu_a11y_sync);
        assert!(desk.sleep_excluded_apps.is_empty());
        assert!(desk.validate_for_profile(GuardProfile::Desktop).is_ok());

        let saeb = OsSettings::default_for_profile(GuardProfile::Saebyeok);
        assert_eq!(saeb.guard_mode, GuardMode::Enforce);
        assert!(saeb.validate_for_profile(GuardProfile::Saebyeok).is_ok());
    }

    #[test]
    fn test_os_settings_rejects_saebyeok_off_seat0_false_and_out_of_bounds() {
        let mut s = OsSettings::default_for_profile(GuardProfile::Desktop);
        s.guard_mode = GuardMode::Off;
        assert!(s.validate_for_profile(GuardProfile::Desktop).is_ok());
        assert_eq!(
            s.validate_for_profile(GuardProfile::Saebyeok),
            Err("saebyeok_guard_off_forbidden")
        );

        let mut seat0 = OsSettings::default();
        seat0.seat0_human_preempt = false;
        assert!(seat0.validate_for_profile(GuardProfile::Desktop).is_err());

        for bad_rp in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 11.9, 80.1] {
            let mut r = OsSettings::default();
            r.reserve_pct = bad_rp;
            assert!(r.validate_for_profile(GuardProfile::Desktop).is_err());
        }

        let mut bad_idle = OsSettings::default();
        bad_idle.idle_timeout_secs = 4;
        assert!(bad_idle.validate_for_profile(GuardProfile::Desktop).is_err());
        bad_idle.idle_timeout_secs = 86_401;
        assert!(bad_idle.validate_for_profile(GuardProfile::Desktop).is_err());

        let mut bad_sleep = OsSettings::default();
        bad_sleep.power_deepsleep_sec = 29;
        assert!(bad_sleep.validate_for_profile(GuardProfile::Desktop).is_err());

        let mut bad_ws = OsSettings::default();
        bad_ws.max_parallel_workspaces = 0;
        assert!(bad_ws.validate_for_profile(GuardProfile::Desktop).is_err());
        bad_ws.max_parallel_workspaces = 9;
        assert!(bad_ws.validate_for_profile(GuardProfile::Desktop).is_err());

        let mut bad_fovea = OsSettings::default();
        bad_fovea.fovea_diff_threshold = 0;
        assert!(bad_fovea.validate_for_profile(GuardProfile::Desktop).is_err());
        bad_fovea.fovea_diff_threshold = 65;
        assert!(bad_fovea.validate_for_profile(GuardProfile::Desktop).is_err());

        let mut bad_tiles = OsSettings::default();
        bad_tiles.fovea_max_tiles = 3;
        assert!(bad_tiles.validate_for_profile(GuardProfile::Desktop).is_err());
        bad_tiles.fovea_max_tiles = 257;
        assert!(bad_tiles.validate_for_profile(GuardProfile::Desktop).is_err());

        let mut bad_tbw = OsSettings::default();
        bad_tbw.sleep_tbw_cap_gb = 17;
        assert!(bad_tbw.validate_for_profile(GuardProfile::Desktop).is_err());

        let mut bad_kv = OsSettings::default();
        bad_kv.kv_quant_mode = "fp16".to_owned();
        assert!(bad_kv.validate_for_profile(GuardProfile::Desktop).is_err());

        let mut bad_theme = OsSettings::default();
        bad_theme.theme_orientation = "square".to_owned();
        assert!(bad_theme.validate_for_profile(GuardProfile::Desktop).is_err());

        let mut bad_lang = OsSettings::default();
        bad_lang.language = "ja".to_owned();
        assert!(bad_lang.validate_for_profile(GuardProfile::Desktop).is_err());

        for bad_scale in [0u16, 99, 151, 200] {
            let mut fs = OsSettings::default();
            fs.font_scale_pct = bad_scale;
            assert!(fs.validate_for_profile(GuardProfile::Desktop).is_err());
        }
        for ok_scale in [100u16, 125, 150] {
            let mut fs = OsSettings::default();
            fs.font_scale_pct = ok_scale;
            assert!(fs.validate_for_profile(GuardProfile::Desktop).is_ok());
        }

        let mut too_many_apps = OsSettings::default();
        too_many_apps.sleep_excluded_apps = (0..33).map(|i| format!("app-{i}")).collect();
        assert!(too_many_apps.validate_for_profile(GuardProfile::Desktop).is_err());

        let mut exact_max_apps = OsSettings::default();
        exact_max_apps.sleep_excluded_apps = (0..32).map(|i| format!("app-{i}")).collect();
        assert!(exact_max_apps.validate_for_profile(GuardProfile::Desktop).is_ok());

        for bad_app in ["", "   ", &"a".repeat(65), "steam\n", "app\0id", "tab\tapp"] {
            let mut s_app = OsSettings::default();
            s_app.sleep_excluded_apps = vec![bad_app.to_owned()];
            assert!(
                s_app.validate_for_profile(GuardProfile::Desktop).is_err(),
                "expected error for sleep_excluded_apps entry {bad_app:?}"
            );
        }
    }
}
