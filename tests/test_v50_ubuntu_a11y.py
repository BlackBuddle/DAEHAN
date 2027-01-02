# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
"""Static, syntax, palette, and dry-run/round-trip verification for Wave 1.5 Track D:
Ubuntu 24.04 / GNOME 46 user-space defaults & accessibility integration (`theme/ubuntu-defaults/`).
"""
from __future__ import annotations

import colorsys
import configparser
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parent.parent
UBUNTU_DIR = REPO_ROOT / "theme" / "ubuntu-defaults"
INSTALL_SH = REPO_ROOT / "theme" / "install.sh"

HEX_RE = re.compile(r"#([0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b")
EXPLICIT_BANNED_HEX = {
    "#8b5cf6", "#a855f7", "#9333ea", "#7c3aed", "#6d28d9",
    "#c084fc", "#d8b4fe", "#ec4899", "#db2777", "#d946ef",
    "#e879f9", "#ff00ff", "#f0abfc", "#6366f1", "#818cf8",
}
HARDCODED_HOME_PATTERNS = (
    re.compile(r"/home/[a-z0-9_-]{3,}/"),
    re.compile(r"C:\\Users\\[A-Za-z0-9_.-]+\\"),
)

EXPECTED_FILES = (
    "daehan-ubuntu-profile.dconf",
    "apply_ubuntu_defaults.sh",
    "restore_ubuntu_defaults.sh",
    "mime/daehan-models.xml",
    "gtksourceview-5/daehan-najeon.xml",
    "shell/daehan-env.sh",
    "desktop-entries/daehan-os-console.desktop",
    "desktop-entries/daehan-settings.desktop",
    "desktop-entries/daehan-game-mode.desktop",
    "nautilus-scripts/DAEHAN - 모델로 가져오기",
    "nautilus-scripts/DAEHAN - AI 워크스페이스에서 열기",
    "nautilus-scripts/DAEHAN - Solace에게 분석 요청",
    "README.md",
)

STRICT_SCRIPTS = (
    UBUNTU_DIR / "apply_ubuntu_defaults.sh",
    UBUNTU_DIR / "restore_ubuntu_defaults.sh",
    UBUNTU_DIR / "nautilus-scripts" / "DAEHAN - 모델로 가져오기",
    UBUNTU_DIR / "nautilus-scripts" / "DAEHAN - AI 워크스페이스에서 열기",
    UBUNTU_DIR / "nautilus-scripts" / "DAEHAN - Solace에게 분석 요청",
)

ALL_SHELL_SCRIPTS = STRICT_SCRIPTS + (
    UBUNTU_DIR / "shell" / "daehan-env.sh",
    INSTALL_SH,
)


def _hex_to_rgb(hex_str: str) -> tuple[int, int, int]:
    h = hex_str.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _is_banned_purple(hex_str: str) -> bool:
    raw = hex_str.lstrip("#")
    norm = "#" + ("".join(c * 2 for c in raw) if len(raw) == 3 else raw).lower()
    if norm in EXPLICIT_BANNED_HEX:
        return True
    r, g, b = _hex_to_rgb(norm)
    h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    deg = h * 360.0
    return (265.0 <= deg <= 335.0) and (s >= 0.25) and (v >= 0.20)


def _find_bash() -> tuple[list[str], bool] | None:
    """Return ([cmd_prefix...], is_wsl) for bash execution, or None if unavailable."""
    candidates: list[list[str]] = []
    if os.name == "nt":
        git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
        if git_bash.is_file():
            candidates.append([str(git_bash)])
    direct = shutil.which("bash")
    if direct and [direct] not in candidates:
        candidates.append([direct])
    wsl = shutil.which("wsl")
    if wsl:
        candidates.append([wsl, "bash"])

    for cmd in candidates:
        probe = subprocess.run(
            cmd + ["-c", "if [ -d /mnt/c ] && [ ! -d /c ]; then printf wsl; else printf native; fi"],
            capture_output=True,
            text=True,
        )
        if probe.returncode == 0 and probe.stdout in ("wsl", "native"):
            return (cmd, probe.stdout == "wsl")
    return None


def _to_bash_path(path: Path, is_wsl: bool) -> str:
    resolved = path.resolve()
    if os.name != "nt":
        return str(resolved)
    drive = resolved.drive.rstrip(":").lower()
    tail = resolved.as_posix().split(":", 1)[-1]
    return f"/mnt/{drive}{tail}" if is_wsl else f"/{drive}{tail}"


class TestUbuntuDefaultsStaticAndContracts(unittest.TestCase):
    """Static verification of files, LOC limits, LF endings, XML, dconf, desktop, and zero purple."""

    def test_01_all_expected_files_exist_and_loc_budgets(self) -> None:
        for rel in EXPECTED_FILES:
            p = UBUNTU_DIR / rel
            self.assertTrue(p.is_file(), f"Missing expected file: {p}")

        apply_lines = len((UBUNTU_DIR / "apply_ubuntu_defaults.sh").read_text(encoding="utf-8").splitlines())
        restore_lines = len((UBUNTU_DIR / "restore_ubuntu_defaults.sh").read_text(encoding="utf-8").splitlines())
        install_lines = len(INSTALL_SH.read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(apply_lines, 350, f"apply_ubuntu_defaults.sh LOC {apply_lines} > 350")
        self.assertLessEqual(restore_lines, 220, f"restore_ubuntu_defaults.sh LOC {restore_lines} > 220")
        self.assertLessEqual(install_lines, 710, f"theme/install.sh LOC {install_lines} > 710")

    def test_02_lf_line_endings_and_strict_mode(self) -> None:
        for rel in EXPECTED_FILES:
            p = UBUNTU_DIR / rel
            raw = p.read_bytes()
            self.assertNotIn(b"\r\n", raw, f"CRLF found in {rel}")
        self.assertNotIn(b"\r\n", INSTALL_SH.read_bytes(), "CRLF found in theme/install.sh")

        for script in STRICT_SCRIPTS:
            text = script.read_text(encoding="utf-8")
            self.assertTrue(text.startswith("#!/usr/bin/env bash\n"), f"Bad shebang in {script.name}")
            self.assertIn("set -euo pipefail", text, f"Missing strict mode in {script.name}")

        env_text = (UBUNTU_DIR / "shell" / "daehan-env.sh").read_text(encoding="utf-8")
        self.assertNotIn("set -euo pipefail", env_text, "Sourced rc snippet must not enable set -e")

    def test_03_zero_purple_hexes_across_all_files(self) -> None:
        targets = [UBUNTU_DIR / rel for rel in EXPECTED_FILES] + [INSTALL_SH]
        for p in targets:
            text = p.read_text(encoding="utf-8")
            banned = [m.group(0) for m in HEX_RE.finditer(text) if _is_banned_purple(m.group(0))]
            self.assertEqual(banned, [], f"Banned purple/magenta hex in {p.relative_to(REPO_ROOT)}: {banned}")

    def test_04_zero_hardcoded_paths_eval_or_default_sudo(self) -> None:
        for rel in EXPECTED_FILES:
            p = UBUNTU_DIR / rel
            text = p.read_text(encoding="utf-8")
            for pat in HARDCODED_HOME_PATTERNS:
                self.assertIsNone(pat.search(text), f"Hardcoded user path ({pat.pattern}) in {rel}")
            if rel != "README.md":
                non_comment = "\n".join(
                    ln for ln in text.splitlines() if not ln.lstrip().startswith("#")
                )
                self.assertIsNone(re.search(r"\beval\b", non_comment), f"Forbidden eval in {rel}")
                self.assertIsNone(re.search(r"\bsudo\b", non_comment), f"Forbidden sudo in {rel}")

        install_txt = INSTALL_SH.read_text(encoding="utf-8")
        self.assertIn("--apply-ubuntu-defaults", install_txt)
        self.assertIn("ubuntu-defaults/apply_ubuntu_defaults.sh", install_txt)

    def test_05_xml_mime_and_gtksourceview_valid(self) -> None:
        mime_path = UBUNTU_DIR / "mime" / "daehan-models.xml"
        mime_text = mime_path.read_text(encoding="utf-8")
        self.assertNotIn("DHSLAB01", mime_text, "Retired DHSLAB01 must not appear in MIME XML")
        mime_root = ET.fromstring(mime_text)
        ns = "{http://www.freedesktop.org/standards/shared-mime-info}"
        mime_types = {el.attrib.get("type") for el in mime_root.findall(f"{ns}mime-type")}
        self.assertTrue(
            {
                "application/x-daehan-gguf",
                "application/x-daehan-safetensors",
                "application/x-daehan-hot",
                "application/x-daehan-slab",
            }.issubset(mime_types),
            f"Missing expected MIME types: {mime_types}",
        )

        gsv_path = UBUNTU_DIR / "gtksourceview-5" / "daehan-najeon.xml"
        gsv_root = ET.fromstring(gsv_path.read_text(encoding="utf-8"))
        self.assertEqual(gsv_root.tag, "style-scheme")
        self.assertEqual(gsv_root.attrib.get("id"), "daehan-najeon")
        colors = {el.attrib["name"]: el.attrib["value"].upper() for el in gsv_root.findall("color")}
        for required_hex in ("#080B0E", "#10161D", "#17202A", "#1F2B38", "#E6EDF3", "#A3B3C2", "#4FD1BE", "#D8C292", "#F0A85B", "#E86870"):
            self.assertIn(required_hex, colors.values(), f"Missing Couture token {required_hex} in daehan-najeon.xml")
        styles = {el.attrib["name"] for el in gsv_root.findall("style")}
        for req_style in ("text", "selection", "cursor", "current-line", "def:comment", "def:keyword", "def:string", "def:error"):
            self.assertIn(req_style, styles, f"Missing style '{req_style}' in daehan-najeon.xml")

    def test_06_desktop_entries_valid_ini_and_contracts(self) -> None:
        desktop_files = (
            "daehan-os-console.desktop",
            "daehan-settings.desktop",
            "daehan-game-mode.desktop",
        )
        for fname in desktop_files:
            p = UBUNTU_DIR / "desktop-entries" / fname
            parser = configparser.ConfigParser(interpolation=None)
            parser.optionxform = str  # preserve case
            parser.read(p, encoding="utf-8")
            self.assertTrue(parser.has_section("Desktop Entry"), f"Missing [Desktop Entry] in {fname}")
            sec = parser["Desktop Entry"]
            self.assertEqual(sec.get("Type"), "Application")
            for req_key in ("Version", "Name", "Name[ko]", "Comment", "Icon", "Exec", "Terminal", "Categories"):
                self.assertTrue(sec.get(req_key), f"Missing {req_key} in {fname}")
            self.assertIn("http://127.0.0.1:8080", sec["Exec"])
            if fname == "daehan-game-mode.desktop":
                self.assertIn("curl --noproxy '*'", sec["Exec"])
                self.assertIn("/v1/os/game-mode", sec["Exec"])

    def test_07_dconf_profile_has_required_gnome46_keys_and_shortcuts(self) -> None:
        p = UBUNTU_DIR / "daehan-ubuntu-profile.dconf"
        parser = configparser.ConfigParser(interpolation=None)
        parser.read(p, encoding="utf-8")

        favs = parser.get("org/gnome/shell", "favorite-apps")
        for app in (
            "daehan-os-console.desktop",
            "daehan-solace.desktop",
            "org.gnome.Nautilus.desktop",
            "org.gnome.Terminal.desktop",
            "org.gnome.TextEditor.desktop",
            "firefox.desktop",
        ):
            self.assertIn(app, favs)

        self.assertEqual(parser.get("org/gnome/desktop/interface", "color-scheme"), "'prefer-dark'")
        self.assertEqual(parser.get("org/gnome/desktop/interface", "gtk-theme"), "'Daehan-Najeon'")
        self.assertEqual(parser.get("org/gnome/desktop/interface", "icon-theme"), "'Daehan-Najeon'")
        self.assertEqual(parser.get("org/gnome/desktop/interface", "show-battery-percentage"), "true")
        self.assertEqual(parser.get("org/gnome/desktop/privacy", "report-technical-problems"), "false")
        self.assertEqual(parser.get("org/gnome/TextEditor", "style-scheme"), "'daehan-najeon'")
        self.assertEqual(parser.get("org/gnome/desktop/a11y/interface", "high-contrast"), "false")

        expected_bindings = {
            "org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/daehan-solace": "'<Super>a'",
            "org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/daehan-os-console": "'<Super><Shift>d'",
            "org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/daehan-game-mode": "'<Super><Shift>g'",
        }
        for idx in range(1, 9):
            expected_bindings[
                f"org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/daehan-ws-{idx}"
            ] = f"'<Super><Alt>{idx}'"
        for section, binding in expected_bindings.items():
            self.assertTrue(parser.has_section(section), f"Missing dconf section [{section}]")
            self.assertEqual(parser.get(section, "binding"), binding)

    def test_08_shell_env_and_nautilus_scripts_contracts(self) -> None:
        env_txt = (UBUNTU_DIR / "shell" / "daehan-env.sh").read_text(encoding="utf-8")
        self.assertIn("OPENAI_BASE_URL", env_txt)
        self.assertIn("http://127.0.0.1:8080/v1", env_txt)
        self.assertIn("DAEHAN_API_URL", env_txt)
        self.assertIn("http://127.0.0.1:8080", env_txt)
        self.assertIn("curl --noproxy '*'", env_txt)
        for fn in ("daehan-status()", "daehan-game()", "daehan-models()", "daehan-console()"):
            self.assertIn(fn, env_txt)

        for name in (
            "DAEHAN - 모델로 가져오기",
            "DAEHAN - AI 워크스페이스에서 열기",
            "DAEHAN - Solace에게 분석 요청",
        ):
            txt = (UBUNTU_DIR / "nautilus-scripts" / name).read_text(encoding="utf-8")
            self.assertIn("curl --noproxy '*'", txt, f"Missing --noproxy '*' in {name}")
            self.assertIn("http://127.0.0.1:8080", txt, f"Missing loopback URL in {name}")


class TestUbuntuDefaultsBashExecution(unittest.TestCase):
    """Real bash syntax, dry-run, input validation, and temp-XDG install/restore round-trip."""

    bash_info: tuple[list[str], bool] | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.bash_info = _find_bash()

    def _require_bash(self) -> tuple[list[str], bool]:
        if self.bash_info is None:
            self.skipTest("bash not available on this host")
        return self.bash_info

    def _run_script(
        self, script: Path, args: list[str], env_override: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        cmd_prefix, is_wsl = self._require_bash()
        script_arg = _to_bash_path(script, is_wsl)
        env = os.environ.copy()
        env.pop("DBUS_SESSION_BUS_ADDRESS", None)
        env.pop("DISPLAY", None)
        if env_override:
            if is_wsl:
                for k, v in env_override.items():
                    env[k] = _to_bash_path(Path(v), True) if Path(v).is_absolute() else v
                env["WSLENV"] = ":".join(f"{k}/u" for k in env_override)
            else:
                if os.name == "nt":
                    for k, v in env_override.items():
                        env[k] = _to_bash_path(Path(v), False) if Path(v).is_absolute() else v
                else:
                    env.update(env_override)
        return subprocess.run(
            cmd_prefix + [script_arg] + args,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )

    def test_09_bash_n_syntax_all_scripts(self) -> None:
        cmd_prefix, _is_wsl = self._require_bash()
        for script in ALL_SHELL_SCRIPTS:
            proc = subprocess.run(
                cmd_prefix + ["-n"],
                input=script.read_bytes(),
                capture_output=True,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"bash -n failed for {script.relative_to(REPO_ROOT)}: {proc.stderr.decode('utf-8', errors='replace')}",
            )

    def test_10_apply_and_restore_dry_run_non_destructive(self) -> None:
        apply_sh = UBUNTU_DIR / "apply_ubuntu_defaults.sh"
        restore_sh = UBUNTU_DIR / "restore_ubuntu_defaults.sh"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_ov = {
                "HOME": str(root),
                "XDG_DATA_HOME": str(root / "share"),
                "XDG_CONFIG_HOME": str(root / "config"),
                "XDG_STATE_HOME": str(root / "state"),
            }
            p1 = self._run_script(apply_sh, ["--dry-run"], env_ov)
            self.assertEqual(p1.returncode, 0, p1.stderr + p1.stdout)
            self.assertIn("[DRY-RUN]", p1.stdout)
            self.assertIn("daehan-models.xml", p1.stdout)
            self.assertIn("daehan-najeon.xml", p1.stdout)
            self.assertIn("daehan-env.sh", p1.stdout)
            self.assertEqual(list(root.iterdir()), [], "apply --dry-run must create zero files")

            p2 = self._run_script(
                apply_sh,
                ["--a11y-only", "--font-scale", "1.25", "--high-contrast", "1", "--reduce-motion", "1", "--dry-run"],
                env_ov,
            )
            self.assertEqual(p2.returncode, 0, p2.stderr + p2.stdout)
            self.assertIn("text-scaling-factor 1.25", p2.stdout)
            self.assertIn("high-contrast true", p2.stdout)
            self.assertIn("enable-animations false", p2.stdout)
            self.assertNotIn("daehan-models.xml", p2.stdout)
            self.assertEqual(list(root.iterdir()), [], "apply --a11y-only --dry-run must create zero files")

            p3 = self._run_script(apply_sh, ["--a11y-only", "--dry-run"], env_ov)
            self.assertEqual(p3.returncode, 0, p3.stderr + p3.stdout)

            p4 = self._run_script(restore_sh, ["--dry-run"], env_ov)
            self.assertEqual(p4.returncode, 0, p4.stderr + p4.stdout)

            p5 = self._run_script(restore_sh, ["--a11y-only", "--dry-run"], env_ov)
            self.assertEqual(p5.returncode, 0, p5.stderr + p5.stdout)

    def test_11_validation_rejects_invalid_a11y_inputs(self) -> None:
        apply_sh = UBUNTU_DIR / "apply_ubuntu_defaults.sh"
        for bad_scale in ("0.9", "0.99", "1.51", "1.500001", "2.0", "-1.0", "abc", "1."):
            res = self._run_script(apply_sh, ["--dry-run", "--font-scale", bad_scale])
            self.assertNotEqual(res.returncode, 0, f"Expected failure for --font-scale {bad_scale}")

        for good_scale in ("1", "1.0", "1.25", "1.5", "1.50"):
            res = self._run_script(apply_sh, ["--a11y-only", "--dry-run", "--font-scale", good_scale])
            self.assertEqual(res.returncode, 0, f"Expected pass for --font-scale {good_scale}: {res.stderr}")

        for bad_args in (
            ["--dry-run", "--high-contrast", "2"],
            ["--dry-run", "--high-contrast", "true"],
            ["--dry-run", "--reduce-motion", "yes"],
            ["--dry-run", "--unknown-flag"],
        ):
            res = self._run_script(apply_sh, bad_args)
            self.assertNotEqual(res.returncode, 0, f"Expected failure for {bad_args}")

    def test_12_temp_xdg_apply_and_restore_round_trip(self) -> None:
        apply_sh = UBUNTU_DIR / "apply_ubuntu_defaults.sh"
        restore_sh = UBUNTU_DIR / "restore_ubuntu_defaults.sh"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_home = root / "share"
            config_home = root / "config"
            state_home = root / "state"
            # Seed a pre-existing user file to verify backup & exact restore
            prior_env = config_home / "daehan" / "daehan-env.sh"
            prior_env.parent.mkdir(parents=True, exist_ok=True)
            prior_env.write_text("# user prior env\n", encoding="utf-8")

            env_ov = {
                "HOME": str(root),
                "XDG_DATA_HOME": str(data_home),
                "XDG_CONFIG_HOME": str(config_home),
                "XDG_STATE_HOME": str(state_home),
            }
            ap = self._run_script(apply_sh, ["--font-scale", "1.2", "--high-contrast", "1"], env_ov)
            self.assertEqual(ap.returncode, 0, ap.stderr + ap.stdout)

            installed = (
                data_home / "mime" / "packages" / "daehan-models.xml",
                data_home / "gtksourceview-5" / "styles" / "daehan-najeon.xml",
                data_home / "applications" / "daehan-os-console.desktop",
                data_home / "applications" / "daehan-settings.desktop",
                data_home / "applications" / "daehan-game-mode.desktop",
                data_home / "nautilus" / "scripts" / "DAEHAN - 모델로 가져오기",
                data_home / "nautilus" / "scripts" / "DAEHAN - AI 워크스페이스에서 열기",
                data_home / "nautilus" / "scripts" / "DAEHAN - Solace에게 분석 요청",
                prior_env,
            )
            for item in installed:
                self.assertTrue(item.is_file(), f"Expected installed file: {item}")

            backup_dir = state_home / "daehan-najeon" / "ubuntu-defaults-backup"
            self.assertTrue((backup_dir / "dconf-original.tsv").is_file())
            self.assertTrue((backup_dir / "installed-files.list").is_file())

            rp = self._run_script(restore_sh, [], env_ov)
            self.assertEqual(rp.returncode, 0, rp.stderr + rp.stdout)
            for item in installed[:-1]:
                self.assertFalse(item.exists(), f"Expected file removed on restore: {item}")
            self.assertEqual(prior_env.read_text(encoding="utf-8"), "# user prior env\n")
            self.assertFalse(backup_dir.exists(), "Backup dir should be cleaned after full restore")

    def test_13_theme_install_opt_in_ubuntu_defaults_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_ov = {
                "HOME": str(root),
                "XDG_DATA_HOME": str(root / "share"),
                "XDG_CONFIG_HOME": str(root / "config"),
                "XDG_STATE_HOME": str(root / "state"),
            }
            res = self._run_script(INSTALL_SH, ["--dry-run", "--user-only", "--apply-ubuntu-defaults"], env_ov)
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            self.assertIn("apply_ubuntu_defaults.sh --dry-run", res.stdout)
            self.assertIn("daehan-models.xml", res.stdout)
            self.assertEqual(list(root.iterdir()), [], "install.sh --dry-run must modify zero files")


if __name__ == "__main__":
    unittest.main()
