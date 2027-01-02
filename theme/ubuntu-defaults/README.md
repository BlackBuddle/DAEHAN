# DAEHAN Ubuntu 24.04 기본 UI·프로그램 맞춤 설정 (`theme/ubuntu-defaults/`)

Ubuntu 24.04 LTS / GNOME Shell 46 환경의 기본 데스크톱 UI와 기본 앱을 **사용자 공간(무파괴·`sudo` 미사용)** 에서 DAEHAN OS **Couture Ottchil & Optical Nacre** 체계(보라/마젠타 색조 `0%`)로 일관되게 연동하는 패키지입니다.

## 1. 변경 항목

| 구성 요소 | 설치 경로 (`XDG` 기준) | 주요 내용 |
|---|---|---|
| GNOME 사용자 프로필 (`daehan-ubuntu-profile.dconf`) | 사용자 `dconf` DB | 고정 독 앱 6종(`daehan-os-console`, `daehan-solace`, Nautilus, Terminal, TextEditor, Firefox), 24시간 시계·배터리 % 표시, 텔레메트리 비활성화, 다크 모드 및 `Daehan-Najeon` GTK/아이콘 테마, 단축키(`Super+a`, `Super+Shift+d`, `Super+Shift+g`, `Super+Alt+1..8`) |
| AI 모델 MIME 정의 (`mime/daehan-models.xml`) | `$XDG_DATA_HOME/mime/packages/` | `.gguf`, `.safetensors`, `.daehan-hot`(`DHHOT002`), `.daehan-slab`/`dhslab`(`DHSLAB02`) 인식 및 아이콘 연결 |
| 텍스트 편집기 스타일 (`gtksourceview-5/daehan-najeon.xml`) | `$XDG_DATA_HOME/gtksourceview-5/styles/` | GNOME Text Editor(`org.gnome.TextEditor`)용 Couture Ottchil(`#080B0E` 흑칠 배경, `#4FD1BE` 청자, `#D8C292` 황금) 구문 강조 테마 |
| 데스크톱 실행기 3종 (`desktop-entries/*.desktop`) | `$XDG_DATA_HOME/applications/` | `DAEHAN OS 관제 콘솔`, `DAEHAN 통합 설정`, `DAEHAN 게임 모드`(루프백 `http://127.0.0.1:8080` 전환) |
| Nautilus 우클릭 스크립트 3종 (`nautilus-scripts/`) | `$XDG_DATA_HOME/nautilus/scripts/` | `DAEHAN - 모델로 가져오기`, `DAEHAN - AI 워크스페이스에서 열기`, `DAEHAN - Solace에게 분석 요청` |
| 셸 환경 스니펫 (`shell/daehan-env.sh`) | `$XDG_CONFIG_HOME/daehan/daehan-env.sh` | `OPENAI_BASE_URL`, `DAEHAN_API_URL` 및 `daehan-status`, `daehan-game`, `daehan-models`, `daehan-console` 함수 제공 |

## 2. 적용 방법

사전 확인(`--dry-run`)으로 변경 예정 내역을 먼저 검토하시기 바랍니다.

```bash
# 변경 예정 항목만 출력 (파일·dconf 수정 없음)
bash theme/ubuntu-defaults/apply_ubuntu_defaults.sh --dry-run

# 전체 사용자 공간 기본 설정 적용 (sudo 불필요)
bash theme/ubuntu-defaults/apply_ubuntu_defaults.sh

# 접근성 설정만 개별 동기화 (글꼴 배율 1.0~1.5, 고대비 0|1, 모션 축소 0|1)
bash theme/ubuntu-defaults/apply_ubuntu_defaults.sh \
  --a11y-only --font-scale 1.25 --high-contrast 1 --reduce-motion 1

# 메인 테마 설치 스크립트와 함께 선택 적용
bash theme/install.sh --user-only --apply-ubuntu-defaults
```

셸 헬퍼 함수를 터미널에서 사용하려면 `~/.bashrc` 또는 `~/.zshrc`에 아래 한 줄을 추가하시기 바랍니다.

```bash
source "${XDG_CONFIG_HOME:-$HOME/.config}/daehan/daehan-env.sh"
```

## 3. 자동 백업 및 복원 방법

최초 적용 시 기존 `dconf` 키 값과 덮어쓴 사용자 파일은 `$XDG_STATE_HOME/daehan-najeon/ubuntu-defaults-backup/`에 자동 백업됩니다. 언제든 아래 명령으로 원상 복원할 수 있습니다.

```bash
# 복원 예정 내역 확인
bash theme/ubuntu-defaults/restore_ubuntu_defaults.sh --dry-run

# 전체 복원 (원래 dconf 값 복원 및 설치 파일 제거)
bash theme/ubuntu-defaults/restore_ubuntu_defaults.sh

# 접근성 키만 복원
bash theme/ubuntu-defaults/restore_ubuntu_defaults.sh --a11y-only
```
