# 새벽 원격 호출을 위한 Windows 개발 환경 조사

2026-12-30 · Astra-2 · 로컬 Windows NT 10.0.26300.0

**우선안은 Windows 클라이언트에서 OpenSSH로 Ubuntu의 로컬 추론 API에 연결하는 방식이다.** 노트북의 Tailscale과 SSH 클라이언트를 재사용할 수 있다. 데스크톱의 Ubuntu, RTX 4070 SUPER 12GB, i7-13700K, RAM 31GB는 의뢰 조건이다. 이번 조사에서 데스크톱에 접속하지 않았다.

## 1. 로컬 설치 근거

E1은 파일·설정 확인, E2는 명령 성공, E3는 실제 대상 상태 확인이다. 버전은 명령 출력에서 발췌했다. PATH 검색은 PowerShell Get-Command 기준이다.

| 분류 | 관찰 | 근거 |
|---|---|---|
| Python | 기본 3.12.10, 3.14 및 Astral CPython 3.12.16 등록 | E2 python -V, py -0. 기본 경로는 ~/AppData/Local/Programs/Python/Python312 |
| 환경 관리 | uv 0.13.7, pixi 0.56.0, pip 25.0.1 | E2 uv 및 pixi --version, E1 Python312/Lib/site-packages/pip-25.0.1.dist-info |
| JS | Node v26.13.0, npm 11.20.0, pnpm 12.30.1 | E2 node -v. E1 C:/Program Files/nodejs/node_modules/npm 및 ~/AppData/Roaming/npm/node_modules/pnpm의 package.json |
| 컴파일·버전 관리 | rustc 및 cargo 1.99.1, Git 2.51.0.windows.2, gh 2.103.3 | E2 rustc -V, cargo -V, git --version, gh --version |
| 가상화 | WSL 2.5.9.0, 현재 사용자 배포판 이름 0개 | E2 wsl --version 첫 줄 숫자, wsl -l -q 종료 0. 출력 인코딩 일부 깨짐 |
| 원격 | Tailscale 1.106.6, OpenSSH_for_Windows_9.5p2, scp와 sftp 존재 | E2 tailscale version, ssh -V, Get-Command. E3 Get-Service Tailscale 및 tailscale status --json의 BackendState 모두 Running |
| 에이전트 | Orca 1.4.321, agy 1.6.4, Codex 0.180.0, Claude 2.1.358.0 | E2 orca 및 agy --version. E1 npm 전역 @openai/codex/package.json, ~/.local/bin/claude.exe 제품 버전 |
| 기타 | winget, rg, nvidia-smi, clew | Get-Command로 경로 확인. clew --version은 사용법만 출력. GPU 가동 여부 미확인 |

**PATH에서 찾지 못한 명령**은 conda, mamba, poetry, bun, yarn, deno, go, docker, docker-compose, podman, kubectl, ros, roscore, ros2, pio, platformio, ollama, llama-cli, llama-server, lmstudio, lms, gemini, cmake, gcc, cl, fd, jq, scoop, choco다. clew-sh 내장 fd는 사용 가능했다. ~/.conda, ~/.bun, ~/.platformio 디렉터리는 존재한다. 해당 경로의 제한 검색에서 bun.exe, pio.exe, platformio.exe를 찾지 못했다. 별도 드라이브나 IDE 전용 설치 여부는 미확인이다.

## 2. MCP와 작업 환경

- E2 orca mcp list --json은 servers 0개, orca environment list --json은 environments 0개다. orca host list --json은 local 1개와 ssh 3개다. 등록 상태만 확인했다.
- E1 ~/.codex/config.toml 49행과 406행에 clew-sh 및 codebase-memory-mcp가 등록됐다. ~/.clew/bin에 두 실행 파일과 clew, clew-hook, clew-ui가 있다. 세션에 두 도구가 노출됐고 clew-sh의 run_batch를 실제 사용했다. codebase-memory-mcp 호출은 시험하지 않았다.
- E1 ~/.clew에는 agents, profile, skills, mode.json, runtime.json이 있다. ~/.agents에는 collaboration.md와 skills가 있다. ~/.codex에는 AGENTS.md, rules, skills, plugins가 있다. ~/.claude에는 CLAUDE.md, agents, hooks, plugins, skills, projects가 있다. ~/.gemini에는 antigravity, antigravity-cli, antigravity-ide, settings.json이 있다. Claude와 Gemini의 각 settings.json에서 mcpServers 문자열은 발견되지 않았다. 다른 등록 경로는 미확인이다.
- E3 이번 작업은 Orca orchestration brief로 배정받았다. D:/04_Keep/orca 관리/custom-plugins 아래 my-remote-activity-monitor, my-antigravity-swarm-hive, my-snippets에 각각 orca-plugin.json과 src가 있다. 모니터 README 3·7행에 SSH가 언급된다. 플러그인 활성 여부는 미확인이다.
- E1 D:/04_Keep/CRAFTANYTHING/pyproject.toml은 Python 3.12 이상, build123d, MuJoCo, PyQt6, WebEngine, mcp 2.3 이상 3 미만을 선언한다. .venv/Lib/site-packages에 mcp-2.3.0.dist-info가 있다. craft/mcp/__main__.py 12~13행에 stdio가 있고 tools.py 55~57행에 MCPServer가 있다. Windows의 CAD 도구와 GUI는 유지하고 새벽에는 추론 요청만 전달하는 구성이 적합하다.

## 3. 접속 구조와 설계 제안

E1 ~/.ssh/config의 Host 별칭은 jetson, zemma-tc, nova-train이다. Port 지시문은 1개다. Include, ProxyJump, LocalForward, RemoteForward, DynamicForward는 발견되지 않았다. Orca 호스트와 별칭의 대응이나 새벽 대상은 단정할 수 없다. E2 netsh interface portproxy show all에서 포워딩 규칙 형식과 일치한 행은 0개다. 실행 중인 별도 터널은 미확인이다. sshd, plink, wireguard, openvpn, ngrok, cloudflared, frpc는 PATH에서 발견되지 않았다. Windows 서비스 조회에서 sshd와 com.docker.service는 반환되지 않았다.

다음은 미구현 제안이다. 포트는 예시이며 현재 설정값이 아니다.

1. **경로 선택** — 전용 SSH 별칭을 만들고 외부에서는 Tailscale, 같은 네트워크에서는 검증된 LAN 주소를 선택한다. 대상 호스트의 신원을 확인한 후 연결한다. 등록된 다른 장비로 자동 전환하지 않는다.
2. **인증과 포트** — Ubuntu 전용 일반 계정에 공개키 인증을 적용한다. 호스트 지문을 별도 경로에서 대조한다. SSH는 기본 TCP 22 또는 별칭별 설정을 따른다. 접근 범위는 허용한 장치와 사용자로 제한한다. 공유기 인바운드 포워딩은 두지 않는다. [Ubuntu OpenSSH 안내](https://documentation.ubuntu.com/server/how-to/security/openssh-server/)
3. **터널** — Ubuntu API는 localhost TCP 8080에만 바인딩한다. Windows에서는 `ssh -N -o ExitOnForwardFailure=yes -L localhost:18080:localhost:8080 saebyeok` 형태로 연결한다. saebyeok은 신규 별칭 예시다. 다중 사용자 환경에서는 API 자체 인증도 적용한다. [OpenSSH 로컬 전달 설명](https://man.openbsd.org/ssh#L)
4. **호출** — Windows stdio MCP 어댑터가 HTTP로 상태와 모델 목록을 조회한다. 생성 요청은 JSON, 점진 출력은 SSE로 제안한다. 민감한 로컬 파일 경로나 전체 프로젝트를 자동 전송하지 않는다. 진단 로그는 요청 식별자, 지연, 오류 분류만 남긴다.
5. **UX** — 네트워크 연결, SSH 인증, 로컬 포트 충돌, API 응답, 모델 적재를 따로 표시한다. 연결 시간 제한과 첫 출력 대기 시간을 분리한다. 취소 시 서버 작업도 중단한다. 재연결 후 요청 상태를 조회해 중복 생성을 막는다.

## 4. 한계 및 인계

초기 PowerShell 복합 조회 일부가 `[clew-guard:unbalanced-quote] 따옴표 또는 묶음의 짝이 맞지 않습니다. (quote)`로 차단됐다. 허용 설정은 변경하지 않았다. 개별 조회와 내장 검색으로 위 항목을 확인했다. 빈 Orca 목록에 Get-Member를 적용해 발생한 오류는 Count 직접 조회로 해소했다.

조사 대상 변경은 없다. 린터·타입 검사·테스트는 조사 문서에 해당 사항이 없다. 원격 접속, Ubuntu 서비스·방화벽·GPU, 실제 API 호환성, 추론 지연과 동시 처리량은 미검증이다.

**다음 검토 요청** — Ubuntu 담당자가 새벽 호스트의 신원과 바인딩 포트를 확인한 뒤 Windows에서 상태 조회, 첫 출력, 취소, 연결 단절 후 중복 요청 여부를 검증한다.
