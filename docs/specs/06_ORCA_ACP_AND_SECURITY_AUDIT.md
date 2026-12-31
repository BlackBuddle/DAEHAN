# Orca 로컬 직결(ACP · OpenCode2 · 플러그인) 실증 및 원격 보안 게이트웨이 감사

> 작성: Carbon 워커 2 (`Orca & Remote Gateway Architect`, 2026-12-30)
> 실증 기준: Orca `v1.4.327` (`/opt/Orca/resources/orcad-template/orcad-server.js`) · `BlackBuddle/DAEHAN` (`openai_server.rs`, `agent_compat.rs`, `mcp_server.rs`, `agent_connect.rs`)

---

## 1. Orca 커스텀 ACP 실증 결과 (`observed`)

| 검증 항목 | 판정 | 실증 근거 |
| :--- | :---: | :--- |
| 새 에이전트 ID(`--agent saebyeok`) 추가 | **불가** | `orcad-server.js` `c6c` 26종 정적 배열 고정 (`!Aao.includes(r)` 시 거부) |
| 플러그인 `contributes.agentHarnesses` 등록 | **불가 (예약)** | `references/manifest.md:54` `Reserved (must stay empty arrays)` + `.strict()` 스키마 검증 |
| 내장 ACP 슬롯 바이너리 교체 (`agentCmdOverrides`) | **가능 (21종)** | `opencode2`, `qwen-code`, `qoder-cn` 등 `ignoreAgentCommandSetting !== true` 슬롯 교체 가능 (`kiro`/`dsh`는 차단) |

### 확정 2+1 계층 Orca 연동 전략
1. **1순위 정석 경로 (`OpenCode 2` + `saebyeok connect opencode2 --apply`)**:
   - `~/.config/opencode/opencode.json`에 `"saebyeok"` 프로바이더(`@ai-sdk/openai-compatible`, `baseURL: "http://127.0.0.1:<포트>/v1"`, `apiKey: "{file:~/.config/saebyeok/local_infer.token}"`) 및 `capabilities.reasoning.effort` 자동 병합.
   - Orca 새 채팅에서 `OpenCode 2` → 모델 **`새벽 · <모델명>`** + Effort(`low`/`medium`/`high`) 네이티브 선택.
2. **2순위 순수 단일 바이너리 경로 (`saebyeok acp` + `agentCmdOverrides`)**:
   - `saebyeok --version` (`saebyeok 2.1.0 (acp-1)`) + stdio JSON-RPC 2.0 `protocolVersion: 1` (`initialize`, `session/new`, `session/prompt`, `session/update`, `session/request_permission`, `session/cancel`).
3. **보조 UX (`local.saebyeok-orca` 플러그인, `manifestVersion: 2`, `trusted-worker`)**:
   - `contributes.mcpServers` 자동 주입 + 우측 VRAM/모델/Evict 패널 + 하단 StatusBar + 단축키(`Mod+Shift+Y`) 새 채팅 런처.

---

## 2. `DAEHAN` 원본 보안 결함 4건 감사 및 Pre-Body 5단 게이트 개조

- **발견 결함 (`openai_server.rs` 1,535줄)**:
  1. 무인증 노출 (심지어 `POST /v1/shutdown` 및 임의 경로 `POST /v1/models/load` 포함)
  2. `Host` / `Origin` 미검증
  3. 인증 전 최대 `8 MiB` 본문 선읽기 (`760~785행`)
  4. GBNF `json_schema` · `reasoning_effort` · Gemini `:generateContent` 부재
- **필수 개조 (7대 보안 불변식)**:
  1. 루프백 전용 바인딩(`0.0.0.0` 기동 거부) + `tailscale serve` HTTPS 단일 경로 (`Funnel=OFF`)
  2. **Pre-Body 5단 게이트** (본문 1바이트 읽기 전 차단): `Transfer-Encoding` `411` → `Host` 화이트리스트 `421` → `Origin` 정확 일치 `403` → 기기별 Bearer 토큰(`sbt_<id>.<secret>`) 상수시간 해시 검증 & Scope RBAC(`infer`/`mcp`/`admin`) `401/403` (10회 실패 시 `429 Retry-After: 300`, `?key=` 쿼리스트링 `400` 거부) → 엔드포인트별 `Content-Length` 캡(`16KiB`/`256KiB`/`2MiB`/`12MiB`) `413`
  3. `/v1/shutdown` 제거, `/v1/models/load`는 `models.toml` SHA-256 핀 `model_id`만 허용
  4. **비-자동 클라우드 폴백** (`fallback_performed: false`, `503 vram_leased_by_training`)
  5. 클라이언트 단절 시 `50 ms` 이내 GPU 디코드 즉시 중단
  6. 프롬프트/응답 본문 비저장 감사 로그 (`audit.jsonl`, `0600`)
  7. MCP 출력 `<data source="...">` 경계 태그 + 256B 시크릿 스크러버 + 256KiB 프레임 상한 + 8,800B 응답 캡
