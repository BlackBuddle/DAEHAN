// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Loopback Solace v3.7 MCP tool schemas and execution helpers (`solace_status`, `solace_guide`,
//! `solace_cancel`, `solace_rollback`) (`#![forbid(unsafe_code)]`, `0` external crates).

use std::time::Duration;

use daehan_core::{json_escape_str, JsonValue};

/// JSON array fragments for the 4 Solace v3.7 loopback MCP tools appended to `tools/list`.
pub const SOLACE_MCP_TOOLS_JSON_SUFFIX: &str = concat!(
    r#",{"name":"solace_status","description":"Query DAEHAN Solace v3.7 loopback session FSM, mode, motion profile, and live telemetry.","inputSchema":{"type":"object","properties":{},"additionalProperties":false}}"#,
    r#",{"name":"solace_guide","description":"Request a non-actuating GuideOnly Spotlight overlay plan from DAEHAN Solace.","inputSchema":{"type":"object","properties":{"goal":{"type":"string","description":"User guidance goal"},"session_id":{"type":"string","default":"mcp-solace"},"monitors":{"type":"array","items":{"type":"object"}},"elements":{"type":"array","items":{"type":"object"}}},"required":["goal"],"additionalProperties":false}}"#,
    r#",{"name":"solace_cancel","description":"Immediately preempt active Solace planning/actuation and emit ReleaseAll.","inputSchema":{"type":"object","properties":{"reason":{"type":"string","default":"mcp_cancel"}},"additionalProperties":false}}"#,
    r#",{"name":"solace_rollback","description":"Reset Solace FSM to Idle and dispatch ReleaseAll rollback hook.","inputSchema":{"type":"object","properties":{"session_id":{"type":"string","default":"mcp-solace"}},"additionalProperties":false}}"#
);

/// Execute one of the 4 loopback `solace_*` MCP tools, or return `None` if `name` is not handled here.
pub fn try_exec_solace_mcp_tool(
    mut request_json: impl FnMut(&str, &str, Option<&str>, Duration) -> Result<(u16, String), String>,
    name: &str,
    args: Option<&JsonValue>,
) -> Option<Result<(String, bool), String>> {
    match name {
        "solace_status" => Some(match request_json(
            "GET",
            "/v1/solace/status",
            None,
            Duration::from_secs(5),
        ) {
            Ok((code, body)) => Ok((body, code >= 400)),
            Err(e) => Ok((e, true)),
        }),
        "solace_guide" => {
            let goal = match args
                .and_then(|a| a.get("goal"))
                .and_then(JsonValue::as_str)
                .filter(|s| !s.trim().is_empty())
            {
                Some(g) => g,
                None => return Some(Err("solace_guide requires non-empty 'goal' string".to_owned())),
            };
            let session_id = args
                .and_then(|a| a.get("session_id"))
                .and_then(JsonValue::as_str)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("mcp-solace");
            let mut fields = vec![
                format!("\"session_id\":{}", json_escape_str(session_id)),
                format!("\"goal\":{}", json_escape_str(goal)),
                "\"mode\":\"GuideOnly\"".to_owned(),
            ];
            if let Some(monitors) = args.and_then(|a| a.get("monitors")) {
                if monitors.as_array().is_none() {
                    return Some(Err("solace_guide 'monitors' must be an array".to_owned()));
                }
                fields.push(format!("\"monitors\":{}", monitors.to_json_string()));
            }
            if let Some(elements) = args.and_then(|a| a.get("elements")) {
                if elements.as_array().is_none() {
                    return Some(Err("solace_guide 'elements' must be an array".to_owned()));
                }
                fields.push(format!("\"elements\":{}", elements.to_json_string()));
            }
            let payload = format!("{{{}}}", fields.join(","));
            Some(match request_json(
                "POST",
                "/v1/solace/plan",
                Some(&payload),
                Duration::from_secs(60),
            ) {
                Ok((code, body)) => Ok((body, code >= 400)),
                Err(e) => Ok((e, true)),
            })
        }
        "solace_cancel" => {
            let reason = args
                .and_then(|a| a.get("reason"))
                .and_then(JsonValue::as_str)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("mcp_cancel");
            let payload = format!("{{\"reason\":{}}}", json_escape_str(reason));
            Some(match request_json(
                "POST",
                "/v1/solace/cancel",
                Some(&payload),
                Duration::from_secs(5),
            ) {
                Ok((code, body)) => Ok((body, code >= 400)),
                Err(e) => Ok((e, true)),
            })
        }
        "solace_rollback" => {
            let session_id = args
                .and_then(|a| a.get("session_id"))
                .and_then(JsonValue::as_str)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("mcp-solace");
            let payload = format!("{{\"session_id\":{}}}", json_escape_str(session_id));
            Some(match request_json(
                "POST",
                "/v1/solace/rollback",
                Some(&payload),
                Duration::from_secs(5),
            ) {
                Ok((code, body)) => Ok((body, code >= 400)),
                Err(e) => Ok((e, true)),
            })
        }
        _ => None,
    }
}
