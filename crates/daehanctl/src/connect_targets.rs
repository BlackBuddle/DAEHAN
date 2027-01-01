// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure merge and template renderers for `daehanctl connect` (`antigravity`, `opencode`,
//! `codex`, `herdr`, `orca`, `claude-code`, `cline`) (`#![forbid(unsafe_code)]`, `0` external crates).

use std::collections::BTreeMap;
use std::path::PathBuf;

use daehan_core::{json_escape_str, parse_json, JsonValue};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConnectTarget {
    Antigravity,
    OpenCode,
    Codex,
    Herdr,
    Orca,
    ClaudeCode,
    Cline,
    All,
}

#[derive(Debug, Clone)]
pub struct ConnectOptions {
    pub target: ConnectTarget,
    pub apply: bool,
    pub workspace_dir: Option<PathBuf>,
    pub endpoint: String,
    pub model: String,
    pub daehanctl_bin: String,
    pub ssh_host: Option<String>,
    pub home_dir: PathBuf,
}

pub const DEFAULT_MODEL_NAME: &str = "qwen4-35b-a3b";
pub const TOML_BEGIN_MARKER: &str = "# BEGIN DAEHAN MANAGED";
pub const TOML_END_MARKER: &str = "# END DAEHAN MANAGED";
const OPENCODE_SCHEMA_URL: &str = "https://opencode.ai/config.json";
const OPENCODE_CONTEXT_LIMIT: i64 = 32_768;
const OPENCODE_OUTPUT_LIMIT: i64 = 8_192;

/// Pretty-print a [`JsonValue`] deterministically with 2-space indentation.
#[must_use]
pub fn format_json_pretty(val: &JsonValue, indent: usize) -> String {
    let mut out = String::new();
    write_json_pretty(val, indent, &mut out);
    out
}

fn write_json_pretty(val: &JsonValue, indent: usize, out: &mut String) {
    use std::fmt::Write as _;
    match val {
        JsonValue::Null
        | JsonValue::Bool(_)
        | JsonValue::Int(_)
        | JsonValue::Float(_)
        | JsonValue::String(_) => {
            val.write_json_into(out);
        }
        JsonValue::Array(arr) => {
            if arr.is_empty() {
                out.push_str("[]");
                return;
            }
            let all_scalars = arr
                .iter()
                .all(|v| !matches!(v, JsonValue::Array(_) | JsonValue::Object(_)));
            if all_scalars && arr.len() <= 8 {
                out.push('[');
                for (idx, item) in arr.iter().enumerate() {
                    if idx > 0 {
                        out.push_str(", ");
                    }
                    item.write_json_into(out);
                }
                out.push(']');
                return;
            }
            out.push_str("[\n");
            let child_indent = indent + 2;
            for (idx, item) in arr.iter().enumerate() {
                for _ in 0..child_indent {
                    out.push(' ');
                }
                write_json_pretty(item, child_indent, out);
                if idx + 1 < arr.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            for _ in 0..indent {
                out.push(' ');
            }
            out.push(']');
        }
        JsonValue::Object(map) => {
            if map.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push_str("{\n");
            let child_indent = indent + 2;
            let len = map.len();
            for (idx, (k, v)) in map.iter().enumerate() {
                for _ in 0..child_indent {
                    out.push(' ');
                }
                let _ = write!(out, "{}: ", json_escape_str(k));
                write_json_pretty(v, child_indent, out);
                if idx + 1 < len {
                    out.push(',');
                }
                out.push('\n');
            }
            for _ in 0..indent {
                out.push(' ');
            }
            out.push('}');
        }
    }
}

/// Build `(binary, args)` for local or SSH `BatchMode=yes` `daehanctl mcp-serve`.
#[must_use]
pub fn mcp_command_and_args(opts: &ConnectOptions) -> (String, Vec<String>) {
    if let Some(ref host) = opts.ssh_host {
        (
            "ssh".to_owned(),
            vec![
                "-o".to_owned(),
                "BatchMode=yes".to_owned(),
                "--".to_owned(),
                host.clone(),
                "~/.local/bin/daehanctl".to_owned(),
                "mcp-serve".to_owned(),
                "--bridge-url".to_owned(),
                opts.endpoint.clone(),
            ],
        )
    } else {
        (
            opts.daehanctl_bin.clone(),
            vec![
                "mcp-serve".to_owned(),
                "--bridge-url".to_owned(),
                opts.endpoint.clone(),
            ],
        )
    }
}

/// Build full argv vector `["<bin_or_ssh>", ...]` for OpenCode's `"mcp"."daehan"."command"` schema.
#[must_use]
pub fn mcp_command_argv(opts: &ConnectOptions) -> Vec<String> {
    let (cmd, mut args) = mcp_command_and_args(opts);
    let mut argv = Vec::with_capacity(1 + args.len());
    argv.push(cmd);
    argv.append(&mut args);
    argv
}

fn build_mcp_server_entry(opts: &ConnectOptions) -> JsonValue {
    let (cmd, args) = mcp_command_and_args(opts);
    let mut entry = BTreeMap::new();
    entry.insert("command".to_owned(), JsonValue::String(cmd));
    entry.insert(
        "args".to_owned(),
        JsonValue::Array(args.into_iter().map(JsonValue::String).collect()),
    );
    JsonValue::Object(entry)
}

/// Idempotently merge `"mcpServers"."daehan"` into Antigravity / Claude Code JSON config
/// while preserving 100% of existing keys and third-party MCP servers.
pub fn merge_mcp_json_config(
    existing_text: Option<&str>,
    opts: &ConnectOptions,
) -> Result<String, String> {
    let mut root_map = match existing_text {
        Some(raw) if !raw.trim().is_empty() => match parse_json(raw) {
            Ok(JsonValue::Object(map)) => map,
            Ok(_) => return Err("existing JSON config root must be a JSON object".to_owned()),
            Err(e) => return Err(format!("existing JSON config is invalid: {e}")),
        },
        _ => BTreeMap::new(),
    };

    let mut servers_map = match root_map.remove("mcpServers") {
        Some(JsonValue::Object(map)) => map,
        Some(_) => {
            return Err("existing JSON config field 'mcpServers' is not a JSON object".to_owned());
        }
        None => BTreeMap::new(),
    };

    servers_map.insert("daehan".to_owned(), build_mcp_server_entry(opts));
    root_map.insert("mcpServers".to_owned(), JsonValue::Object(servers_map));

    let mut out = format_json_pretty(&JsonValue::Object(root_map), 0);
    out.push('\n');
    Ok(out)
}

/// Idempotently merge `"provider"."daehan"` and `"mcp"."daehan"` (`command: [...]` array schema)
/// into `opencode.json` while preserving 100% of existing `provider`, `mcp`, `plugin`,
/// `instructions`, skills, and unrelated user fields.
pub fn merge_opencode_json_config(
    existing_text: Option<&str>,
    opts: &ConnectOptions,
) -> Result<String, String> {
    let mut root_map = match existing_text {
        Some(raw) if !raw.trim().is_empty() => match parse_json(raw) {
            Ok(JsonValue::Object(map)) => map,
            Ok(_) => return Err("existing opencode.json root must be a JSON object".to_owned()),
            Err(e) => return Err(format!("existing opencode.json is invalid: {e}")),
        },
        _ => BTreeMap::new(),
    };

    if !root_map.contains_key("$schema") {
        root_map.insert(
            "$schema".to_owned(),
            JsonValue::String(OPENCODE_SCHEMA_URL.to_owned()),
        );
    }

    // 1. Merge provider.daehan preserving all other providers & other models inside provider.daehan
    let mut provider_map = match root_map.remove("provider") {
        Some(JsonValue::Object(map)) => map,
        Some(_) => return Err("existing opencode.json field 'provider' is not a JSON object".to_owned()),
        None => BTreeMap::new(),
    };
    let mut daehan_provider = match provider_map.remove("daehan") {
        Some(JsonValue::Object(map)) => map,
        Some(_) => return Err("existing opencode.json field 'provider.daehan' is not a JSON object".to_owned()),
        None => BTreeMap::new(),
    };
    daehan_provider.insert(
        "npm".to_owned(),
        JsonValue::String("@ai-sdk/openai-compatible".to_owned()),
    );
    daehan_provider.insert("name".to_owned(), JsonValue::String("DAEHAN Local".to_owned()));

    let base_url = format!("{}/v1", opts.endpoint.trim_end_matches('/'));
    let mut options_map = match daehan_provider.remove("options") {
        Some(JsonValue::Object(map)) => map,
        _ => BTreeMap::new(),
    };
    options_map.insert("baseURL".to_owned(), JsonValue::String(base_url));
    options_map.insert("apiKey".to_owned(), JsonValue::String("daehan-local".to_owned()));
    daehan_provider.insert("options".to_owned(), JsonValue::Object(options_map));

    let mut models_map = match daehan_provider.remove("models") {
        Some(JsonValue::Object(map)) => map,
        _ => BTreeMap::new(),
    };
    let mut limit_map = BTreeMap::new();
    limit_map.insert("context".to_owned(), JsonValue::Int(OPENCODE_CONTEXT_LIMIT));
    limit_map.insert("output".to_owned(), JsonValue::Int(OPENCODE_OUTPUT_LIMIT));

    let mut model_entry = BTreeMap::new();
    model_entry.insert(
        "name".to_owned(),
        JsonValue::String(format!("{} (DAEHAN)", opts.model)),
    );
    model_entry.insert("tool_call".to_owned(), JsonValue::Bool(true));
    model_entry.insert("reasoning".to_owned(), JsonValue::Bool(true));
    model_entry.insert("limit".to_owned(), JsonValue::Object(limit_map));
    models_map.insert(opts.model.clone(), JsonValue::Object(model_entry));
    daehan_provider.insert("models".to_owned(), JsonValue::Object(models_map));

    provider_map.insert("daehan".to_owned(), JsonValue::Object(daehan_provider));
    root_map.insert("provider".to_owned(), JsonValue::Object(provider_map));

    // 2. Merge mcp.daehan preserving all other MCP servers (STRICTLY `"mcp"` + array `"command"`)
    let mut mcp_map = match root_map.remove("mcp") {
        Some(JsonValue::Object(map)) => map,
        Some(_) => return Err("existing opencode.json field 'mcp' is not a JSON object".to_owned()),
        None => BTreeMap::new(),
    };
    let mut mcp_daehan = BTreeMap::new();
    mcp_daehan.insert("type".to_owned(), JsonValue::String("local".to_owned()));
    mcp_daehan.insert(
        "command".to_owned(),
        JsonValue::Array(
            mcp_command_argv(opts)
                .into_iter()
                .map(JsonValue::String)
                .collect(),
        ),
    );
    mcp_daehan.insert("enabled".to_owned(), JsonValue::Bool(true));
    mcp_map.insert("daehan".to_owned(), JsonValue::Object(mcp_daehan));
    root_map.insert("mcp".to_owned(), JsonValue::Object(mcp_map));

    let mut out = format_json_pretty(&JsonValue::Object(root_map), 0);
    out.push('\n');
    Ok(out)
}

fn render_codex_managed_block(opts: &ConnectOptions) -> String {
    let (cmd, args) = mcp_command_and_args(opts);
    let args_toml = args
        .iter()
        .map(|a| json_escape_str(a))
        .collect::<Vec<_>>()
        .join(", ");
    let base_url = format!("{}/v1", opts.endpoint.trim_end_matches('/'));
    format!(
        "{TOML_BEGIN_MARKER}\n\
         [model_providers.daehan]\n\
         name = \"DAEHAN Local\"\n\
         base_url = {}\n\
         wire_api = \"responses\"\n\
         env_key = \"DAEHAN_API_KEY\"\n\
         \n\
         [profiles.daehan]\n\
         model_provider = \"daehan\"\n\
         model = {}\n\
         \n\
         [mcp_servers.daehan]\n\
         command = {}\n\
         args = [{args_toml}]\n\
         {TOML_END_MARKER}",
        json_escape_str(&base_url),
        json_escape_str(&opts.model),
        json_escape_str(&cmd),
    )
}

fn is_daehan_managed_toml_table(trimmed_line: &str) -> bool {
    let no_comment = trimmed_line.split('#').next().unwrap_or("").trim();
    matches!(
        no_comment,
        "[model_providers.daehan]" | "[profiles.daehan]" | "[mcp_servers.daehan]"
    )
}

/// Idempotently merge the `# BEGIN DAEHAN MANAGED ... # END DAEHAN MANAGED` Codex TOML block.
pub fn merge_codex_toml(existing_text: Option<&str>, opts: &ConnectOptions) -> Result<String, String> {
    let block = render_codex_managed_block(opts);
    let raw = match existing_text {
        Some(t) if !t.is_empty() => t,
        _ => return Ok(format!("{block}\n")),
    };

    let lines: Vec<&str> = raw.lines().collect();
    let begin_positions: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter_map(|(idx, l)| (l.trim() == TOML_BEGIN_MARKER).then_some(idx))
        .collect();
    let end_positions: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter_map(|(idx, l)| (l.trim() == TOML_END_MARKER).then_some(idx))
        .collect();
    if begin_positions.len() > 1 || end_positions.len() > 1 {
        return Err(format!(
            "duplicate '{TOML_BEGIN_MARKER}' / '{TOML_END_MARKER}' markers in Codex config.toml"
        ));
    }

    match (begin_positions.first().copied(), end_positions.first().copied()) {
        (Some(b), Some(e)) if b <= e => {
            for l in lines[..b].iter().chain(lines[e + 1..].iter()) {
                let t = l.trim();
                if is_daehan_managed_toml_table(t) {
                    return Err(format!(
                        "existing Codex config.toml already declares '{t}' outside managed markers; remove or move inside markers"
                    ));
                }
            }
            for l in &lines[e + 1..] {
                let t = l.trim();
                if t.is_empty() || t.starts_with('#') {
                    continue;
                }
                if t.starts_with('[') {
                    break;
                }
                return Err(format!(
                    "top-level TOML key '{t}' follows '{TOML_END_MARKER}' and would be swallowed by [mcp_servers.daehan]; move top-level keys above the managed block"
                ));
            }
            let mut out_lines: Vec<String> = Vec::with_capacity(lines.len() + 16);
            for l in &lines[..b] {
                out_lines.push((*l).to_owned());
            }
            for bl in block.lines() {
                out_lines.push(bl.to_owned());
            }
            for l in &lines[e + 1..] {
                out_lines.push((*l).to_owned());
            }
            let mut out = out_lines.join("\n");
            out.push('\n');
            Ok(out)
        }
        (None, None) => {
            for l in &lines {
                let t = l.trim();
                if is_daehan_managed_toml_table(t) {
                    return Err(format!(
                        "existing Codex config.toml already declares '{t}' outside managed markers; refusing duplicate table emission"
                    ));
                }
            }
            let trimmed_end = raw.trim_end_matches(['\r', '\n']);
            if trimmed_end.is_empty() {
                Ok(format!("{block}\n"))
            } else {
                Ok(format!("{trimmed_end}\n\n{block}\n"))
            }
        }
        _ => Err(format!(
            "unbalanced '{TOML_BEGIN_MARKER}' / '{TOML_END_MARKER}' markers in Codex config.toml"
        )),
    }
}

/// Idempotently merge `"mcpServers"."daehan"` into Cline's `cline_mcp_settings.json`
/// while preserving 100% of existing keys and third-party MCP servers.
pub fn merge_cline_mcp_json_config(
    existing_text: Option<&str>,
    opts: &ConnectOptions,
) -> Result<String, String> {
    let mut root_map = match existing_text {
        Some(raw) if !raw.trim().is_empty() => match parse_json(raw) {
            Ok(JsonValue::Object(map)) => map,
            Ok(_) => return Err("existing Cline MCP config root must be a JSON object".to_owned()),
            Err(e) => return Err(format!("existing Cline MCP config is invalid: {e}")),
        },
        _ => BTreeMap::new(),
    };

    let mut servers_map = match root_map.remove("mcpServers") {
        Some(JsonValue::Object(map)) => map,
        Some(_) => {
            return Err("existing Cline MCP config field 'mcpServers' is not a JSON object".to_owned());
        }
        None => BTreeMap::new(),
    };

    let (cmd, args) = mcp_command_and_args(opts);
    let mut entry = match servers_map.remove("daehan") {
        Some(JsonValue::Object(map)) => map,
        _ => BTreeMap::new(),
    };
    entry.insert("command".to_owned(), JsonValue::String(cmd));
    entry.insert(
        "args".to_owned(),
        JsonValue::Array(args.into_iter().map(JsonValue::String).collect()),
    );
    entry
        .entry("disabled".to_owned())
        .or_insert(JsonValue::Bool(false));
    entry
        .entry("alwaysAllow".to_owned())
        .or_insert_with(|| JsonValue::Array(Vec::new()));
    servers_map.insert("daehan".to_owned(), JsonValue::Object(entry));
    root_map.insert("mcpServers".to_owned(), JsonValue::Object(servers_map));

    let mut out = format_json_pretty(&JsonValue::Object(root_map), 0);
    out.push('\n');
    Ok(out)
}

/// Idempotently merge `# BEGIN DAEHAN MANAGED ... # END DAEHAN MANAGED` instructions into
/// workspace `.clinerules` while preserving user-authored rules outside the markers and
/// rejecting unbalanced or duplicate managed markers fail-closed.
pub fn merge_cline_clinerules(
    existing_text: Option<&str>,
    opts: &ConnectOptions,
) -> Result<String, String> {
    let base_url = format!("{}/v1", opts.endpoint.trim_end_matches('/'));
    let block = format!(
        "{TOML_BEGIN_MARKER}\n\
         # DAEHAN Local Inference (OpenAI-Compatible + MCP)\n\
         - API Provider: OpenAI Compatible\n\
         - OPENAI_BASE_URL: {base_url}\n\
         - apiModelId: {}\n\
         - MCP Server: daehan (daehanctl mcp-serve --bridge-url {})\n\
         {TOML_END_MARKER}",
        opts.model, opts.endpoint,
    );
    let Some(raw) = existing_text.filter(|t| !t.trim().is_empty()) else {
        return Ok(format!("{block}\n"));
    };
    let lines: Vec<&str> = raw.lines().collect();
    let begin_positions: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter_map(|(idx, l)| (l.trim() == TOML_BEGIN_MARKER).then_some(idx))
        .collect();
    let end_positions: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter_map(|(idx, l)| (l.trim() == TOML_END_MARKER).then_some(idx))
        .collect();
    if begin_positions.len() > 1 || end_positions.len() > 1 {
        return Err(format!(
            "duplicate '{TOML_BEGIN_MARKER}' / '{TOML_END_MARKER}' markers in .clinerules"
        ));
    }
    match (begin_positions.first().copied(), end_positions.first().copied()) {
        (Some(b), Some(e)) if b <= e => {
            let mut out: Vec<String> = lines[..b].iter().map(|s| (*s).to_owned()).collect();
            out.extend(block.lines().map(str::to_owned));
            out.extend(lines[e + 1..].iter().map(|s| (*s).to_owned()));
            let mut joined = out.join("\n");
            joined.push('\n');
            Ok(joined)
        }
        (None, None) => {
            let trimmed = raw.trim_end_matches(['\r', '\n']);
            Ok(format!("{trimmed}\n\n{block}\n"))
        }
        _ => Err(format!(
            "unbalanced '{TOML_BEGIN_MARKER}' / '{TOML_END_MARKER}' markers in .clinerules"
        )),
    }
}

/// Render deterministic Herdr agent-detection manifest (`~/.config/herdr/agent-detection/daehan.toml`).
#[must_use]
pub fn render_herdr_manifest_toml(opts: &ConnectOptions) -> String {
    let base_url = format!("{}/v1", opts.endpoint.trim_end_matches('/'));
    format!(
        "{TOML_BEGIN_MARKER}\n\
         # Herdr agent-detection manifest for DAEHAN local inference worker\n\
         name = \"daehan\"\n\
         display_name = \"DAEHAN Local Worker\"\n\
         binaries = [\"daehanctl\", {}]\n\
         endpoint = {}\n\
         model = {}\n\
         \n\
         [status_patterns]\n\
         idle = [\"daehan>\", \"Ready for prompt\", \"listening on http://\"]\n\
         working = [\"Generating\", \"<think>\", \"prefill_tok_s\", \"tool_calls\"]\n\
         blocked = [\"APPROVAL_REQUIRED\", \"AwaitingApproval\", \"STATUS: NEEDS_USER\", \"capacity_exhausted\"]\n\
         {TOML_END_MARKER}\n",
        json_escape_str(&opts.daehanctl_bin),
        json_escape_str(&base_url),
        json_escape_str(&opts.model),
    )
}
