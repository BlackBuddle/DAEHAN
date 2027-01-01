// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! OpenAI `response_format` (`text`, `json_object`, `json_schema`, `gbnf`) parser and
//! whitespace-tolerant JSON Schema -> `GbnfGrammar` compiler (`M25`, `<= 1 MiB` payload cap,
//! `<= 32` nesting cap, `#![forbid(unsafe_code)]`, `0` OS/FS/net).

use core::fmt;
use std::collections::BTreeMap;

use crate::gbnf_pda::{GbnfError, GbnfGrammar, GR_MAX_RULES};
use crate::json_mini::{parse_json, JsonValue};

/// Hard Fail-Closed `response_format` payload byte ceiling (`1 MiB`).
pub const MAX_RESPONSE_FORMAT_BYTES: usize = 1024 * 1024;
/// Hard Fail-Closed JSON Schema nesting ceiling (`32`).
pub const MAX_JSON_SCHEMA_NESTING: usize = 32;
/// Maximum bounded repetition count expanded for `minItems`/`maxItems` arrays.
const MAX_BOUNDED_ARRAY_EXPANSION: usize = 16;
/// Maximum object property count compiled with unordered subset-DP alternation.
/// Uses strictly acyclic DAG factoring (`<= 2^6 - 1 = 63` subset rules, `<= 6` active PDA stacks).
/// Objects beyond this cap (or tight on `GR_MAX_RULES`) fall back to canonical `BTreeMap` order.
const MAX_UNORDERED_OBJECT_PROPS: usize = 6;

/// Parsed OpenAI `response_format` specification preserved across wire & daemon layers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResponseFormatSpec {
    /// Unconstrained plain text (`{"type":"text"}`).
    Text,
    /// Generic valid JSON object (`{"type":"json_object"}`).
    JsonObject,
    /// Structured JSON Schema (`{"type":"json_schema","json_schema":{...}}`).
    JsonSchema {
        name: String,
        strict: bool,
        schema_json: String,
    },
    /// Raw GBNF grammar string (`{"type":"gbnf","gbnf":"..."}`).
    RawGbnf { grammar: String },
}

/// Fail-closed validation and compilation error for `response_format` / JSON Schema -> GBNF.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JsonSchemaGbnfError {
    PayloadTooLarge { actual: usize, limit: usize },
    NestingTooDeep { limit: usize },
    InvalidFormat(String),
    InvalidSchema(String),
    GbnfCompile(GbnfError),
}

impl fmt::Display for JsonSchemaGbnfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PayloadTooLarge { actual, limit } => {
                write!(
                    f,
                    "response_format payload ({actual} B) exceeds {limit} B limit"
                )
            }
            Self::NestingTooDeep { limit } => {
                write!(f, "JSON Schema nesting exceeds {limit} limit")
            }
            Self::InvalidFormat(msg) => write!(f, "invalid response_format: {msg}"),
            Self::InvalidSchema(msg) => write!(f, "invalid JSON Schema: {msg}"),
            Self::GbnfCompile(err) => write!(f, "GBNF compilation error: {err}"),
        }
    }
}

impl std::error::Error for JsonSchemaGbnfError {}

impl From<GbnfError> for JsonSchemaGbnfError {
    fn from(value: GbnfError) -> Self {
        Self::GbnfCompile(value)
    }
}

/// Parse an OpenAI `response_format` JSON value into a validated [`ResponseFormatSpec`].
pub fn parse_response_format_value(
    val: &JsonValue,
) -> Result<ResponseFormatSpec, JsonSchemaGbnfError> {
    let Some(obj) = val.as_object() else {
        return Err(JsonSchemaGbnfError::InvalidFormat(
            "response_format must be a JSON object".to_owned(),
        ));
    };
    let rf_type = obj
        .get("type")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| {
            JsonSchemaGbnfError::InvalidFormat("response_format missing string 'type'".to_owned())
        })?;

    match rf_type {
        "text" => Ok(ResponseFormatSpec::Text),
        "json_object" => Ok(ResponseFormatSpec::JsonObject),
        "json_schema" => {
            let js = obj
                .get("json_schema")
                .and_then(JsonValue::as_object)
                .ok_or_else(|| {
                    JsonSchemaGbnfError::InvalidFormat(
                        "type 'json_schema' requires object field 'json_schema'".to_owned(),
                    )
                })?;
            let name = js
                .get("name")
                .and_then(JsonValue::as_str)
                .unwrap_or("response")
                .to_owned();
            let strict = matches!(js.get("strict"), Some(JsonValue::Bool(true)));
            let schema_val = js.get("schema").ok_or_else(|| {
                JsonSchemaGbnfError::InvalidFormat(
                    "json_schema object missing required 'schema' field".to_owned(),
                )
            })?;
            if schema_val.as_object().is_none() {
                return Err(JsonSchemaGbnfError::InvalidSchema(
                    "json_schema.schema must be a JSON object".to_owned(),
                ));
            }
            check_schema_depth(schema_val, 0)?;
            let schema_json = schema_val.to_json_string();
            if schema_json.len() > MAX_RESPONSE_FORMAT_BYTES {
                return Err(JsonSchemaGbnfError::PayloadTooLarge {
                    actual: schema_json.len(),
                    limit: MAX_RESPONSE_FORMAT_BYTES,
                });
            }
            Ok(ResponseFormatSpec::JsonSchema {
                name,
                strict,
                schema_json,
            })
        }
        "gbnf" => {
            let grammar = obj
                .get("gbnf")
                .or_else(|| obj.get("grammar"))
                .and_then(JsonValue::as_str)
                .ok_or_else(|| {
                    JsonSchemaGbnfError::InvalidFormat(
                        "type 'gbnf' requires string field 'gbnf'".to_owned(),
                    )
                })?;
            if grammar.len() > MAX_RESPONSE_FORMAT_BYTES {
                return Err(JsonSchemaGbnfError::PayloadTooLarge {
                    actual: grammar.len(),
                    limit: MAX_RESPONSE_FORMAT_BYTES,
                });
            }
            // Validate syntax fail-closed on parse.
            let _ = GbnfGrammar::parse(grammar)?;
            Ok(ResponseFormatSpec::RawGbnf {
                grammar: grammar.to_owned(),
            })
        }
        other => Err(JsonSchemaGbnfError::InvalidFormat(format!(
            "unsupported response_format type '{other}'"
        ))),
    }
}

/// Compile a [`ResponseFormatSpec`] into an optional GBNF source string (`None` for `Text`).
pub fn compile_response_format_to_gbnf_source(
    spec: &ResponseFormatSpec,
) -> Result<Option<String>, JsonSchemaGbnfError> {
    match spec {
        ResponseFormatSpec::Text => Ok(None),
        ResponseFormatSpec::JsonObject => Ok(Some(format!(
            "root ::= ws json-object (\"\\n\")?\n{}",
            BASE_JSON_GRAMMAR_RULES
        ))),
        ResponseFormatSpec::JsonSchema { schema_json, .. } => {
            if schema_json.len() > MAX_RESPONSE_FORMAT_BYTES {
                return Err(JsonSchemaGbnfError::PayloadTooLarge {
                    actual: schema_json.len(),
                    limit: MAX_RESPONSE_FORMAT_BYTES,
                });
            }
            let val = parse_json(schema_json).map_err(|e| {
                JsonSchemaGbnfError::InvalidSchema(format!("invalid schema JSON: {e}"))
            })?;
            Ok(Some(compile_json_schema_to_gbnf_source(&val)?))
        }
        ResponseFormatSpec::RawGbnf { grammar } => {
            if grammar.len() > MAX_RESPONSE_FORMAT_BYTES {
                return Err(JsonSchemaGbnfError::PayloadTooLarge {
                    actual: grammar.len(),
                    limit: MAX_RESPONSE_FORMAT_BYTES,
                });
            }
            Ok(Some(grammar.clone()))
        }
    }
}

/// Compile a [`ResponseFormatSpec`] into an optional [`GbnfGrammar`] (`None` for `Text`).
pub fn compile_response_format_to_gbnf(
    spec: &ResponseFormatSpec,
) -> Result<Option<GbnfGrammar>, JsonSchemaGbnfError> {
    let Some(src) = compile_response_format_to_gbnf_source(spec)? else {
        return Ok(None);
    };
    Ok(Some(GbnfGrammar::parse(&src)?))
}

/// Compile a parsed JSON Schema [`JsonValue`] directly into a compiled [`GbnfGrammar`].
pub fn compile_json_schema_to_gbnf(
    schema: &JsonValue,
) -> Result<GbnfGrammar, JsonSchemaGbnfError> {
    let src = compile_json_schema_to_gbnf_source(schema)?;
    Ok(GbnfGrammar::parse(&src)?)
}

/// Compile a parsed JSON Schema [`JsonValue`] into whitespace-tolerant GBNF source text.
pub fn compile_json_schema_to_gbnf_source(
    schema: &JsonValue,
) -> Result<String, JsonSchemaGbnfError> {
    check_schema_depth(schema, 0)?;
    let raw_len = schema.to_json_string().len();
    if raw_len > MAX_RESPONSE_FORMAT_BYTES {
        return Err(JsonSchemaGbnfError::PayloadTooLarge {
            actual: raw_len,
            limit: MAX_RESPONSE_FORMAT_BYTES,
        });
    }
    let mut compiler = SchemaCompiler::new(schema);
    let root_expr = compiler.compile_node(schema, 0)?;
    let mut out = String::new();
    out.push_str(&format!("root ::= ws {root_expr} (\"\\n\")?\n"));
    for (name, body) in &compiler.rules {
        out.push_str(name);
        out.push_str(" ::= ");
        out.push_str(body);
        out.push('\n');
    }
    out.push_str(BASE_JSON_GRAMMAR_RULES);
    Ok(out)
}

fn check_schema_depth(val: &JsonValue, depth: usize) -> Result<(), JsonSchemaGbnfError> {
    if depth > MAX_JSON_SCHEMA_NESTING {
        return Err(JsonSchemaGbnfError::NestingTooDeep {
            limit: MAX_JSON_SCHEMA_NESTING,
        });
    }
    match val {
        JsonValue::Array(arr) => {
            for item in arr {
                check_schema_depth(item, depth + 1)?;
            }
        }
        JsonValue::Object(map) => {
            for v in map.values() {
                check_schema_depth(v, depth + 1)?;
            }
        }
        _ => {}
    }
    Ok(())
}

const BASE_JSON_GRAMMAR_RULES: &str = r#"
ws ::= [ \t\n\r]*
json-value ::= json-object | json-array | json-string | json-number | json-boolean | json-null
json-object ::= "{" ws ( json-pair ( ws "," ws json-pair )* )? ws "}"
json-pair ::= json-string ws ":" ws json-value
json-array ::= "[" ws ( json-value ( ws "," ws json-value )* )? ws "]"
json-string ::= "\"" json-char* "\""
json-char ::= [^"\\\x00-\x1f] | "\\" ( ["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] )
json-number ::= "-"? ( "0" | [1-9] [0-9]* ) ( "." [0-9]+ )? ( [eE] [+-]? [0-9]+ )?
json-integer ::= "-"? ( "0" | [1-9] [0-9]* )
json-boolean ::= "true" | "false"
json-null ::= "null"
"#;

fn gbnf_quote_literal(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('"');
    for b in raw.bytes() {
        match b {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            0x20..=0x7E => out.push(b as char),
            other => out.push_str(&format!("\\x{other:02x}")),
        }
    }
    out.push('"');
    out
}

struct SchemaCompiler<'a> {
    root: &'a JsonValue,
    rules: Vec<(String, String)>,
    ref_rules: BTreeMap<String, String>,
    seq: usize,
}

impl<'a> SchemaCompiler<'a> {
    fn new(root: &'a JsonValue) -> Self {
        Self {
            root,
            rules: Vec::new(),
            ref_rules: BTreeMap::new(),
            seq: 0,
        }
    }

    fn alloc_rule(&mut self, prefix: &str, body: String) -> String {
        self.seq += 1;
        let name = format!("{prefix}-{}", self.seq);
        self.rules.push((name.clone(), body));
        name
    }

    fn resolve_local_ref(&self, pointer: &str) -> Option<&'a JsonValue> {
        let stripped = pointer.strip_prefix("#/")?;
        let mut cur = self.root;
        for seg in stripped.split('/') {
            let decoded = seg.replace("~1", "/").replace("~0", "~");
            cur = cur.get(&decoded)?;
        }
        Some(cur)
    }

    fn compile_node(
        &mut self,
        node: &JsonValue,
        depth: usize,
    ) -> Result<String, JsonSchemaGbnfError> {
        if depth > MAX_JSON_SCHEMA_NESTING {
            return Err(JsonSchemaGbnfError::NestingTooDeep {
                limit: MAX_JSON_SCHEMA_NESTING,
            });
        }
        let Some(obj) = node.as_object() else {
            return Err(JsonSchemaGbnfError::InvalidSchema(
                "schema node must be a JSON object".to_owned(),
            ));
        };

        if let Some(ref_str) = obj.get("$ref").and_then(JsonValue::as_str) {
            if let Some(existing) = self.ref_rules.get(ref_str) {
                return Ok(existing.clone());
            }
            let target = self.resolve_local_ref(ref_str).ok_or_else(|| {
                JsonSchemaGbnfError::InvalidSchema(format!("unresolvable $ref '{ref_str}'"))
            })?;
            self.seq += 1;
            let rule_name = format!("ref-{}", self.seq);
            self.ref_rules.insert(ref_str.to_owned(), rule_name.clone());
            let body = self.compile_node(target, depth + 1)?;
            self.rules.push((rule_name.clone(), body));
            return Ok(rule_name);
        }

        if let Some(cval) = obj.get("const") {
            return Ok(gbnf_quote_literal(&cval.to_json_string()));
        }

        if let Some(enum_arr) = obj.get("enum").and_then(JsonValue::as_array) {
            if enum_arr.is_empty() {
                return Err(JsonSchemaGbnfError::InvalidSchema(
                    "enum array must be non-empty".to_owned(),
                ));
            }
            let alts: Vec<String> = enum_arr
                .iter()
                .map(|v| gbnf_quote_literal(&v.to_json_string()))
                .collect();
            return Ok(self.alloc_rule("enum", alts.join(" | ")));
        }

        if let Some(branches) = obj
            .get("anyOf")
            .or_else(|| obj.get("oneOf"))
            .and_then(JsonValue::as_array)
        {
            if branches.is_empty() {
                return Err(JsonSchemaGbnfError::InvalidSchema(
                    "anyOf/oneOf must be non-empty".to_owned(),
                ));
            }
            let mut alts = Vec::with_capacity(branches.len());
            for branch in branches {
                alts.push(self.compile_node(branch, depth + 1)?);
            }
            return Ok(self.alloc_rule("union", alts.join(" | ")));
        }

        match obj.get("type") {
            Some(JsonValue::String(ty)) => self.compile_typed(ty, obj, depth),
            Some(JsonValue::Array(types)) => {
                if types.is_empty() {
                    return Err(JsonSchemaGbnfError::InvalidSchema(
                        "type array must be non-empty".to_owned(),
                    ));
                }
                let mut alts = Vec::with_capacity(types.len());
                for t in types {
                    let s = t.as_str().ok_or_else(|| {
                        JsonSchemaGbnfError::InvalidSchema(
                            "type array entries must be strings".to_owned(),
                        )
                    })?;
                    alts.push(self.compile_typed(s, obj, depth)?);
                }
                Ok(self.alloc_rule("types", alts.join(" | ")))
            }
            None => {
                if obj.contains_key("properties") {
                    self.compile_object(obj, depth)
                } else if obj.contains_key("items") {
                    self.compile_array(obj, depth)
                } else {
                    Ok("json-value".to_owned())
                }
            }
            Some(_) => Err(JsonSchemaGbnfError::InvalidSchema(
                "schema 'type' must be a string or array of strings".to_owned(),
            )),
        }
    }

    fn compile_typed(
        &mut self,
        ty: &str,
        obj: &BTreeMap<String, JsonValue>,
        depth: usize,
    ) -> Result<String, JsonSchemaGbnfError> {
        match ty {
            "object" => self.compile_object(obj, depth),
            "array" => self.compile_array(obj, depth),
            "string" => Ok("json-string".to_owned()),
            "integer" => Ok("json-integer".to_owned()),
            "number" => Ok("json-number".to_owned()),
            "boolean" => Ok("json-boolean".to_owned()),
            "null" => Ok("json-null".to_owned()),
            other => Err(JsonSchemaGbnfError::InvalidSchema(format!(
                "unsupported JSON Schema type '{other}'"
            ))),
        }
    }

    fn compile_array(
        &mut self,
        obj: &BTreeMap<String, JsonValue>,
        depth: usize,
    ) -> Result<String, JsonSchemaGbnfError> {
        let item_rule = match obj.get("items") {
            Some(item_schema) if item_schema.as_object().is_some() => {
                self.compile_node(item_schema, depth + 1)?
            }
            _ => "json-value".to_owned(),
        };
        let min_raw = obj
            .get("minItems")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        let max_raw = obj.get("maxItems").and_then(JsonValue::as_u64);
        if let Some(max_n) = max_raw {
            if max_n < min_raw {
                return Err(JsonSchemaGbnfError::InvalidSchema(
                    "array maxItems < minItems".to_owned(),
                ));
            }
        }
        if min_raw > MAX_BOUNDED_ARRAY_EXPANSION as u64 {
            return Err(JsonSchemaGbnfError::InvalidSchema(format!(
                "array minItems ({min_raw}) exceeds bounded expansion limit ({MAX_BOUNDED_ARRAY_EXPANSION})"
            )));
        }
        if let Some(max_n) = max_raw {
            if max_n > MAX_BOUNDED_ARRAY_EXPANSION as u64 {
                return Err(JsonSchemaGbnfError::InvalidSchema(format!(
                    "array maxItems ({max_n}) exceeds bounded expansion limit ({MAX_BOUNDED_ARRAY_EXPANSION})"
                )));
            }
        }
        let min_items = min_raw as usize;
        let max_items = max_raw.map(|v| v as usize);

        let body = if min_items == 0 && max_items.is_none() {
            format!("\"[\" ws ( {item_rule} ( ws \",\" ws {item_rule} )* )? ws \"]\"")
        } else {
            let mut parts = Vec::new();
            for i in 0..min_items {
                if i > 0 {
                    parts.push("ws \",\" ws".to_owned());
                }
                parts.push(item_rule.clone());
            }
            match max_items {
                Some(max_n) if max_n < min_items => {
                    return Err(JsonSchemaGbnfError::InvalidSchema(
                        "array maxItems < minItems".to_owned(),
                    ));
                }
                Some(max_n) => {
                    let rem = max_n - min_items;
                    if rem > 0 {
                        if min_items == 0 {
                            let mut tail = item_rule.clone();
                            for _ in 1..rem {
                                tail = format!("{item_rule} ( ws \",\" ws {tail} )?");
                            }
                            parts.push(format!("( {tail} )?"));
                        } else {
                            let mut tail = format!("ws \",\" ws {item_rule}");
                            for _ in 1..rem {
                                tail = format!("ws \",\" ws {item_rule} ( {tail} )?");
                            }
                            parts.push(format!("( {tail} )?"));
                        }
                    }
                }
                None => {
                    parts.push(format!("( ws \",\" ws {item_rule} )*"));
                }
            }
            format!("\"[\" ws {} ws \"]\"", parts.join(" "))
        };
        Ok(self.alloc_rule("arr", body))
    }

    fn compile_object(
        &mut self,
        obj: &BTreeMap<String, JsonValue>,
        depth: usize,
    ) -> Result<String, JsonSchemaGbnfError> {
        let Some(props) = obj.get("properties").and_then(JsonValue::as_object) else {
            return Ok("json-object".to_owned());
        };
        if props.is_empty() {
            return match obj.get("additionalProperties") {
                Some(JsonValue::Bool(false)) => Ok(self.alloc_rule("obj", "\"{\" ws \"}\"".to_owned())),
                _ => Ok("json-object".to_owned()),
            };
        }

        let mut required_names: Vec<String> = Vec::new();
        if let Some(req_arr) = obj.get("required").and_then(JsonValue::as_array) {
            for r in req_arr {
                if let Some(s) = r.as_str() {
                    if !required_names.iter().any(|x| x == s) {
                        required_names.push(s.to_owned());
                    }
                }
            }
        }

        let mut all_kv: Vec<String> = Vec::with_capacity(props.len());
        let mut req_kv: Vec<String> = Vec::new();
        let mut opt_kv: Vec<String> = Vec::new();
        let mut req_mask: usize = 0;
        for (prop_name, prop_schema) in props {
            let val_rule = self.compile_node(prop_schema, depth + 1)?;
            let key_lit = gbnf_quote_literal(&JsonValue::String(prop_name.clone()).to_json_string());
            let kv_rule = self.alloc_rule("kv", format!("{key_lit} ws \":\" ws {val_rule}"));
            let idx = all_kv.len();
            all_kv.push(kv_rule.clone());
            if required_names.iter().any(|r| r == prop_name) {
                if idx < MAX_UNORDERED_OBJECT_PROPS {
                    req_mask |= 1usize << idx;
                }
                req_kv.push(kv_rule);
            } else {
                opt_kv.push(kv_rule);
            }
        }

        let prop_count = all_kv.len();
        let est_rules = if prop_count <= MAX_UNORDERED_OBJECT_PROPS {
            (1usize << prop_count).saturating_mul(3).saturating_add(64)
        } else {
            usize::MAX
        };
        let use_unordered = prop_count >= 2
            && prop_count <= MAX_UNORDERED_OBJECT_PROPS
            && self.rules.len().saturating_add(est_rules) <= GR_MAX_RULES;

        let body = if use_unordered {
            let mut memo: Vec<Option<String>> = vec![None; 1usize << prop_count];
            let start = self.compile_unordered_subset(&all_kv, (1usize << prop_count) - 1, req_mask, &mut memo);
            if req_mask == 0 {
                format!("\"{{\" ws ( {start} )? ws \"}}\"")
            } else {
                format!("\"{{\" ws {start} ws \"}}\"")
            }
        } else if !req_kv.is_empty() {
            // Canonical BTreeMap order fallback beyond MAX_UNORDERED_OBJECT_PROPS or tight GR_MAX_RULES budget.
            let mut seq = Vec::new();
            for (i, kv) in req_kv.iter().enumerate() {
                if i > 0 { seq.push("ws \",\" ws".to_owned()); }
                seq.push(kv.clone());
            }
            for kv in &opt_kv { seq.push(format!("( ws \",\" ws {kv} )?")); }
            format!("\"{{\" ws {} ws \"}}\"", seq.join(" "))
        } else {
            // All properties optional: empty `{}` or ordered non-empty subset without leading comma.
            let mut alts = Vec::with_capacity(opt_kv.len() + 1);
            for start in 0..opt_kv.len() {
                let mut parts = vec![opt_kv[start].clone()];
                for later in &opt_kv[(start + 1)..] { parts.push(format!("( ws \",\" ws {later} )?")); }
                alts.push(parts.join(" "));
            }
            let inner = self.alloc_rule("optprops", alts.join(" | "));
            format!("\"{{\" ws ( {inner} )? ws \"}}\"")
        };
        Ok(self.alloc_rule("obj", body))
    }

    /// Acyclic subset-DP rule for valid permutations of `rem` (`<= n` active PDA stacks).
    fn compile_unordered_subset(&mut self, all_kv: &[String], rem: usize, req_mask: usize, memo: &mut [Option<String>]) -> String {
        if let Some(ref existing) = memo[rem] { return existing.clone(); }
        let mut alts = Vec::new();
        for i in 0..all_kv.len() {
            let bit = 1usize << i;
            if (rem & bit) == 0 { continue; }
            let next_rem = rem & !bit;
            if next_rem == 0 {
                alts.push(all_kv[i].clone());
            } else {
                let sub = self.compile_unordered_subset(all_kv, next_rem, req_mask, memo);
                let sep = if (next_rem & req_mask) == 0 { format!("{} ( ws \",\" ws {sub} )?", all_kv[i]) } else { format!("{} ws \",\" ws {sub}", all_kv[i]) };
                alts.push(sep);
            }
        }
        let name = self.alloc_rule("ord", alts.join(" | "));
        memo[rem] = Some(name.clone());
        name
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_json_schema_whitespace_tolerance_and_types() {
        let schema_str = r#"{
            "type": "object",
            "properties": {
                "active": {"type": "boolean"},
                "count": {"type": "integer"},
                "mode": {"enum": ["fast", "exact"]},
                "name": {"type": "string"},
                "score": {"type": "number"},
                "tags": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["active", "count", "mode", "name", "score"]
        }"#;
        let schema = parse_json(schema_str).expect("parse schema");
        let grammar = compile_json_schema_to_gbnf(&schema).expect("compile schema");

        // Compact JSON without optional `tags`.
        let compact = r#"{"active":true,"count":7,"mode":"fast","name":"daehan","score":0.95}"#;
        let mut p1 = grammar.start_pda();
        assert!(p1.feed_bytes(compact.as_bytes()), "compact JSON must pass");
        assert!(p1.can_terminate());

        // Pretty-printed JSON with newlines, tabs, spaces, and optional `tags`.
        let pretty = "{\n\t\"active\" : false ,\n  \"count\" : -12 ,\n  \"mode\" : \"exact\" ,\n  \"name\" : \"v4.0\" ,\n  \"score\" : 3.14e-2 ,\n  \"tags\" : [ \"gpu\" , \"cpu\" ]\n}\n";
        let mut p2 = grammar.start_pda();
        assert!(p2.feed_bytes(pretty.as_bytes()), "pretty JSON must pass");
        assert!(p2.can_terminate());

        // Invalid enum value must fail PDA.
        let bad_enum = r#"{"active":true,"count":1,"mode":"invalid","name":"x","score":1.0}"#;
        let mut p3 = grammar.start_pda();
        assert!(!p3.feed_bytes(bad_enum.as_bytes()));

        // Reordered required keys (<= 6 properties) must pass PDA!
        let reordered = r#"{"score":0.95,"name":"daehan","mode":"fast","count":7,"active":true}"#;
        let mut p_reord = grammar.start_pda();
        assert!(p_reord.feed_bytes(reordered.as_bytes()), "reordered keys must pass");
        assert!(p_reord.can_terminate());

        // Forced span fires deterministically once the unique key prefix `"a` is committed: `"active"` -> `ctive"`!
        let mut p4 = grammar.start_pda();
        assert!(p4.feed_bytes(b"{\"a"));
        assert_eq!(p4.forced_span(32), b"ctive\"");
    }

    #[test]
    fn test_response_format_variants_and_dos_caps() {
        // Text -> None
        let rf_text = parse_response_format_value(&parse_json(r#"{"type":"text"}"#).unwrap())
            .expect("text");
        assert_eq!(rf_text, ResponseFormatSpec::Text);
        assert!(compile_response_format_to_gbnf(&rf_text).unwrap().is_none());

        // json_object & Raw GBNF
        let rf_obj = parse_response_format_value(&parse_json(r#"{"type":"json_object"}"#).unwrap()).unwrap();
        let g_obj = compile_response_format_to_gbnf(&rf_obj).unwrap().unwrap();
        let mut pda = g_obj.start_pda();
        assert!(pda.feed_bytes(b" { \"a\" : [ 1 , true , null ] }\n") && pda.can_terminate());
        let rf_gbnf = parse_response_format_value(
            &parse_json(r#"{"type":"gbnf","gbnf":"root ::= \"YES\" | \"NO\""}"#).unwrap(),
        ).unwrap();
        let g_raw = compile_response_format_to_gbnf(&rf_gbnf).unwrap().unwrap();
        let mut p_raw = g_raw.start_pda();
        assert!(p_raw.feed_bytes(b"YES") && p_raw.can_terminate());

        // Nesting > 32 must be rejected fail-closed.
        let mut deep = String::new();
        for _ in 0..35 {
            deep.push_str(r#"{"type":"array","items":"#);
        }
        deep.push_str(r#"{"type":"string"}"#);
        for _ in 0..35 {
            deep.push('}');
        }
        let deep_val = parse_json(&deep).expect("parse deep json");
        assert!(matches!(
            compile_json_schema_to_gbnf(&deep_val),
            Err(JsonSchemaGbnfError::NestingTooDeep { limit: 32 })
        ));

        // Inverted minItems > maxItems above clamp limit must fail closed before clamping!
        let inv = parse_json(r#"{"type":"array","minItems":20,"maxItems":18,"items":{"type":"integer"}}"#).unwrap();
        assert!(compile_json_schema_to_gbnf(&inv).is_err());
        let over = parse_json(r#"{"type":"array","maxItems":20,"items":{"type":"integer"}}"#).unwrap();
        assert!(compile_json_schema_to_gbnf(&over).is_err());
    }

    #[test]
    fn test_gbnf_trailing_whitespace_capped_to_single_newline() {
        let schema = parse_json(r#"{"type":"object","properties":{"status":{"type":"string"},"count":{"type":"integer"}},"required":["status","count"]}"#).unwrap();
        for grammar in [
            compile_json_schema_to_gbnf(&schema).unwrap(),
            compile_response_format_to_gbnf(&ResponseFormatSpec::JsonObject).unwrap().unwrap(),
        ] {
            for ok in [r#"{"status":"ok","count":3}"#, "{\"status\":\"ok\",\"count\":3}\n"] {
                let mut p = grammar.start_pda();
                assert!(p.feed_bytes(ok.as_bytes()) && p.can_terminate(), "must accept {ok:?}");
            }
            let mut p_bad = grammar.start_pda();
            assert!(!p_bad.feed_bytes(b"{\"status\":\"ok\",\"count\":3}\n\n\t"));
        }
    }
}
