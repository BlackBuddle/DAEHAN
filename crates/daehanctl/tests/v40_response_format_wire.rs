// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! E2-Spine integration test for `M25` OpenAI `response_format` wire parsing -> GBNF compilation
//! -> `0-FLOP` forced-span drafting -> lossless greedy verification (`temp == 0`).

use daehan_contract::SpecWidthBucket;
use daehan_core::{
    propose_speculative_drafts_with_gbnf, CompositeDraftKind, GbnfArmMode, GbnfDraftSource,
    PromptLookupRing, ResponseFormatSpec, SpeculationConfig, SpeculativeMissGate,
};
use daehanctl::openai_wire::parse_chat_request_v36;

#[test]
fn test_openai_wire_response_format_roundtrip_and_gbnf_spine() {
    // 1. json_schema round-trip + whitespace-tolerant GBNF compilation + forced span
    let req_schema = r#"{
        "model": "qwen36-35b",
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "emit status"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "status_payload",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "ok": {"type": "boolean"},
                        "code": {"type": "integer"}
                    },
                    "required": ["ok", "code"]
                }
            }
        }
    }"#;
    let parsed = parse_chat_request_v36(req_schema, "default", false, None)
        .expect("parse json_schema request");
    assert!(matches!(
        parsed.response_format,
        Some(ResponseFormatSpec::JsonSchema {
            ref name,
            strict: true,
            ..
        }) if name == "status_payload"
    ));
    let grammar = parsed
        .compile_response_format_gbnf()
        .expect("compile")
        .expect("some grammar");
    let mut gbnf_src = GbnfDraftSource::new(grammar, GbnfArmMode::Immediate);
    gbnf_src.observe_committed_bytes(b"{\"");
    assert_eq!(gbnf_src.controller().forced_byte_span(16), b"code\"");
    gbnf_src.observe_committed_bytes(b"code\" : 200 , \"");
    assert_eq!(gbnf_src.controller().forced_byte_span(16), b"ok\"");
    gbnf_src.observe_committed_bytes(b"ok\" : t");
    assert_eq!(gbnf_src.controller().forced_byte_span(16), b"rue");

    // Verify full GBNF + SpeculativeMissGate + PromptLookup/MTP composite draft helper
    let miss_gate = SpeculativeMissGate::new();
    let pl = PromptLookupRing::new();
    let cfg = SpeculationConfig::default();
    let composed = propose_speculative_drafts_with_gbnf(
        SpecWidthBucket::M4,
        &miss_gate,
        Some(&gbnf_src),
        |rem| rem.starts_with(b"rue").then_some((7u32, 3)),
        &pl,
        &[9, 10],
        &[],
        0.95,
        0.0,
        &cfg,
    );
    assert_eq!(composed.source, CompositeDraftKind::GbnfForcedSpan);
    assert_eq!(composed.as_slice(), &[7]);

    // 2. json_object round-trip
    let req_obj = r#"{
        "model": "qwen36-35b",
        "messages": [{"role": "user", "content": "json"}],
        "response_format": {"type": "json_object"}
    }"#;
    let parsed_obj = parse_chat_request_v36(req_obj, "default", false, None).expect("json_object");
    assert_eq!(
        parsed_obj.response_format,
        Some(ResponseFormatSpec::JsonObject)
    );
    let g_obj = parsed_obj
        .compile_response_format_gbnf()
        .unwrap()
        .expect("json_object grammar");
    let mut pda_obj = g_obj.start_pda();
    assert!(pda_obj.feed_bytes(b"{\"a\": 1, \"b\": [true, null]}"));
    assert!(pda_obj.can_terminate());

    // 3. Raw GBNF round-trip
    let req_gbnf = r#"{
        "model": "qwen36-35b",
        "messages": [{"role": "user", "content": "yes or no"}],
        "response_format": {"type": "gbnf", "gbnf": "root ::= \"ACK\" | \"NACK\""}
    }"#;
    let parsed_gbnf = parse_chat_request_v36(req_gbnf, "default", false, None).expect("raw gbnf");
    assert!(matches!(
        parsed_gbnf.response_format,
        Some(ResponseFormatSpec::RawGbnf { .. })
    ));
    let g_raw = parsed_gbnf
        .compile_response_format_gbnf()
        .unwrap()
        .expect("raw gbnf grammar");
    let mut pda_raw = g_raw.start_pda();
    assert!(pda_raw.feed_bytes(b"A"));
    assert_eq!(pda_raw.forced_span(8), b"CK");

    // 4. Plain text response_format compiles to None
    let req_text = r#"{
        "model": "qwen36-35b",
        "messages": [{"role": "user", "content": "hi"}],
        "response_format": {"type": "text"}
    }"#;
    let parsed_text = parse_chat_request_v36(req_text, "default", false, None).expect("text");
    assert_eq!(parsed_text.response_format, Some(ResponseFormatSpec::Text));
    assert!(parsed_text.compile_response_format_gbnf().unwrap().is_none());

    // 5. Invalid response_format fails closed with 400 InvalidRequest
    let req_bad = r#"{
        "model": "qwen36-35b",
        "messages": [{"role": "user", "content": "hi"}],
        "response_format": {"type": "xml_unsupported"}
    }"#;
    assert!(parse_chat_request_v36(req_bad, "default", false, None).is_err());
}
