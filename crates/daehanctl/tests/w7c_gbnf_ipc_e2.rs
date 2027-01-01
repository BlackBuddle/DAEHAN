// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Wave 7C (`w7c-ipc-gbnf-live`) unmocked `E2-Spine` integration tests:
//! 1. `IpcLargePromptPayload` bit-7 GBNF grammar trailer round-trip, backward-compat, and fail-closed
//!    rejection on oversize (`> 65,536 B`), invalid UTF-8, empty flagged trailer, and truncation.
//! 2. Unordered JSON object key acceptance (C6 `{status, count}`, 4-key permutations, 6-optional
//!    rule-budget safety, and >6 canonical fallback).
//! 3. Live token-level GBNF logit masking (`TokenGbnfMasker`) forcing valid C6 JSON even under
//!    adversarially biased logits, plus `IpcRingOpenAiBackend::build_large_prompt` forwarding.
//! 4. Headerless `UniversalGraphRuntime` (`--model-dir <hf_dir>`) initializing
//!    `ClosedLoopSleepCoordinator` via `engine.arch_spec()` without panicking (Defect #1 fix).

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use daehan_contract::{
    crc32c, IpcLargePromptPayload, IpcPacketError, KvQuantMode, IPC_MAX_GBNF_GRAMMAR_BYTES,
    LARGE_PROMPT_FLAG_HAS_GBNF_GRAMMAR, LARGE_PROMPT_VALID_FLAGS_MASK,
};
use daehan_core::json_schema_gbnf::{
    compile_json_schema_to_gbnf, compile_response_format_to_gbnf_source,
    parse_response_format_value,
};
use daehan_core::{
    build_byte_to_unicode, parse_json, sample_token_f32, BackendChatMessage, BackendChatRole,
    BackendInferRequest, GbnfGrammar, TokenizerCodec, ToolChoicePolicy, CHATML_ENDOFTEXT,
    CHATML_IM_END,
};
use daehan_slab::emit_synthetic_dense_hf_fixture;
use daehanctl::openai_server::IpcRingOpenAiBackend;
use daehand::daemon::build_sleep_coordinator_for_engine;
use daehand::inference::TokenGbnfMasker;
use daehand::{PromptTurnOptions, UnifiedComposableEngine};

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn make_temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "daehan_w7c_{label}_{}_{nanos}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn base_large_prompt(gbnf_grammar_utf8: String) -> IpcLargePromptPayload {
    IpcLargePromptPayload {
        request_id: 707,
        max_new_tokens: 64,
        temperature_milli: 0,
        top_p_milli: 1000,
        tainted: false,
        stream: true,
        enable_thinking: false,
        seed: Some(42),
        model_id: "qwen3-test".to_owned(),
        prompt_utf8: "Return JSON".to_owned(),
        stop_sequences: vec!["STOP".to_owned()],
        tools_json: String::new(),
        sensory_slots: Vec::new(),
        system_utf8: String::new(),
        tool_choice_utf8: String::new(),
        top_logprobs: 0,
        allowed_token_ids: Vec::new(),
        gbnf_grammar_utf8,
    }
}

fn resign_crc(buf: &mut [u8]) {
    let body_end = buf.len() - 4;
    let crc = crc32c(&buf[..body_end]);
    buf[body_end..].copy_from_slice(&crc.to_le_bytes());
}

fn build_minimal_json_tokenizer() -> TokenizerCodec {
    let b2u = build_byte_to_unicode();
    let enc_tok = |s: &str| -> String {
        s.bytes().map(|b| b2u[usize::from(b)]).collect()
    };

    let mut vocab_entries = Vec::new();
    let mut id: u32 = 0;
    let mut push_tok = |raw: &str| -> u32 {
        let cur = id;
        let js = daehan_core::json_escape_str(raw);
        vocab_entries.push(format!("{js}:{cur}"));
        id += 1;
        cur
    };

    // Single ASCII bytes so every JSON symbol is directly encodable/maskable.
    for b in [
        b'{', b'}', b'"', b':', b',', b' ', b'0', b'1', b'2', b'3', b's', b't', b'a', b'u', b'c',
        b'o', b'n', b'k', b'e', b'r',
    ] {
        let mut single = [0u8; 4];
        push_tok(b2u[usize::from(b)].encode_utf8(&mut single));
    }
    // Multi-byte valid JSON tokens + adversarial garbage tokens.
    for word in ["status", "count", "ok", "err", "GARBAGE", "NOPE"] {
        push_tok(&enc_tok(word));
    }
    let im_end_id = push_tok(CHATML_IM_END);
    let eot_id = push_tok(CHATML_ENDOFTEXT);
    let think_id = push_tok("<think>");

    let json = format!(
        r#"{{"model":{{"type":"BPE","vocab":{{{}}},"merges":[]}},"added_tokens":[{{"id":{im_end_id},"content":"{CHATML_IM_END}","special":true}},{{"id":{eot_id},"content":"{CHATML_ENDOFTEXT}","special":true}},{{"id":{think_id},"content":"<think>","special":true}}]}}"#,
        vocab_entries.join(",")
    );
    TokenizerCodec::from_tokenizer_json(&json).expect("build minimal json tokenizer")
}

#[test]
fn ipc_large_prompt_gbnf_roundtrip_compat_and_fail_closed() {
    assert_eq!(LARGE_PROMPT_FLAG_HAS_GBNF_GRAMMAR, 1 << 7);
    assert_eq!(LARGE_PROMPT_VALID_FLAGS_MASK, 0xFF);
    assert_eq!(IPC_MAX_GBNF_GRAMMAR_BYTES, 65_536);

    // 1. Legacy empty grammar omits bit 7 and decodes cleanly.
    let empty_payload = base_large_prompt(String::new());
    let empty_wire = empty_payload.encode_bytes().expect("encode empty");
    assert_eq!(empty_wire[5] & LARGE_PROMPT_FLAG_HAS_GBNF_GRAMMAR, 0);
    let empty_dec = IpcLargePromptPayload::decode_bytes(&empty_wire).expect("decode empty");
    assert_eq!(empty_dec, empty_payload);
    assert!(empty_dec.gbnf_grammar_utf8.is_empty());

    // 2. Non-empty grammar sets bit 7 and round-trips alongside all earlier optional trailers.
    let mut full = base_large_prompt("root ::= \"ok\" | \"err\"\n".to_owned());
    full.sensory_slots = vec!["ipc_0".to_owned()];
    full.system_utf8 = "system".to_owned();
    full.tool_choice_utf8 = "required".to_owned();
    full.top_logprobs = 5;
    full.allowed_token_ids = vec![1, 2, 3];
    let full_wire = full.encode_bytes().expect("encode full");
    assert_ne!(full_wire[5] & LARGE_PROMPT_FLAG_HAS_GBNF_GRAMMAR, 0);
    let full_dec = IpcLargePromptPayload::decode_bytes(&full_wire).expect("decode full");
    assert_eq!(full_dec, full);

    // 3. Exact cap (65,536 B) succeeds; 65,537 B fails closed on both encode and decode.
    let exact_cap = base_large_prompt("a".repeat(IPC_MAX_GBNF_GRAMMAR_BYTES));
    let exact_wire = exact_cap.encode_bytes().expect("encode exact cap");
    let exact_dec = IpcLargePromptPayload::decode_bytes(&exact_wire).expect("decode exact cap");
    assert_eq!(exact_dec.gbnf_grammar_utf8.len(), IPC_MAX_GBNF_GRAMMAR_BYTES);

    let over_cap = base_large_prompt("a".repeat(IPC_MAX_GBNF_GRAMMAR_BYTES + 1));
    assert!(matches!(
        over_cap.encode_bytes(),
        Err(IpcPacketError::PayloadTooLarge {
            max_bytes: IPC_MAX_GBNF_GRAMMAR_BYTES,
            ..
        })
    ));

    let mut crafted_over = empty_wire.clone();
    crafted_over[5] |= LARGE_PROMPT_FLAG_HAS_GBNF_GRAMMAR;
    let body_end = crafted_over.len() - 4;
    crafted_over.truncate(body_end);
    crafted_over.extend_from_slice(&((IPC_MAX_GBNF_GRAMMAR_BYTES + 1) as u32).to_le_bytes());
    crafted_over.extend_from_slice(&[0u8; 4]);
    resign_crc(&mut crafted_over);
    assert!(matches!(
        IpcLargePromptPayload::decode_bytes(&crafted_over),
        Err(IpcPacketError::PayloadTooLarge {
            max_bytes: IPC_MAX_GBNF_GRAMMAR_BYTES,
            ..
        })
    ));

    // 4. Bit 7 set with zero length fails closed with InvalidFlags.
    let mut crafted_zero = empty_wire.clone();
    crafted_zero[5] |= LARGE_PROMPT_FLAG_HAS_GBNF_GRAMMAR;
    let body_end = crafted_zero.len() - 4;
    crafted_zero.truncate(body_end);
    crafted_zero.extend_from_slice(&0u32.to_le_bytes());
    crafted_zero.extend_from_slice(&[0u8; 4]);
    resign_crc(&mut crafted_zero);
    assert!(matches!(
        IpcLargePromptPayload::decode_bytes(&crafted_zero),
        Err(IpcPacketError::InvalidFlags(_))
    ));

    // 5. Invalid UTF-8 in GBNF trailer fails closed.
    let mut crafted_utf8 = empty_wire.clone();
    crafted_utf8[5] |= LARGE_PROMPT_FLAG_HAS_GBNF_GRAMMAR;
    let body_end = crafted_utf8.len() - 4;
    crafted_utf8.truncate(body_end);
    crafted_utf8.extend_from_slice(&2u32.to_le_bytes());
    crafted_utf8.extend_from_slice(&[0xFF, 0xFE]);
    crafted_utf8.extend_from_slice(&[0u8; 4]);
    resign_crc(&mut crafted_utf8);
    assert!(matches!(
        IpcLargePromptPayload::decode_bytes(&crafted_utf8),
        Err(IpcPacketError::InvalidUtf8)
    ));

    // 6. Truncated GBNF trailer fails closed.
    let mut crafted_trunc = empty_wire;
    crafted_trunc[5] |= LARGE_PROMPT_FLAG_HAS_GBNF_GRAMMAR;
    let body_end = crafted_trunc.len() - 4;
    crafted_trunc.truncate(body_end);
    crafted_trunc.extend_from_slice(&10u32.to_le_bytes());
    crafted_trunc.extend_from_slice(b"abc");
    crafted_trunc.extend_from_slice(&[0u8; 4]);
    resign_crc(&mut crafted_trunc);
    assert!(matches!(
        IpcLargePromptPayload::decode_bytes(&crafted_trunc),
        Err(IpcPacketError::Truncated { .. })
    ));

    // 7. BackendInferRequest::validate rejects oversize gbnf_grammar.
    let bad_req = BackendInferRequest {
        model_id: "m".to_owned(),
        messages: vec![BackendChatMessage::new(BackendChatRole::User, "hi")],
        max_tokens: 4,
        temperature: 0.0,
        top_p: 1.0,
        stop_sequences: Vec::new(),
        tools: Vec::new(),
        tool_choice: ToolChoicePolicy::Auto,
        seed: None,
        enable_thinking: false,
        top_logprobs: 0,
        allowed_token_ids: Vec::new(),
        gbnf_grammar: Some("x".repeat(IPC_MAX_GBNF_GRAMMAR_BYTES + 1)),
    };
    assert!(bad_req.validate().is_err());
}

#[test]
fn unordered_json_object_keys_gbnf_c6_and_bounded_cap() {
    // C6 schema: {status, count}
    let rf_val = parse_json(
        r#"{"type":"json_schema","json_schema":{"name":"c6","strict":true,"schema":{"type":"object","properties":{"status":{"type":"string","enum":["ok","err"]},"count":{"type":"integer"}},"required":["status","count"],"additionalProperties":false}}}"#,
    )
    .expect("parse rf");
    let rf = parse_response_format_value(&rf_val).expect("parse rf spec");
    let gbnf_src = compile_response_format_to_gbnf_source(&rf)
        .expect("compile src")
        .expect("some src");
    let grammar = GbnfGrammar::parse(&gbnf_src).expect("parse grammar");

    for ok_json in [
        r#"{"count":3,"status":"ok"}"#,
        r#"{"status":"ok","count":3}"#,
        "{\n  \"count\" : 0 ,\n  \"status\" : \"err\"\n}",
    ] {
        let mut pda = grammar.start_pda();
        assert!(pda.feed_bytes(ok_json.as_bytes()), "must accept {ok_json}");
        assert!(pda.can_terminate(), "must terminate on {ok_json}");
    }
    for bad_json in [
        r#"{"status":"ok"}"#,
        r#"{"status":"ok","status":"err"}"#,
        r#"{"status":"bad","count":1}"#,
        r#"{"status":"ok","count":1,"extra":true}"#,
    ] {
        let mut pda = grammar.start_pda();
        assert!(
            !(pda.feed_bytes(bad_json.as_bytes()) && pda.can_terminate()),
            "must reject {bad_json}"
        );
    }

    // 4 required keys: multiple permutations accepted without stack blowup.
    let s4 = parse_json(
        r#"{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"},"c":{"type":"integer"},"d":{"type":"integer"}},"required":["a","b","c","d"]}"#,
    )
    .expect("s4");
    let g4 = compile_json_schema_to_gbnf(&s4).expect("g4");
    for perm in [
        r#"{"d":4,"c":3,"b":2,"a":1}"#,
        r#"{"b":2,"d":4,"a":1,"c":3}"#,
        r#"{"a":1,"b":2,"c":3,"d":4}"#,
    ] {
        let mut pda = g4.start_pda();
        assert!(pda.feed_bytes(perm.as_bytes()) && pda.can_terminate());
    }

    // 6 optional properties: must compile within GR_MAX_RULES and accept empty or reordered subsets.
    let s6_opt = parse_json(
        r#"{"type":"object","properties":{"p1":{"type":"integer"},"p2":{"type":"integer"},"p3":{"type":"integer"},"p4":{"type":"integer"},"p5":{"type":"integer"},"p6":{"type":"integer"}}}"#,
    )
    .expect("s6_opt");
    let g6_opt = compile_json_schema_to_gbnf(&s6_opt).expect("g6_opt");
    for ok in [
        "{}",
        r#"{"p6":6}"#,
        r#"{"p6":6,"p1":1,"p3":3}"#,
    ] {
        let mut pda = g6_opt.start_pda();
        assert!(pda.feed_bytes(ok.as_bytes()) && pda.can_terminate(), "must accept {ok}");
    }

    // 8 required properties (> cap 6): compiles safely and falls back to canonical BTreeMap order.
    let s8 = parse_json(
        r#"{"type":"object","properties":{"k1":{"type":"integer"},"k2":{"type":"integer"},"k3":{"type":"integer"},"k4":{"type":"integer"},"k5":{"type":"integer"},"k6":{"type":"integer"},"k7":{"type":"integer"},"k8":{"type":"integer"}},"required":["k1","k2","k3","k4","k5","k6","k7","k8"]}"#,
    )
    .expect("s8");
    let g8 = compile_json_schema_to_gbnf(&s8).expect("g8");
    let mut p_canon = g8.start_pda();
    assert!(
        p_canon.feed_bytes(br#"{"k1":1,"k2":2,"k3":3,"k4":4,"k5":5,"k6":6,"k7":7,"k8":8}"#)
            && p_canon.can_terminate()
    );
    let mut p_rev = g8.start_pda();
    assert!(!p_rev.feed_bytes(br#"{"k8":8,"k7":7,"k6":6,"k5":5,"k4":4,"k3":3,"k2":2,"k1":1}"#));
}

#[test]
fn live_token_gbnf_masker_forces_valid_json_and_ipc_forwards() {
    let tok = build_minimal_json_tokenizer();
    let vocab_size = tok.vocab_size();
    let schema = parse_json(
        r#"{"type":"object","properties":{"status":{"type":"string","enum":["ok","err"]},"count":{"type":"integer"}},"required":["status","count"],"additionalProperties":false}"#,
    )
    .expect("schema");
    let gbnf_src = daehan_core::json_schema_gbnf::compile_json_schema_to_gbnf_source(&schema)
        .expect("compile src");
    let grammar = GbnfGrammar::parse(&gbnf_src).expect("parse");

    // Verify PromptTurnOptions carries gbnf_grammar cleanly.
    let opts = PromptTurnOptions {
        gbnf_grammar: Some(gbnf_src.as_str()),
        ..PromptTurnOptions::default()
    };
    assert_eq!(opts.gbnf_grammar, Some(gbnf_src.as_str()));

    // Verify IpcRingOpenAiBackend::build_large_prompt forwards gbnf_grammar verbatim.
    let ipc_backend = IpcRingOpenAiBackend::new(PathBuf::from("/dev/null"), "qwen3-test");
    let infer_req = BackendInferRequest {
        model_id: "qwen3-test".to_owned(),
        messages: vec![BackendChatMessage::new(BackendChatRole::User, "status?")],
        max_tokens: 32,
        temperature: 0.0,
        top_p: 1.0,
        stop_sequences: Vec::new(),
        tools: Vec::new(),
        tool_choice: ToolChoicePolicy::Auto,
        seed: Some(1),
        enable_thinking: false,
        top_logprobs: 0,
        allowed_token_ids: Vec::new(),
        gbnf_grammar: Some(gbnf_src.clone()),
    };
    let large = ipc_backend.build_large_prompt(&infer_req, false, Vec::new());
    assert_eq!(large.gbnf_grammar_utf8, gbnf_src);

    // Drive TokenGbnfMasker with adversarially biased logits (garbage/special/early-stop highest).
    let mut masker = TokenGbnfMasker::compile(&gbnf_src, &tok, vocab_size).expect("compile masker");
    let valid_vocab_mask = vec![true; vocab_size];
    let target_seq = [
        "{", "\"", "count", "\"", ":", "3", ",", "\"", "status", "\"", ":", "\"", "ok", "\"", "}",
    ];
    let garbage_id = tok.token_to_id("GARBAGE").expect("garbage");
    let think_id = tok.token_to_id("<think>").expect("think");
    let im_end_id = tok.im_end_id().expect("im_end");
    let mut out_ids = Vec::new();

    for step_str in target_seq {
        let target_id = tok.token_to_id(step_str).expect("target tok");
        let mut logits = vec![-20.0f32; vocab_size];
        logits[garbage_id as usize] = 100.0;
        logits[think_id as usize] = 99.0;
        logits[im_end_id as usize] = 95.0;
        logits[target_id as usize] = -5.0;

        let valid_n = masker
            .mask_logits(&mut logits, &valid_vocab_mask)
            .expect("mask logits");
        assert!(valid_n >= 1);
        assert_eq!(logits[garbage_id as usize], f32::NEG_INFINITY);
        assert_eq!(logits[think_id as usize], f32::NEG_INFINITY);
        assert_eq!(
            logits[im_end_id as usize],
            f32::NEG_INFINITY,
            "stop token must remain masked until JSON object closes"
        );
        let picked = sample_token_f32(&logits, 0.0);
        assert_eq!(picked, target_id, "step {step_str} must pick valid token");
        masker.advance_token(picked).expect("advance valid");
        out_ids.push(picked);
    }

    // Now the object is complete: stop token MUST be unmasked and win argmax.
    assert!(masker.can_terminate());
    let mut final_logits = vec![-20.0f32; vocab_size];
    final_logits[garbage_id as usize] = 100.0;
    final_logits[im_end_id as usize] = 10.0;
    masker
        .mask_logits(&mut final_logits, &valid_vocab_mask)
        .expect("mask final");
    assert_eq!(final_logits[garbage_id as usize], f32::NEG_INFINITY);
    let stop_tok = sample_token_f32(&final_logits, 0.0);
    assert_eq!(stop_tok, im_end_id);
    masker.advance_token(stop_tok).expect("advance stop");

    let text = tok.decode(&out_ids).expect("decode output");
    assert_eq!(text, r#"{"count":3,"status":"ok"}"#);
    assert!(parse_json(&text).is_ok());
    let mut pda = grammar.start_pda();
    assert!(pda.feed_bytes(text.as_bytes()) && pda.can_terminate());

    // Fail-closed: zero remaining valid tokens must return Err.
    let mut all_neg = vec![f32::NEG_INFINITY; vocab_size];
    assert!(masker.mask_logits(&mut all_neg, &valid_vocab_mask).is_err());

    // Fail-closed: oversize grammar must fail compile.
    assert!(TokenGbnfMasker::compile(
        &"x".repeat(IPC_MAX_GBNF_GRAMMAR_BYTES + 1),
        &tok,
        vocab_size
    )
    .is_err());
}

#[test]
fn headerless_universal_graph_sleep_coordinator_no_panic() {
    let root = make_temp_dir("headerless_sleep");
    let _guard = TempDirGuard(root.clone());
    let hf_dir = root.join("hf_dense");
    emit_synthetic_dense_hf_fixture(&hf_dir, false).expect("emit dense hf fixture");
    // UniversalGraphRuntime requires max_position_embeddings in config.json.
    let cfg_path = hf_dir.join("config.json");
    let cfg_raw = fs::read_to_string(&cfg_path).expect("read config.json");
    if !cfg_raw.contains("max_position_embeddings") {
        let patched = cfg_raw.replacen('{', r#"{"max_position_embeddings":128,"#, 1);
        fs::write(&cfg_path, patched).expect("write patched config.json");
    }

    // Load directly from HF dir (no model.daehan-hot) -> UniversalGraphRuntime (headerless!).
    let engine = UnifiedComposableEngine::load_with_headroom_and_kv_quant(
        &hf_dir,
        true,
        128,
        12.0,
        KvQuantMode::default(),
    )
    .expect("load headerless UniversalGraphRuntime");
    assert!(engine.arch_spec().hidden_dim > 0);
    assert!(engine.arch_spec().num_layers > 0);

    // Must use arch_spec() and succeed without panicking at composable_engine.rs:4163.
    let _coord = build_sleep_coordinator_for_engine(&engine, &hf_dir)
        .expect("build sleep coordinator for headerless UniversalGraphRuntime");
}
