// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Shared deterministic checkpoint builders and independent scalar `f32` reference oracles for
//! `multi_family_conformance.rs` (`X04`/`X05`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use daehan_core::deltanet_conv1d_silu_step_f32;
use daehan_slab::{inspect_header_only, DirectMountError};
use daehand::graph_ops::{
    apply_rope_1d_inplace, gelu_tanh_f32, matvec_f32_rowmajor, rmsnorm_f32_mode, sigmoid_f32,
    silu_f32, softplus_f32,
};
use daehand::UnifiedComposableEngine;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

pub struct TempDirGuard(PathBuf);

impl TempDirGuard {
    pub fn new(tag: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../.tmp")
            .join(format!("w1b_conf_{tag}_{}_{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create tempdir");
        Self(dir)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub fn det_weights(seed: usize, len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let x = ((seed.wrapping_mul(131) + i.wrapping_mul(37) + 17) % 199) as f32 - 99.0;
            (x / 99.0) * scale
        })
        .collect()
}

pub fn det_ones_plus(seed: usize, len: usize, scale: f32) -> Vec<f32> {
    det_weights(seed, len, scale)
        .into_iter()
        .map(|v| 1.0 + v)
        .collect()
}

pub fn tiny_bpe_tokenizer_json(vocab_size: usize) -> String {
    let mut entries = Vec::with_capacity(vocab_size);
    for i in 0..vocab_size {
        entries.push(format!("\"t{i}\":{i}"));
    }
    format!(
        r#"{{"model":{{"type":"BPE","vocab":{{{}}},"merges":[]}},"added_tokens":[]}}"#,
        entries.join(",")
    )
}

pub fn write_safetensors_f32(
    path: &Path,
    tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    extra_meta: Option<&str>,
) {
    let mut payload = Vec::<u8>::new();
    let mut entries = Vec::<String>::new();
    if let Some(meta) = extra_meta {
        entries.push(format!("\"__metadata__\":{meta}"));
    }
    for (name, (shape, vals)) in tensors {
        let start = payload.len();
        for &v in vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let end = payload.len();
        let sh: Vec<String> = shape.iter().map(usize::to_string).collect();
        entries.push(format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
            sh.join(",")
        ));
    }
    let hdr = format!("{{{}}}", entries.join(","));
    let mut out = Vec::with_capacity(8 + hdr.len() + payload.len());
    out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    out.extend_from_slice(hdr.as_bytes());
    out.extend_from_slice(&payload);
    fs::write(path, out).expect("write safetensors");
}

pub fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

pub fn add_dense_mlp(
    t: &mut BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    lp: &str,
    h: usize,
    inter: usize,
    seed: usize,
) {
    t.insert(format!("{lp}.mlp.gate_proj.weight"), (vec![inter, h], det_weights(seed + 1, inter * h, 0.15)));
    t.insert(format!("{lp}.mlp.up_proj.weight"), (vec![inter, h], det_weights(seed + 2, inter * h, 0.15)));
    t.insert(format!("{lp}.mlp.down_proj.weight"), (vec![h, inter], det_weights(seed + 3, h * inter, 0.15)));
}

pub fn add_gqa_layer(
    t: &mut BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    lp: &str,
    h: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    seed: usize,
) {
    t.insert(format!("{lp}.self_attn.q_proj.weight"), (vec![nh * hd, h], det_weights(seed + 1, nh * hd * h, 0.15)));
    t.insert(format!("{lp}.self_attn.k_proj.weight"), (vec![nkv * hd, h], det_weights(seed + 2, nkv * hd * h, 0.15)));
    t.insert(format!("{lp}.self_attn.v_proj.weight"), (vec![nkv * hd, h], det_weights(seed + 3, nkv * hd * h, 0.15)));
    t.insert(format!("{lp}.self_attn.o_proj.weight"), (vec![h, nh * hd], det_weights(seed + 4, h * nh * hd, 0.15)));
}

pub fn add_mla_layer(
    t: &mut BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    lp: &str,
    h: usize,
    nh: usize,
    q_lora: usize,
    kv_lora: usize,
    qk_nope: usize,
    qk_rope: usize,
    v_head: usize,
    seed: usize,
) {
    let q_hd = qk_nope + qk_rope;
    if q_lora > 0 {
        t.insert(format!("{lp}.self_attn.q_a_proj.weight"), (vec![q_lora, h], det_weights(seed + 1, q_lora * h, 0.15)));
        t.insert(format!("{lp}.self_attn.q_a_layernorm.weight"), (vec![q_lora], det_ones_plus(seed + 2, q_lora, 0.05)));
        t.insert(format!("{lp}.self_attn.q_b_proj.weight"), (vec![nh * q_hd, q_lora], det_weights(seed + 3, nh * q_hd * q_lora, 0.15)));
    } else {
        t.insert(format!("{lp}.self_attn.q_proj.weight"), (vec![nh * q_hd, h], det_weights(seed + 1, nh * q_hd * h, 0.15)));
    }
    t.insert(format!("{lp}.self_attn.kv_a_proj.weight"), (vec![kv_lora + qk_rope, h], det_weights(seed + 4, (kv_lora + qk_rope) * h, 0.15)));
    t.insert(format!("{lp}.self_attn.kv_a_layernorm.weight"), (vec![kv_lora], det_ones_plus(seed + 5, kv_lora, 0.05)));
    t.insert(format!("{lp}.self_attn.w_uk.weight"), (vec![nh, qk_nope, kv_lora], det_weights(seed + 6, nh * qk_nope * kv_lora, 0.15)));
    t.insert(format!("{lp}.self_attn.w_uv.weight"), (vec![nh, v_head, kv_lora], det_weights(seed + 7, nh * v_head * kv_lora, 0.15)));
    t.insert(format!("{lp}.self_attn.o_proj.weight"), (vec![h, nh * v_head], det_weights(seed + 8, h * nh * v_head, 0.15)));
}

pub fn verify_corrupt_layout_tag_rejected(dir: &Path) {
    let bad_dir = TempDirGuard::new("corrupt_tag");
    let cfg = fs::read_to_string(dir.join("config.json")).expect("read cfg");
    let bad_cfg = cfg.replacen('{', "{\"daehan_layout_tag\":254,", 1);
    fs::write(bad_dir.path().join("config.json"), bad_cfg).unwrap();
    fs::copy(dir.join("model.safetensors"), bad_dir.path().join("model.safetensors")).unwrap();
    fs::copy(dir.join("tokenizer.json"), bad_dir.path().join("tokenizer.json")).unwrap();
    let err = UnifiedComposableEngine::load(bad_dir.path(), true, 32)
        .err()
        .expect("corrupt TensorLayoutTag must fail closed");
    assert!(
        err.contains("LAYOUT_UNSUPPORTED"),
        "expected LAYOUT_UNSUPPORTED error, got: {err}"
    );
    let hdr_err = inspect_header_only(bad_dir.path(), 32, 16, 2)
        .expect_err("header check must fail closed on corrupt tag");
    assert!(matches!(hdr_err, DirectMountError::LayoutUnsupported(_)));
}

pub fn verify_snapshot_zero_drift(eng: &mut UnifiedComposableEngine, seq: &[u32]) {
    eng.reset_kv_and_state();
    for (i, &tok) in seq[..3].iter().enumerate() {
        let _ = eng.forward_token_logits(tok, i).expect("prefix step");
    }
    let snap = eng.snapshot_universal_state().expect("snapshot");
    assert!(snap.verify_crc32c());

    let cont_a_3 = eng.forward_token_logits(seq[3], 3).expect("cont_a 3");
    let cont_a_4 = eng.forward_token_logits(seq[4], 4).expect("cont_a 4");

    let _ = eng.forward_token_logits(seq[0], 5).expect("diverge");
    eng.restore_universal_state(&snap).expect("restore");
    let cont_b_3 = eng.forward_token_logits(seq[3], 3).expect("cont_b 3");
    let cont_b_4 = eng.forward_token_logits(seq[4], 4).expect("cont_b 4");

    assert_eq!(max_abs_err(&cont_a_3, &cont_b_3), 0.0, "snapshot drift at pos 3");
    assert_eq!(max_abs_err(&cont_a_4, &cont_b_4), 0.0, "snapshot drift at pos 4");
}

pub fn ref_dense_ffn(
    normed: &[f32],
    t: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    lp: &str,
    h: usize,
    inter: usize,
    geglu: bool,
) -> Vec<f32> {
    let mut g = vec![0.0; inter];
    let mut u = vec![0.0; inter];
    let mut act = vec![0.0; inter];
    let mut out = vec![0.0; h];
    matvec_f32_rowmajor(&t[&format!("{lp}.mlp.gate_proj.weight")].1, inter, h, normed, &mut g);
    matvec_f32_rowmajor(&t[&format!("{lp}.mlp.up_proj.weight")].1, inter, h, normed, &mut u);
    for i in 0..inter {
        act[i] = if geglu { gelu_tanh_f32(g[i]) * u[i] } else { silu_f32(g[i]) * u[i] };
    }
    matvec_f32_rowmajor(&t[&format!("{lp}.mlp.down_proj.weight")].1, h, inter, &act, &mut out);
    out
}

pub fn ref_gqa_step(
    normed: &[f32],
    t: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    lp: &str,
    h: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    pos: usize,
    window: usize,
    sink: usize,
    softcap: Option<f32>,
    k_ring: &mut [f32],
    v_ring: &mut [f32],
) -> Vec<f32> {
    let kv_dim = nkv * hd;
    let mut q = vec![0.0; nh * hd];
    let mut k = vec![0.0; kv_dim];
    let mut v = vec![0.0; kv_dim];
    matvec_f32_rowmajor(&t[&format!("{lp}.self_attn.q_proj.weight")].1, nh * hd, h, normed, &mut q);
    matvec_f32_rowmajor(&t[&format!("{lp}.self_attn.k_proj.weight")].1, kv_dim, h, normed, &mut k);
    matvec_f32_rowmajor(&t[&format!("{lp}.self_attn.v_proj.weight")].1, kv_dim, h, normed, &mut v);
    apply_rope_1d_inplace(&mut q, nh, hd, hd, pos, 10_000.0);
    apply_rope_1d_inplace(&mut k, nkv, hd, hd, pos, 10_000.0);
    let slot = if pos < window { pos } else { sink + ((pos - sink) % (window - sink)) };
    k_ring[slot * kv_dim..(slot + 1) * kv_dim].copy_from_slice(&k);
    v_ring[slot * kv_dim..(slot + 1) * kv_dim].copy_from_slice(&v);
    let active = (pos + 1).min(window);
    let mut concat = vec![0.0; nh * hd];
    let scale = 1.0 / (hd as f32).sqrt();
    for hi in 0..nh {
        let kvh = hi / (nh / nkv);
        let mut scs = vec![0.0f32; active];
        let mut mx = f32::NEG_INFINITY;
        for s in 0..active {
            let mut d = 0.0f64;
            for j in 0..hd {
                d += f64::from(q[hi * hd + j]) * f64::from(k_ring[s * kv_dim + kvh * hd + j]);
            }
            let mut sc = (d as f32) * scale;
            if let Some(c) = softcap {
                sc = c * (sc / c).tanh();
            }
            scs[s] = sc;
            mx = mx.max(sc);
        }
        let mut sum = 0.0f64;
        for sc in &mut scs {
            let e = f64::from(*sc - mx).exp();
            *sc = e as f32;
            sum += e;
        }
        for s in 0..active {
            let w = scs[s] / (sum as f32);
            for j in 0..hd {
                concat[hi * hd + j] += w * v_ring[s * kv_dim + kvh * hd + j];
            }
        }
    }
    let mut out = vec![0.0; h];
    matvec_f32_rowmajor(&t[&format!("{lp}.self_attn.o_proj.weight")].1, h, nh * hd, &concat, &mut out);
    out
}

pub fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

pub fn ref_mla_step(
    normed: &[f32],
    t: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    lp: &str,
    h: usize,
    nh: usize,
    q_lora: usize,
    kv_lora: usize,
    qk_nope: usize,
    qk_rope: usize,
    v_head: usize,
    pos: usize,
    lat_cache: &mut [f32],
) -> Vec<f32> {
    let lat_dim = kv_lora + qk_rope;
    let mut kv_raw = vec![0.0; lat_dim];
    matvec_f32_rowmajor(&t[&format!("{lp}.self_attn.kv_a_proj.weight")].1, lat_dim, h, normed, &mut kv_raw);
    let mut c_kv = vec![0.0; kv_lora];
    rmsnorm_f32_mode(&kv_raw[..kv_lora], &t[&format!("{lp}.self_attn.kv_a_layernorm.weight")].1, 1e-6, false, &mut c_kv);
    let mut k_pe = kv_raw[kv_lora..].to_vec();
    apply_rope_1d_inplace(&mut k_pe, 1, qk_rope, qk_rope, pos, 10_000.0);
    lat_cache[pos * lat_dim..pos * lat_dim + kv_lora].copy_from_slice(&c_kv);
    lat_cache[pos * lat_dim + kv_lora..(pos + 1) * lat_dim].copy_from_slice(&k_pe);

    let q_hd = qk_nope + qk_rope;
    let mut q_all = vec![0.0; nh * q_hd];
    if q_lora > 0 {
        let mut ql = vec![0.0; q_lora];
        matvec_f32_rowmajor(&t[&format!("{lp}.self_attn.q_a_proj.weight")].1, q_lora, h, normed, &mut ql);
        let mut qln = vec![0.0; q_lora];
        rmsnorm_f32_mode(&ql, &t[&format!("{lp}.self_attn.q_a_layernorm.weight")].1, 1e-6, false, &mut qln);
        matvec_f32_rowmajor(&t[&format!("{lp}.self_attn.q_b_proj.weight")].1, nh * q_hd, q_lora, &qln, &mut q_all);
    } else {
        matvec_f32_rowmajor(&t[&format!("{lp}.self_attn.q_proj.weight")].1, nh * q_hd, h, normed, &mut q_all);
    }

    let mut ov = vec![0.0; nh * v_head];
    for hi in 0..nh {
        let qn = &q_all[hi * q_hd..hi * q_hd + qk_nope];
        let mut qr = q_all[hi * q_hd + qk_nope..(hi + 1) * q_hd].to_vec();
        apply_rope_1d_inplace(&mut qr, 1, qk_rope, qk_rope, pos, 10_000.0);
        let mut q_abs = vec![0.0f32; kv_lora];
        for d in 0..qk_nope {
            for l in 0..kv_lora {
                q_abs[l] += qn[d] * t[&format!("{lp}.self_attn.w_uk.weight")].1[hi * qk_nope * kv_lora + d * kv_lora + l];
            }
        }
        let mut scs = vec![0.0f32; pos + 1];
        let mut mx = f32::NEG_INFINITY;
        for s in 0..=pos {
            let mut dot = 0.0f64;
            for l in 0..kv_lora { dot += f64::from(q_abs[l]) * f64::from(lat_cache[s * lat_dim + l]); }
            for r in 0..qk_rope { dot += f64::from(qr[r]) * f64::from(lat_cache[s * lat_dim + kv_lora + r]); }
            scs[s] = (dot as f32) / (q_hd as f32).sqrt();
            mx = mx.max(scs[s]);
        }
        let mut sum = 0.0f64;
        for sc in &mut scs { let e = f64::from(*sc - mx).exp(); *sc = e as f32; sum += e; }
        let mut olat = vec![0.0f32; kv_lora];
        for s in 0..=pos {
            let p = scs[s] / (sum as f32);
            for l in 0..kv_lora { olat[l] += p * lat_cache[s * lat_dim + l]; }
        }
        let uv_off = hi * v_head * kv_lora;
        matvec_f32_rowmajor(&t[&format!("{lp}.self_attn.w_uv.weight")].1[uv_off..uv_off + v_head * kv_lora], v_head, kv_lora, &olat, &mut ov[hi * v_head..(hi + 1) * v_head]);
    }
    let mut attn = vec![0.0; h];
    matvec_f32_rowmajor(&t[&format!("{lp}.self_attn.o_proj.weight")].1, h, nh * v_head, &ov, &mut attn);
    attn
}

fn ref_hc_pre(
    streams: &[f32],
    t: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    prefix: &str,
    c: usize,
    h: usize,
    r: usize,
) -> Vec<f32> {
    let mut normed = vec![0.0f32; c * h];
    let nw = &t[&format!("{prefix}.norm.weight")].1;
    for s in 0..c {
        rmsnorm_f32_mode(&streams[s * h..(s + 1) * h], nw, 1e-6, true, &mut normed[s * h..(s + 1) * h]);
    }
    let mut low = vec![0.0f32; r];
    matvec_f32_rowmajor(&t[&format!("{prefix}.down.weight")].1, r, c * h, &normed, &mut low);
    for v in &mut low { *v = silu_f32(*v); }
    let mut alpha = vec![0.0f32; c];
    matvec_f32_rowmajor(&t[&format!("{prefix}.up.weight")].1, c, r, &low, &mut alpha);
    for v in &mut alpha { *v = sigmoid_f32(*v); }
    let mut mixed = vec![0.0f32; h];
    for s in 0..c {
        for i in 0..h { mixed[i] += alpha[s] * streams[s * h + i]; }
    }
    mixed
}

fn ref_hc_inject(
    streams: &mut [f32],
    sub_out: &[f32],
    t: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    prefix: &str,
    c: usize,
    h: usize,
) {
    let mut beta = vec![0.0f32; c];
    matvec_f32_rowmajor(&t[&format!("{prefix}.inject.weight")].1, c, h, sub_out, &mut beta);
    for s in 0..c {
        let b = sigmoid_f32(beta[s]);
        for i in 0..h { streams[s * h + i] += b * sub_out[i]; }
    }
}

pub fn ref_qwen4_hc_ple_step(
    tok: u32,
    pos: usize,
    ple_vec: &[f32],
    t: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    conv_states: &mut [Vec<f32>],
    rec_states: &mut [Vec<f32>],
    k_ring: &mut [f32],
    v_ring: &mut [f32],
) -> Vec<f32> {
    let (h, inter, vocab) = (16usize, 24usize, 32usize);
    let (nh, nkv, hd) = (2usize, 1usize, 8usize);
    let (dn_kh, dn_vh, dn_hd, conv_k) = (2usize, 4usize, 4usize, 3usize);
    let (hc_c, hc_r) = (4usize, 8usize);

    let emb = &t["model.embed_tokens.weight"].1[tok as usize * h..(tok as usize + 1) * h];
    let mut streams = vec![0.0f32; hc_c * h];
    for s in 0..hc_c { streams[s * h..(s + 1) * h].copy_from_slice(emb); }

    let mut normed = vec![0.0f32; h];
    for l in 0..4usize {
        let lp = format!("model.layers.{l}");
        if l == 1 {
            let mut ple_delta = vec![0.0f32; h];
            matvec_f32_rowmajor(&t[&format!("{lp}.ple.proj.weight")].1, h, ple_vec.len(), ple_vec, &mut ple_delta);
            for s in 0..hc_c {
                for i in 0..h { streams[s * h + i] += ple_delta[i]; }
            }
        }
        let seq_in = ref_hc_pre(&streams, t, &format!("{lp}.hc_attn"), hc_c, h, hc_r);
        rmsnorm_f32_mode(&seq_in, &t[&format!("{lp}.input_layernorm.weight")].1, 1e-6, true, &mut normed);

        let sub_out = if l < 3 {
            let conv_dim = (2 * dn_kh + dn_vh) * dn_hd;
            let v_dim = dn_vh * dn_hd;
            let mut qkv_raw = vec![0.0f32; conv_dim];
            matvec_f32_rowmajor(&t[&format!("{lp}.linear_attn.in_proj_qkv.weight")].1, conv_dim, h, &normed, &mut qkv_raw);
            let mut qkv = vec![0.0f32; conv_dim];
            deltanet_conv1d_silu_step_f32(&qkv_raw, &t[&format!("{lp}.linear_attn.conv1d.weight")].1, &mut conv_states[l], conv_dim, conv_k, &mut qkv);
            let mut z = vec![0.0; v_dim];
            let mut b_p = vec![0.0; dn_vh];
            let mut a_p = vec![0.0; dn_vh];
            matvec_f32_rowmajor(&t[&format!("{lp}.linear_attn.in_proj_z.weight")].1, v_dim, h, &normed, &mut z);
            matvec_f32_rowmajor(&t[&format!("{lp}.linear_attn.in_proj_b.weight")].1, dn_vh, h, &normed, &mut b_p);
            matvec_f32_rowmajor(&t[&format!("{lp}.linear_attn.in_proj_a.weight")].1, dn_vh, h, &normed, &mut a_p);
            let mut dn_out = vec![0.0f32; v_dim];
            let qk_dim = dn_kh * dn_hd;
            let rep = dn_vh / dn_kh;
            for vh in 0..dn_vh {
                let kh = vh / rep;
                let qh = &qkv[kh * dn_hd..(kh + 1) * dn_hd];
                let kh_v = &qkv[qk_dim + kh * dn_hd..qk_dim + (kh + 1) * dn_hd];
                let vh_v = &qkv[2 * qk_dim + vh * dn_hd..2 * qk_dim + (vh + 1) * dn_hd];
                let qinv = (1.0 / (dn_hd as f32).sqrt()) / (qh.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
                let kinv = 1.0 / (kh_v.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
                let beta = sigmoid_f32(b_p[vh]);
                let g = (-t[&format!("{lp}.linear_attn.A_log")].1[vh].exp()
                    * softplus_f32(a_p[vh] + t[&format!("{lp}.linear_attn.dt_bias")].1[vh])).exp();
                let st = &mut rec_states[l][vh * dn_hd * dn_hd..(vh + 1) * dn_hd * dn_hd];
                for s in st.iter_mut() { *s *= g; }
                let mut kv_mem = vec![0.0f32; dn_hd];
                for d in 0..dn_hd {
                    let kn = kh_v[d] * kinv;
                    for dv in 0..dn_hd { kv_mem[dv] += st[d * dn_hd + dv] * kn; }
                }
                let mut oh = vec![0.0f32; dn_hd];
                for d in 0..dn_hd {
                    let kn = kh_v[d] * kinv;
                    let qn = qh[d] * qinv;
                    for dv in 0..dn_hd {
                        let delta = (vh_v[dv] - kv_mem[dv]) * beta;
                        st[d * dn_hd + dv] += kn * delta;
                        oh[dv] += st[d * dn_hd + dv] * qn;
                    }
                }
                let mut on = vec![0.0f32; dn_hd];
                rmsnorm_f32_mode(&oh, &t[&format!("{lp}.linear_attn.norm.weight")].1, 1e-6, false, &mut on);
                for dv in 0..dn_hd {
                    dn_out[vh * dn_hd + dv] = on[dv] * sigmoid_f32(z[vh * dn_hd + dv]);
                }
            }
            let mut ao = vec![0.0f32; h];
            matvec_f32_rowmajor(&t[&format!("{lp}.linear_attn.out_proj.weight")].1, h, v_dim, &dn_out, &mut ao);
            ao
        } else {
            ref_gqa_step(&normed, t, &lp, h, nh, nkv, hd, pos, 32, 0, None, k_ring, v_ring)
        };
        ref_hc_inject(&mut streams, &sub_out, t, &format!("{lp}.hc_attn"), hc_c, h);

        let ffn_in = ref_hc_pre(&streams, t, &format!("{lp}.hc_ffn"), hc_c, h, hc_r);
        rmsnorm_f32_mode(&ffn_in, &t[&format!("{lp}.post_attention_layernorm.weight")].1, 1e-6, true, &mut normed);

        let mut rlog = vec![0.0f32; 4];
        matvec_f32_rowmajor(&t[&format!("{lp}.mlp.gate.weight")].1, 4, h, &normed, &mut rlog);
        let mx = rlog.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<(usize, f32)> = rlog.iter().enumerate().map(|(i, &v)| (i, (v - mx).exp())).collect();
        let psum: f32 = probs.iter().map(|&(_, v)| v).sum();
        for (_, p) in &mut probs { *p /= psum; }
        probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        probs.truncate(2);
        let tsum: f32 = probs.iter().map(|&(_, v)| v).sum();
        let mut ffn_out = vec![0.0f32; h];
        for (eid, wt) in probs {
            let mut g = vec![0.0; inter]; let mut u = vec![0.0; inter]; let mut a = vec![0.0; inter]; let mut o = vec![0.0; h];
            matvec_f32_rowmajor(&t[&format!("{lp}.mlp.experts.{eid}.gate_proj.weight")].1, inter, h, &normed, &mut g);
            matvec_f32_rowmajor(&t[&format!("{lp}.mlp.experts.{eid}.up_proj.weight")].1, inter, h, &normed, &mut u);
            for i in 0..inter { a[i] = silu_f32(g[i]) * u[i]; }
            matvec_f32_rowmajor(&t[&format!("{lp}.mlp.experts.{eid}.down_proj.weight")].1, h, inter, &a, &mut o);
            for i in 0..h { ffn_out[i] += o[i] * (wt / tsum); }
        }
        let mut sg = vec![0.0; inter]; let mut su = vec![0.0; inter]; let mut sa = vec![0.0; inter]; let mut so = vec![0.0; h];
        matvec_f32_rowmajor(&t[&format!("{lp}.mlp.shared_expert.gate_proj.weight")].1, inter, h, &normed, &mut sg);
        matvec_f32_rowmajor(&t[&format!("{lp}.mlp.shared_expert.up_proj.weight")].1, inter, h, &normed, &mut su);
        for i in 0..inter { sa[i] = silu_f32(sg[i]) * su[i]; }
        matvec_f32_rowmajor(&t[&format!("{lp}.mlp.shared_expert.down_proj.weight")].1, h, inter, &sa, &mut so);
        for i in 0..h { ffn_out[i] += so[i]; }
        ref_hc_inject(&mut streams, &ffn_out, t, &format!("{lp}.hc_ffn"), hc_c, h);
    }

    let hidden = ref_hc_pre(&streams, t, "model.hc_final", hc_c, h, hc_r);
    rmsnorm_f32_mode(&hidden, &t["model.norm.weight"].1, 1e-6, true, &mut normed);
    let mut logits = vec![0.0f32; vocab];
    matvec_f32_rowmajor(&t["lm_head.weight"].1, vocab, h, &normed, &mut logits);
    logits
}
