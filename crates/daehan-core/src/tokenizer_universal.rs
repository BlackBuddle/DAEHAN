// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Universal pure-Rust multi-tokenizer facade (`X05`):
//! - [`UniversalTokenizerKind::ByteLevelBpe`] wrapping [`crate::tokenizer::TokenizerCodec`]
//! - [`UniversalTokenizerKind::SentencePieceUnigram`] with exact Viterbi max-score DP
//!   (`▁` space normalization, `<unk>` and `<0xXX>` byte-fallback)
//! - [`UniversalTokenizerKind::TableBpe`] (Tiktoken / direct byte-rank table BPE)
//! (`0` unsafe, `0` OS I/O, `0` external crates).

use std::collections::{HashMap, HashSet};

use crate::image_codec::decode_base64;
use crate::json_mini::{parse_json, JsonValue};
use crate::tokenizer::{TokenizerCodec, TokenizerError};

/// SentencePiece whitespace replacement symbol (`U+2581` LOWER ONE EIGHTH BLOCK).
pub const SENTENCEPIECE_SPACE: char = '\u{2581}';

/// Active tokenization algorithm backing [`UniversalTokenizer`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UniversalTokenizerKind {
    ByteLevelBpe = 1,
    SentencePieceUnigram = 2,
    TableBpe = 3,
}

impl UniversalTokenizerKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ByteLevelBpe => "ByteLevelBpe",
            Self::SentencePieceUnigram => "SentencePieceUnigram",
            Self::TableBpe => "TableBpe",
        }
    }
}

/// Parse `<0xXX>` SentencePiece byte-fallback token text into its raw byte value.
#[must_use]
pub fn parse_sp_byte_token(piece: &str) -> Option<u8> {
    let bytes = piece.as_bytes();
    if bytes.len() != 6 || &bytes[0..3] != b"<0x" || bytes[5] != b'>' {
        return None;
    }
    let hex = core::str::from_utf8(&bytes[3..5]).ok()?;
    u8::from_str_radix(hex, 16).ok()
}

/// Pure-Rust SentencePiece / Unigram tokenizer with Viterbi max-score DP (`X05`).
#[derive(Debug, Clone)]
pub struct SentencePieceUnigramCodec {
    pieces: Vec<(String, f64)>,
    piece_to_id: HashMap<String, u32>,
    byte_fallback_ids: [Option<u32>; 256],
    id_to_byte_fallback: HashMap<u32, u8>,
    unk_id: u32,
    unk_penalty: f64,
    max_piece_bytes: usize,
    add_dummy_prefix: bool,
    special_tokens: Vec<(String, u32)>,
    special_ids: HashSet<u32>,
}

impl SentencePieceUnigramCodec {
    /// Construct a Unigram codec from `(piece, log_prob)` entries, `unk_id`, and `add_dummy_prefix`.
    pub fn from_pieces(
        pieces: Vec<(String, f64)>,
        unk_id: u32,
        add_dummy_prefix: bool,
    ) -> Result<Self, TokenizerError> {
        if pieces.is_empty() {
            return Err(TokenizerError::InvalidFormat(
                "Unigram vocab must be non-empty",
            ));
        }
        if (unk_id as usize) >= pieces.len() {
            return Err(TokenizerError::InvalidFormat(
                "Unigram unk_id out of vocab bounds",
            ));
        }
        let mut piece_to_id = HashMap::with_capacity(pieces.len());
        let mut byte_fallback_ids = [None; 256];
        let mut id_to_byte_fallback = HashMap::new();
        let mut max_piece_bytes = 1usize;
        let mut min_score = 0.0f64;

        for (idx, (piece, score)) in pieces.iter().enumerate() {
            if !score.is_finite() {
                return Err(TokenizerError::InvalidFormat(
                    "Unigram piece score must be finite",
                ));
            }
            if *score < min_score {
                min_score = *score;
            }
            let id = u32::try_from(idx)
                .map_err(|_| TokenizerError::InvalidFormat("Unigram vocab overflows u32"))?;
            if let Some(raw_byte) = parse_sp_byte_token(piece) {
                byte_fallback_ids[usize::from(raw_byte)] = Some(id);
                id_to_byte_fallback.insert(id, raw_byte);
            }
            if !piece.is_empty() {
                max_piece_bytes = max_piece_bytes.max(piece.len());
                piece_to_id.entry(piece.clone()).or_insert(id);
            }
        }

        let unk_penalty = min_score - 10.0;
        Ok(Self {
            pieces,
            piece_to_id,
            byte_fallback_ids,
            id_to_byte_fallback,
            unk_id,
            unk_penalty,
            max_piece_bytes,
            add_dummy_prefix,
            special_tokens: Vec::new(),
            special_ids: HashSet::new(),
        })
    }

    /// Register literal special tokens (longest-first matching during encoding).
    pub fn with_special_tokens(mut self, specials: Vec<(String, u32)>) -> Self {
        for (tok, id) in specials {
            if tok.is_empty() {
                continue;
            }
            self.special_ids.insert(id);
            self.special_tokens.push((tok, id));
        }
        self.special_tokens
            .sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));
        self
    }

    /// Parse a HuggingFace `tokenizer.json` whose `model.type == "Unigram"`.
    pub fn from_tokenizer_json(json_str: &str) -> Result<Self, TokenizerError> {
        let root = parse_json(json_str)?;
        let model = root
            .get("model")
            .ok_or(TokenizerError::MissingField("model"))?;
        let model_type = model
            .get("type")
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        if model_type != "Unigram" {
            return Err(TokenizerError::InvalidFormat(
                "expected model.type == 'Unigram'",
            ));
        }
        let vocab_arr = model
            .get("vocab")
            .and_then(JsonValue::as_array)
            .ok_or(TokenizerError::MissingField("model.vocab"))?;
        let mut pieces = Vec::with_capacity(vocab_arr.len());
        for entry in vocab_arr {
            let pair = entry.as_array().ok_or(TokenizerError::InvalidFormat(
                "Unigram vocab entry must be [piece, score]",
            ))?;
            if pair.len() != 2 {
                return Err(TokenizerError::InvalidFormat(
                    "Unigram vocab entry must have length 2",
                ));
            }
            let piece = pair[0]
                .as_str()
                .ok_or(TokenizerError::InvalidFormat("Unigram piece must be string"))?;
            let score = pair[1]
                .as_f64()
                .ok_or(TokenizerError::InvalidFormat("Unigram score must be number"))?;
            pieces.push((piece.to_owned(), score));
        }
        let unk_id = model
            .get("unk_id")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0);
        let unk_u32 = u32::try_from(unk_id)
            .map_err(|_| TokenizerError::InvalidFormat("unk_id overflows u32"))?;

        let mut specials = Vec::new();
        if let Some(arr) = root.get("added_tokens").and_then(JsonValue::as_array) {
            for item in arr {
                if let (Some(content), Some(id_u64)) = (
                    item.get("content").and_then(JsonValue::as_str),
                    item.get("id").and_then(JsonValue::as_u64),
                ) {
                    if let Ok(id) = u32::try_from(id_u64) {
                        if matches!(item.get("special"), Some(JsonValue::Bool(true))) {
                            specials.push((content.to_owned(), id));
                        }
                    }
                }
            }
        }
        let codec = Self::from_pieces(pieces, unk_u32, true)?;
        Ok(codec.with_special_tokens(specials))
    }

    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    /// Encode `text` into token IDs via exact Viterbi max-score DP, preserving special tokens.
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let len = text.len();
        let mut plain_start = 0usize;
        let mut pos = 0usize;

        while pos < len {
            let mut matched: Option<(usize, u32)> = None;
            let tail = &text[pos..];
            for (tok, id) in &self.special_tokens {
                if tail.starts_with(tok.as_str()) {
                    matched = Some((tok.len(), *id));
                    break;
                }
            }
            if let Some((tok_len, tok_id)) = matched {
                if pos > plain_start {
                    self.encode_plain_segment(&text[plain_start..pos], &mut out);
                }
                out.push(tok_id);
                pos += tok_len;
                plain_start = pos;
            } else {
                let step = text[pos..].chars().next().map(char::len_utf8).unwrap_or(1);
                pos += step;
            }
        }
        if plain_start < len {
            self.encode_plain_segment(&text[plain_start..len], &mut out);
        }
        out
    }

    fn encode_plain_segment(&self, segment: &str, out: &mut Vec<u32>) {
        let opts = UnigramViterbiOpts {
            unk_id: self.unk_id,
            unk_penalty: self.unk_penalty,
            max_piece_bytes: self.max_piece_bytes,
            add_dummy_prefix: self.add_dummy_prefix,
        };
        let ids = encode_unigram(
            segment,
            &self.pieces,
            &self.piece_to_id,
            &self.byte_fallback_ids,
            opts,
        );
        out.extend(ids);
    }

    /// Decode Unigram token IDs back into UTF-8 text (reversing `▁` and `<0xXX>` byte-fallback).
    pub fn decode_with_specials(
        &self,
        ids: &[u32],
        skip_special: bool,
    ) -> Result<String, TokenizerError> {
        let mut out = String::new();
        let mut pending_bytes: Vec<u8> = Vec::new();

        for &id in ids {
            if skip_special && self.special_ids.contains(&id) {
                continue;
            }
            if let Some(&raw_byte) = self.id_to_byte_fallback.get(&id) {
                pending_bytes.push(raw_byte);
                continue;
            }
            let (piece, _) = self
                .pieces
                .get(id as usize)
                .ok_or(TokenizerError::UnknownTokenId(id))?;
            if !pending_bytes.is_empty() {
                out.push_str(&String::from_utf8_lossy(&pending_bytes));
                pending_bytes.clear();
            }
            for ch in piece.chars() {
                if ch == SENTENCEPIECE_SPACE {
                    out.push(' ');
                } else {
                    out.push(ch);
                }
            }
        }
        if !pending_bytes.is_empty() {
            out.push_str(&String::from_utf8_lossy(&pending_bytes));
        }
        if self.add_dummy_prefix && out.starts_with(' ') {
            out.remove(0);
        }
        Ok(out)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        self.decode_with_specials(ids, true)
    }
}

/// Parameters controlling Viterbi max-score Unigram segmentation in [`encode_unigram`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnigramViterbiOpts {
    pub unk_id: u32,
    pub unk_penalty: f64,
    pub max_piece_bytes: usize,
    pub add_dummy_prefix: bool,
}

/// Pure-Rust Viterbi max-score DP Unigram encoder with `▁` space normalization and `<0xXX>`/`<unk>`
/// byte fallback (`0` panics on empty or arbitrary UTF-8 inputs).
#[must_use]
pub fn encode_unigram(
    text: &str,
    pieces: &[(String, f64)],
    piece_to_id: &HashMap<String, u32>,
    byte_fallback_ids: &[Option<u32>; 256],
    opts: UnigramViterbiOpts,
) -> Vec<u32> {
    if text.is_empty() {
        return Vec::new();
    }
    let mut norm = String::with_capacity(text.len() + 3);
    if opts.add_dummy_prefix && !text.starts_with(SENTENCEPIECE_SPACE) {
        norm.push(SENTENCEPIECE_SPACE);
    }
    for ch in text.chars() {
        norm.push(if ch == ' ' { SENTENCEPIECE_SPACE } else { ch });
    }

    let n = norm.len();
    let mut best_score = vec![f64::NEG_INFINITY; n + 1];
    let mut backptr: Vec<Option<(usize, Option<u32>)>> = vec![None; n + 1];
    best_score[0] = 0.0;

    let mut boundaries: Vec<usize> = norm.char_indices().map(|(i, _)| i).collect();
    boundaries.push(n);

    for (bi, &start) in boundaries[..boundaries.len() - 1].iter().enumerate() {
        let base = best_score[start];
        if !base.is_finite() {
            continue;
        }
        let limit = start.saturating_add(opts.max_piece_bytes).min(n);
        for &end in &boundaries[bi + 1..] {
            if end > limit {
                break;
            }
            if let Some(&id) = piece_to_id.get(&norm[start..end]) {
                let score = pieces.get(id as usize).map(|p| p.1).unwrap_or(opts.unk_penalty);
                let cand = base + score;
                if cand > best_score[end] {
                    best_score[end] = cand;
                    backptr[end] = Some((start, Some(id)));
                }
            }
        }
        let next_pos = boundaries[bi + 1];
        let fallback_cand = base + opts.unk_penalty;
        if fallback_cand > best_score[next_pos] {
            best_score[next_pos] = fallback_cand;
            backptr[next_pos] = Some((start, None));
        }
    }

    let mut rev_tokens: Vec<u32> = Vec::new();
    let mut cur = n;
    while cur > 0 {
        let Some((prev, maybe_id)) = backptr[cur] else {
            break;
        };
        match maybe_id {
            Some(id) => rev_tokens.push(id),
            None => {
                let chunk = &norm[prev..cur];
                let raw_bytes = if chunk == "\u{2581}" { b" ".as_slice() } else { chunk.as_bytes() };
                for &b in raw_bytes.iter().rev() {
                    rev_tokens.push(byte_fallback_ids[usize::from(b)].unwrap_or(opts.unk_id));
                }
            }
        }
        cur = prev;
    }
    rev_tokens.reverse();
    rev_tokens
}

/// Pure-Rust Tiktoken / direct byte-rank table BPE tokenizer (`X05`).
#[derive(Debug, Clone)]
pub struct TableBpeCodec {
    bytes_to_rank: HashMap<Vec<u8>, u32>,
    rank_to_bytes: HashMap<u32, Vec<u8>>,
    special_tokens: Vec<(String, u32)>,
    special_ids: HashSet<u32>,
}

impl TableBpeCodec {
    /// Build a direct byte-rank table BPE codec from `(token_bytes, rank)` entries and special tokens.
    pub fn from_rank_table(
        entries: Vec<(Vec<u8>, u32)>,
        special_tokens: Vec<(String, u32)>,
    ) -> Result<Self, TokenizerError> {
        if entries.is_empty() {
            return Err(TokenizerError::InvalidFormat(
                "TableBpe rank table must be non-empty",
            ));
        }
        let mut bytes_to_rank = HashMap::with_capacity(entries.len());
        let mut rank_to_bytes = HashMap::with_capacity(entries.len() + special_tokens.len());
        for (bytes, rank) in entries {
            if bytes.is_empty() {
                return Err(TokenizerError::InvalidFormat(
                    "TableBpe token bytes must be non-empty",
                ));
            }
            bytes_to_rank.insert(bytes.clone(), rank);
            rank_to_bytes.insert(rank, bytes);
        }
        let mut specials = Vec::new();
        let mut special_ids = HashSet::new();
        for (tok, id) in special_tokens {
            if tok.is_empty() {
                continue;
            }
            rank_to_bytes.insert(id, tok.as_bytes().to_vec());
            special_ids.insert(id);
            specials.push((tok, id));
        }
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        Ok(Self {
            bytes_to_rank,
            rank_to_bytes,
            special_tokens: specials,
            special_ids,
        })
    }

    /// Parse standard Tiktoken text lines (`<base64_bytes> <rank>`).
    pub fn from_tiktoken_lines(
        lines: &str,
        special_tokens: Vec<(String, u32)>,
    ) -> Result<Self, TokenizerError> {
        let mut entries = Vec::new();
        for raw in lines.lines() {
            let line = raw.trim();
            if line.is_empty() {
                continue;
            }
            let (b64, rank_str) = line.split_once(' ').ok_or(TokenizerError::InvalidFormat(
                "tiktoken line must be '<base64> <rank>'",
            ))?;
            let bytes = decode_base64(b64.trim())
                .map_err(|_| TokenizerError::InvalidFormat("invalid base64 in tiktoken line"))?;
            let rank = rank_str
                .trim()
                .parse::<u32>()
                .map_err(|_| TokenizerError::InvalidFormat("invalid rank integer in tiktoken"))?;
            entries.push((bytes, rank));
        }
        Self::from_rank_table(entries, special_tokens)
    }

    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.rank_to_bytes.len()
    }

    /// Encode UTF-8 text into byte-rank BPE token IDs (splitting literal special tokens first).
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let len = text.len();
        let mut plain_start = 0usize;
        let mut pos = 0usize;
        while pos < len {
            let mut matched: Option<(usize, u32)> = None;
            let tail = &text[pos..];
            for (tok, id) in &self.special_tokens {
                if tail.starts_with(tok.as_str()) {
                    matched = Some((tok.len(), *id));
                    break;
                }
            }
            if let Some((tok_len, tok_id)) = matched {
                if pos > plain_start {
                    self.encode_bytes(text[plain_start..pos].as_bytes(), &mut out);
                }
                out.push(tok_id);
                pos += tok_len;
                plain_start = pos;
            } else {
                let step = text[pos..].chars().next().map(char::len_utf8).unwrap_or(1);
                pos += step;
            }
        }
        if plain_start < len {
            self.encode_bytes(text[plain_start..len].as_bytes(), &mut out);
        }
        out
    }

    fn encode_bytes(&self, bytes: &[u8], out: &mut Vec<u32>) {
        if bytes.is_empty() {
            return;
        }
        if let Some(&rank) = self.bytes_to_rank.get(bytes) {
            out.push(rank);
            return;
        }
        let mut parts: Vec<usize> = (0..=bytes.len()).collect();
        while parts.len() > 2 {
            let mut best_rank = u32::MAX;
            let mut best_idx: Option<usize> = None;
            for i in 0..(parts.len() - 2) {
                let slice = &bytes[parts[i]..parts[i + 2]];
                if let Some(&rank) = self.bytes_to_rank.get(slice) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(merge_i) = best_idx else {
                break;
            };
            parts.remove(merge_i + 1);
        }
        for w in parts.windows(2) {
            if let Some(&rank) = self.bytes_to_rank.get(&bytes[w[0]..w[1]]) {
                out.push(rank);
            }
        }
    }

    pub fn decode_with_specials(
        &self,
        ids: &[u32],
        skip_special: bool,
    ) -> Result<String, TokenizerError> {
        let mut raw = Vec::new();
        for &id in ids {
            if skip_special && self.special_ids.contains(&id) {
                continue;
            }
            let bytes = self
                .rank_to_bytes
                .get(&id)
                .ok_or(TokenizerError::UnknownTokenId(id))?;
            raw.extend_from_slice(bytes);
        }
        Ok(String::from_utf8_lossy(&raw).into_owned())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        self.decode_with_specials(ids, true)
    }
}

/// Unified pure-Rust tokenizer facade supporting Byte-Level BPE, SentencePiece/Unigram, and Table BPE.
#[derive(Debug, Clone)]
pub enum UniversalTokenizer {
    ByteLevelBpe(TokenizerCodec),
    SentencePieceUnigram(SentencePieceUnigramCodec),
    TableBpe(TableBpeCodec),
}

impl UniversalTokenizer {
    #[must_use]
    pub const fn kind(&self) -> UniversalTokenizerKind {
        match self {
            Self::ByteLevelBpe(_) => UniversalTokenizerKind::ByteLevelBpe,
            Self::SentencePieceUnigram(_) => UniversalTokenizerKind::SentencePieceUnigram,
            Self::TableBpe(_) => UniversalTokenizerKind::TableBpe,
        }
    }

    #[must_use]
    pub fn vocab_size(&self) -> usize {
        match self {
            Self::ByteLevelBpe(c) => c.vocab_size(),
            Self::SentencePieceUnigram(c) => c.vocab_size(),
            Self::TableBpe(c) => c.vocab_size(),
        }
    }

    /// Auto-detect and parse a HuggingFace `tokenizer.json` (`Unigram` or `BPE`).
    pub fn from_tokenizer_json(json_str: &str) -> Result<Self, TokenizerError> {
        let root = parse_json(json_str)?;
        let model_type = root
            .get("model")
            .and_then(|m| m.get("type"))
            .and_then(JsonValue::as_str)
            .unwrap_or("BPE");
        if model_type == "Unigram" {
            Ok(Self::SentencePieceUnigram(
                SentencePieceUnigramCodec::from_tokenizer_json(json_str)?,
            ))
        } else {
            Ok(Self::ByteLevelBpe(TokenizerCodec::from_tokenizer_json(
                json_str,
            )?))
        }
    }

    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<u32> {
        match self {
            Self::ByteLevelBpe(c) => c.encode(text),
            Self::SentencePieceUnigram(c) => c.encode(text),
            Self::TableBpe(c) => c.encode(text),
        }
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        self.decode_with_specials(ids, true)
    }

    pub fn decode_with_specials(
        &self,
        ids: &[u32],
        skip_special: bool,
    ) -> Result<String, TokenizerError> {
        match self {
            Self::ByteLevelBpe(c) => c.decode_with_specials(ids, skip_special),
            Self::SentencePieceUnigram(c) => c.decode_with_specials(ids, skip_special),
            Self::TableBpe(c) => c.decode_with_specials(ids, skip_special),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image_codec::encode_base64;

    #[test]
    fn test_unigram_viterbi_optimal_path_and_byte_fallback() {
        let mut pieces = vec![
            ("<unk>".to_owned(), 0.0),
            ("<s>".to_owned(), 0.0),
            ("</s>".to_owned(), 0.0),
            ("\u{2581}".to_owned(), -2.0),
            ("\u{2581}hello".to_owned(), -1.0),
            ("\u{2581}hel".to_owned(), -2.5),
            ("lo".to_owned(), -2.5),
            ("\u{2581}world".to_owned(), -1.2),
            ("!".to_owned(), -1.5),
        ];
        for b in 0u8..=255 {
            pieces.push((format!("<0x{b:02X}>"), -20.0));
        }
        let sp = SentencePieceUnigramCodec::from_pieces(pieces, 0, true)
            .expect("valid unigram")
            .with_special_tokens(vec![("<s>".to_owned(), 1), ("</s>".to_owned(), 2)]);
        let tok = UniversalTokenizer::SentencePieceUnigram(sp);
        assert_eq!(tok.kind(), UniversalTokenizerKind::SentencePieceUnigram);
        assert_eq!(tok.encode("hello world!"), vec![4, 7, 8]);
        assert_eq!(tok.decode(&[4, 7, 8]).expect("decode"), "hello world!");
        let utf8_text = "안녕 🚀!";
        assert_eq!(tok.decode(&tok.encode(utf8_text)).expect("utf8"), utf8_text);
        assert!(tok.encode("").is_empty());
        assert_eq!(tok.decode(&tok.encode("<s>hello</s>")).expect("specials"), "hello");
    }

    #[test]
    fn test_table_bpe_tiktoken_and_auto_unigram_json() {
        let mut lines = String::new();
        for b in 0u8..=255 {
            lines.push_str(&format!("{} {b}\n", encode_base64(&[b])));
        }
        let ko_a = "안".as_bytes();
        let ko_b = "녕".as_bytes();
        for (bytes, rank) in [
            (b"he".as_slice(), 256u32),
            (b"ll".as_slice(), 257),
            (b"hell".as_slice(), 258),
            (b"hello".as_slice(), 259),
            (&ko_a[0..2], 260),
            (ko_a, 261),
            (&ko_b[0..2], 262),
            (ko_b, 263),
            ("안녕".as_bytes(), 264),
        ] {
            lines.push_str(&format!("{} {rank}\n", encode_base64(bytes)));
        }
        let codec = TableBpeCodec::from_tiktoken_lines(&lines, vec![("<|eot_id|>".to_owned(), 1000)])
            .expect("parse tiktoken");
        let tok = UniversalTokenizer::TableBpe(codec);
        let ids = tok.encode("hello 안녕<|eot_id|>");
        assert!(ids.contains(&259) && ids.contains(&264) && *ids.last().unwrap() == 1000);
        assert_eq!(tok.decode(&ids).expect("decode"), "hello 안녕");
        assert_eq!(tok.decode_with_specials(&ids, false).expect("with specials"), "hello 안녕<|eot_id|>");

        let json = r#"{"model":{"type":"Unigram","unk_id":0,"vocab":[["<unk>",0.0],["\u2581hi",-1.0],["<0x21>",-10.0]]}}"#;
        let auto = UniversalTokenizer::from_tokenizer_json(json).expect("auto unigram");
        assert_eq!(auto.kind(), UniversalTokenizerKind::SentencePieceUnigram);
        assert_eq!(auto.decode(&auto.encode("hi!")).expect("dec"), "hi!");
    }
}
