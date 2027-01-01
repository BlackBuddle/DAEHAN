// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Required Notice: Copyright (c) 2026 BlackBuddle (https://github.com/BlackBuddle/DAEHAN)
//! Pure byte-level GBNF grammar parser & compiler (`M25`, `#![forbid(unsafe_code)]`, `0` OS/FS/net).
//!
//! Supports literals (`\"`, `\\`, `\n`, `\r`, `\t`, `\xHH`), byte classes `[...]`/`[^...]`,
//! rule references, grouping `(...)`, quantifiers `? * +` (desugared right-recursively for
//! `O(1)` tail-call PDA depth), alternation `|`, `#` comments, and required root rule `root`.

use core::fmt;
use std::collections::BTreeMap;

/// Maximum compiled grammar rules (including desugared group/quantifier helpers).
pub const GR_MAX_RULES: usize = 1024;
/// Maximum parenthesized group nesting depth during GBNF parsing.
pub const GR_MAX_PARSE_GROUP_DEPTH: usize = 64;

/// 256-bit byte acceptance bitmap (`0x00..=0xFF`) for `O(1)` byte-level PDA transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ByteSet {
    bits: [u64; 4],
}

impl ByteSet {
    #[must_use]
    pub const fn empty() -> Self {
        Self { bits: [0; 4] }
    }

    #[must_use]
    pub const fn full() -> Self {
        Self {
            bits: [u64::MAX; 4],
        }
    }

    #[must_use]
    pub const fn single(b: u8) -> Self {
        let mut s = Self::empty();
        s.bits[(b >> 6) as usize] = 1u64 << (b & 63);
        s
    }

    #[inline]
    pub fn insert(&mut self, b: u8) {
        self.bits[(b >> 6) as usize] |= 1u64 << (b & 63);
    }

    pub fn insert_range(&mut self, lo: u8, hi: u8) {
        if lo > hi {
            return;
        }
        for b in lo..=hi {
            self.insert(b);
        }
    }

    #[inline]
    #[must_use]
    pub const fn contains(&self, b: u8) -> bool {
        (self.bits[(b >> 6) as usize] & (1u64 << (b & 63))) != 0
    }

    #[inline]
    pub fn union_with(&mut self, other: &Self) {
        for i in 0..4 {
            self.bits[i] |= other.bits[i];
        }
    }

    #[must_use]
    pub const fn inverted(self) -> Self {
        Self {
            bits: [
                !self.bits[0],
                !self.bits[1],
                !self.bits[2],
                !self.bits[3],
            ],
        }
    }

    #[must_use]
    pub const fn count(&self) -> u32 {
        self.bits[0].count_ones()
            + self.bits[1].count_ones()
            + self.bits[2].count_ones()
            + self.bits[3].count_ones()
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        (self.bits[0] | self.bits[1] | self.bits[2] | self.bits[3]) == 0
    }

    /// Return `Some(b)` iff exactly one byte is legal in this set.
    #[must_use]
    pub const fn single_byte(&self) -> Option<u8> {
        if self.count() != 1 {
            return None;
        }
        let mut w = 0usize;
        while w < 4 {
            if self.bits[w] != 0 {
                return Some(((w as u32) * 64 + self.bits[w].trailing_zeros()) as u8);
            }
            w += 1;
        }
        None
    }
}

/// Fail-closed GBNF compilation error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GbnfError {
    ParseError { pos: usize, msg: String },
    TooManyRules { limit: usize },
    MissingRootRule,
    UndefinedRule(String),
    DuplicateRule(String),
    ExcessiveNesting { limit: usize },
}

impl fmt::Display for GbnfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ParseError { pos, msg } => write!(f, "GBNF parse error at byte {pos}: {msg}"),
            Self::TooManyRules { limit } => write!(f, "GBNF rule count exceeds limit ({limit})"),
            Self::MissingRootRule => write!(f, "GBNF grammar missing required 'root' rule"),
            Self::UndefinedRule(name) => write!(f, "GBNF references undefined rule '{name}'"),
            Self::DuplicateRule(name) => write!(f, "GBNF defines duplicate rule '{name}'"),
            Self::ExcessiveNesting { limit } => {
                write!(f, "GBNF group nesting exceeds limit ({limit})")
            }
        }
    }
}

impl std::error::Error for GbnfError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Elem {
    Byte(ByteSet),
    RuleRef(u16),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CompiledRule {
    pub(crate) alts: Vec<Vec<Elem>>,
}

/// Compiled byte-level GBNF grammar ready for bounded `GbnfPdaState` execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GbnfGrammar {
    pub(crate) rules: Vec<CompiledRule>,
    pub(crate) root_id: u16,
}

impl GbnfGrammar {
    /// Parse and compile a GBNF source string (must define a `root` rule, `<= GR_MAX_RULES`).
    pub fn parse(src: &str) -> Result<Self, GbnfError> {
        let mut parser = GbnfParser::new(src);
        parser.parse_grammar()
    }

    #[inline]
    #[must_use]
    pub fn rule_count(&self) -> usize {
        self.rules.len()
    }

    #[inline]
    #[must_use]
    pub const fn root_id(&self) -> u16 {
        self.root_id
    }
}

struct GbnfParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    name_to_id: BTreeMap<String, u16>,
    defined: Vec<bool>,
    rules: Vec<CompiledRule>,
    group_depth: usize,
}

impl<'a> GbnfParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
            name_to_id: BTreeMap::new(),
            defined: Vec::new(),
            rules: Vec::new(),
            group_depth: 0,
        }
    }

    fn err(&self, msg: impl Into<String>) -> GbnfError {
        GbnfError::ParseError {
            pos: self.pos,
            msg: msg.into(),
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_inline_ws(&mut self) {
        while let Some(b) = self.peek() {
            match b {
                b' ' | b'\t' | b'\r' => self.pos += 1,
                b'#' => {
                    while let Some(c) = self.peek() {
                        if c == b'\n' {
                            break;
                        }
                        self.pos += 1;
                    }
                }
                _ => break,
            }
        }
    }

    fn skip_ws_and_newlines(&mut self) {
        while let Some(b) = self.peek() {
            match b {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                b'#' => {
                    while let Some(c) = self.peek() {
                        self.pos += 1;
                        if c == b'\n' {
                            break;
                        }
                    }
                }
                _ => break,
            }
        }
    }

    fn intern_rule(&mut self, name: &str) -> Result<u16, GbnfError> {
        if let Some(&id) = self.name_to_id.get(name) {
            return Ok(id);
        }
        if self.rules.len() >= GR_MAX_RULES {
            return Err(GbnfError::TooManyRules {
                limit: GR_MAX_RULES,
            });
        }
        let id = self.rules.len() as u16;
        self.name_to_id.insert(name.to_owned(), id);
        self.defined.push(false);
        self.rules.push(CompiledRule { alts: Vec::new() });
        Ok(id)
    }

    fn alloc_anon_rule(&mut self, alts: Vec<Vec<Elem>>) -> Result<u16, GbnfError> {
        if self.rules.len() >= GR_MAX_RULES {
            return Err(GbnfError::TooManyRules {
                limit: GR_MAX_RULES,
            });
        }
        let id = self.rules.len() as u16;
        self.defined.push(true);
        self.rules.push(CompiledRule { alts });
        Ok(id)
    }

    fn parse_ident(&mut self) -> Result<String, GbnfError> {
        let start = self.pos;
        match self.peek() {
            Some(b) if b.is_ascii_alphabetic() || b == b'_' => self.pos += 1,
            _ => return Err(self.err("expected rule identifier")),
        }
        while let Some(b) = self.peek() {
            if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = core::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| self.err("invalid UTF-8 in identifier"))?;
        Ok(s.to_owned())
    }

    fn lookahead_is_rule_def(&self) -> bool {
        let mut p = self.pos;
        while p < self.bytes.len() {
            match self.bytes[p] {
                b' ' | b'\t' | b'\r' | b'\n' => p += 1,
                b'#' => {
                    while p < self.bytes.len() && self.bytes[p] != b'\n' {
                        p += 1;
                    }
                }
                _ => break,
            }
        }
        if p >= self.bytes.len() || !(self.bytes[p].is_ascii_alphabetic() || self.bytes[p] == b'_')
        {
            return false;
        }
        while p < self.bytes.len()
            && (self.bytes[p].is_ascii_alphanumeric()
                || self.bytes[p] == b'_'
                || self.bytes[p] == b'-')
        {
            p += 1;
        }
        while p < self.bytes.len() && matches!(self.bytes[p], b' ' | b'\t' | b'\r') {
            p += 1;
        }
        self.bytes[p..].starts_with(b"::=")
    }

    fn parse_grammar(&mut self) -> Result<GbnfGrammar, GbnfError> {
        loop {
            self.skip_ws_and_newlines();
            if self.pos >= self.bytes.len() {
                break;
            }
            let name = self.parse_ident()?;
            self.skip_inline_ws();
            if !self.bytes[self.pos..].starts_with(b"::=") {
                return Err(self.err("expected '::=' after rule name"));
            }
            self.pos += 3;
            let rule_id = self.intern_rule(&name)?;
            if self.defined[rule_id as usize] {
                return Err(GbnfError::DuplicateRule(name));
            }
            let alts = self.parse_alternation(false)?;
            self.defined[rule_id as usize] = true;
            self.rules[rule_id as usize].alts = alts;
        }

        for (name, &id) in &self.name_to_id {
            if !self.defined[id as usize] {
                return Err(GbnfError::UndefinedRule(name.clone()));
            }
        }
        let Some(&root_id) = self.name_to_id.get("root") else {
            return Err(GbnfError::MissingRootRule);
        };
        Ok(GbnfGrammar {
            rules: core::mem::take(&mut self.rules),
            root_id,
        })
    }

    fn parse_alternation(&mut self, inside_group: bool) -> Result<Vec<Vec<Elem>>, GbnfError> {
        let mut alts = Vec::new();
        loop {
            let seq = self.parse_sequence(inside_group)?;
            alts.push(seq);
            if inside_group {
                self.skip_ws_and_newlines();
            } else {
                self.skip_inline_ws();
                if self.peek() == Some(b'\n') && !self.lookahead_is_rule_def() {
                    let saved = self.pos;
                    self.skip_ws_and_newlines();
                    if self.peek() != Some(b'|') {
                        self.pos = saved;
                    }
                }
            }
            if self.peek() == Some(b'|') {
                self.pos += 1;
                if inside_group {
                    self.skip_ws_and_newlines();
                } else {
                    self.skip_inline_ws();
                }
                continue;
            }
            break;
        }
        Ok(alts)
    }

    fn parse_sequence(&mut self, inside_group: bool) -> Result<Vec<Elem>, GbnfError> {
        let mut seq = Vec::new();
        loop {
            if inside_group {
                self.skip_ws_and_newlines();
            } else {
                self.skip_inline_ws();
            }
            let Some(b) = self.peek() else { break };
            match b {
                b'|' | b')' => break,
                b'\n' if !inside_group => break,
                b'"' => {
                    let lit_elems = self.parse_literal()?;
                    self.apply_quantifier_and_push(&mut seq, lit_elems)?;
                }
                b'[' => {
                    let set = self.parse_byte_class()?;
                    self.apply_quantifier_and_push(&mut seq, vec![Elem::Byte(set)])?;
                }
                b'(' => {
                    self.pos += 1;
                    self.group_depth += 1;
                    if self.group_depth > GR_MAX_PARSE_GROUP_DEPTH {
                        return Err(GbnfError::ExcessiveNesting {
                            limit: GR_MAX_PARSE_GROUP_DEPTH,
                        });
                    }
                    let alts = self.parse_alternation(true)?;
                    self.skip_ws_and_newlines();
                    if self.peek() != Some(b')') {
                        return Err(self.err("unterminated '(' group"));
                    }
                    self.pos += 1;
                    self.group_depth -= 1;
                    let group_id = self.alloc_anon_rule(alts)?;
                    self.apply_quantifier_and_push(&mut seq, vec![Elem::RuleRef(group_id)])?;
                }
                b if b.is_ascii_alphabetic() || b == b'_' => {
                    if !inside_group && self.lookahead_is_rule_def() {
                        break;
                    }
                    let name = self.parse_ident()?;
                    let ref_id = self.intern_rule(&name)?;
                    self.apply_quantifier_and_push(&mut seq, vec![Elem::RuleRef(ref_id)])?;
                }
                _ => return Err(self.err(format!("unexpected byte 0x{b:02x} in rule"))),
            }
        }
        Ok(seq)
    }

    fn apply_quantifier_and_push(
        &mut self,
        seq: &mut Vec<Elem>,
        atom: Vec<Elem>,
    ) -> Result<(), GbnfError> {
        let q = match self.peek() {
            Some(c @ (b'?' | b'*' | b'+')) => {
                self.pos += 1;
                Some(c)
            }
            _ => None,
        };
        match q {
            None => seq.extend(atom),
            Some(b'?') => {
                let id = self.alloc_anon_rule(vec![atom, Vec::new()])?;
                seq.push(Elem::RuleRef(id));
            }
            Some(b'*') => {
                let id = self.alloc_anon_rule(Vec::new())?;
                let mut rec = atom;
                rec.push(Elem::RuleRef(id));
                self.rules[id as usize].alts = vec![rec, Vec::new()];
                seq.push(Elem::RuleRef(id));
            }
            Some(b'+') => {
                let id = self.alloc_anon_rule(Vec::new())?;
                let mut rec = atom.clone();
                rec.push(Elem::RuleRef(id));
                self.rules[id as usize].alts = vec![rec, atom];
                seq.push(Elem::RuleRef(id));
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    fn parse_escape_byte(&mut self) -> Result<u8, GbnfError> {
        let esc = self
            .peek()
            .ok_or_else(|| self.err("truncated escape sequence"))?;
        self.pos += 1;
        match esc {
            b'"' => Ok(b'"'),
            b'\\' => Ok(b'\\'),
            b'n' => Ok(b'\n'),
            b'r' => Ok(b'\r'),
            b't' => Ok(b'\t'),
            b']' => Ok(b']'),
            b'-' => Ok(b'-'),
            b'[' => Ok(b'['),
            b'x' => {
                if self.pos + 2 > self.bytes.len() {
                    return Err(self.err("truncated \\xHH escape"));
                }
                let hex = core::str::from_utf8(&self.bytes[self.pos..self.pos + 2])
                    .map_err(|_| self.err("invalid UTF-8 in \\xHH"))?;
                let val = u8::from_str_radix(hex, 16)
                    .map_err(|_| self.err("invalid hex digits in \\xHH"))?;
                self.pos += 2;
                Ok(val)
            }
            _ => Err(self.err(format!("unsupported escape '\\{}'", esc as char))),
        }
    }

    fn parse_literal(&mut self) -> Result<Vec<Elem>, GbnfError> {
        self.pos += 1; // '"'
        let mut elems = Vec::new();
        while let Some(b) = self.peek() {
            match b {
                b'"' => {
                    self.pos += 1;
                    return Ok(elems);
                }
                b'\\' => {
                    self.pos += 1;
                    let esc = self.parse_escape_byte()?;
                    elems.push(Elem::Byte(ByteSet::single(esc)));
                }
                _ => {
                    self.pos += 1;
                    elems.push(Elem::Byte(ByteSet::single(b)));
                }
            }
        }
        Err(self.err("unterminated string literal"))
    }

    fn parse_class_atom(&mut self) -> Result<u8, GbnfError> {
        let b = self
            .peek()
            .ok_or_else(|| self.err("unterminated byte class"))?;
        if b == b'\\' {
            self.pos += 1;
            self.parse_escape_byte()
        } else {
            self.pos += 1;
            Ok(b)
        }
    }

    fn parse_byte_class(&mut self) -> Result<ByteSet, GbnfError> {
        self.pos += 1; // '['
        let negated = if self.peek() == Some(b'^') {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut set = ByteSet::empty();
        let mut first = true;
        while let Some(b) = self.peek() {
            if b == b']' && !first {
                self.pos += 1;
                return Ok(if negated { set.inverted() } else { set });
            }
            first = false;
            let start_b = self.parse_class_atom()?;
            if self.peek() == Some(b'-') && self.bytes.get(self.pos + 1) != Some(&b']') {
                self.pos += 1;
                let end_b = self.parse_class_atom()?;
                if start_b > end_b {
                    return Err(self.err("reversed byte class range"));
                }
                set.insert_range(start_b, end_b);
            } else {
                set.insert(start_b);
            }
        }
        Err(self.err("unterminated '[' byte class"))
    }
}
