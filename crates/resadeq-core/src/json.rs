//! Minimal, zero-dependency JSON parser and formatter for CLI scenario configuration and output.

use crate::error::{ResadeqError, ResadeqResult};
use std::collections::BTreeMap;

/// Parsed JSON value tree.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON number stored as `f64`.
    Number(f64),
    /// JSON string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// JSON object with deterministic sorted keys.
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    /// Parses a JSON document string.
    pub fn parse(input: &str) -> ResadeqResult<Self> {
        let mut p = Parser {
            bytes: input.as_bytes(),
            pos: 0,
            depth: 0,
        };
        let val = p.parse_value()?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(ResadeqError::IoError(format!(
                "trailing JSON characters at byte {}",
                p.pos
            )));
        }
        Ok(val)
    }

    /// Returns object field if `self` is `Object`.
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            Self::Object(map) => map.get(key),
            _ => None,
        }
    }

    /// Extracts `f64` value.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(x) => Some(*x),
            _ => None,
        }
    }

    /// Extracts `usize` value if non-negative integer-like number.
    pub fn as_usize(&self) -> Option<usize> {
        match self {
            Self::Number(x)
                if *x >= 0.0
                    && x.fract() == 0.
                    && *x <= 9_007_199_254_740_991.
                    && *x <= usize::MAX as f64 =>
            {
                Some(*x as usize)
            }
            _ => None,
        }
    }

    /// Extracts `bool` value.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Extracts `&str` value.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Extracts slice of `JsonValue`.
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }

    /// Parses a `Vec<f64>` from an array field.
    pub fn as_f64_vec(&self, field_name: &str) -> ResadeqResult<Vec<f64>> {
        let arr = self.as_array().ok_or_else(|| {
            ResadeqError::InvalidInput(format!("expected array for '{field_name}'"))
        })?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let v = item.as_f64().ok_or_else(|| {
                ResadeqError::InvalidInput(format!("expected number in '{field_name}'"))
            })?;
            out.push(v);
        }
        Ok(out)
    }

    /// Parses a `Vec<usize>` from an array field.
    pub fn as_usize_vec(&self, field_name: &str) -> ResadeqResult<Vec<usize>> {
        let arr = self.as_array().ok_or_else(|| {
            ResadeqError::InvalidInput(format!("expected array for '{field_name}'"))
        })?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let v = item.as_usize().ok_or_else(|| {
                ResadeqError::InvalidInput(format!(
                    "expected non-negative integer in '{field_name}'"
                ))
            })?;
            out.push(v);
        }
        Ok(out)
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> ResadeqResult<JsonValue> {
        let ch = self
            .peek()
            .ok_or_else(|| ResadeqError::IoError("unexpected end of JSON".to_string()))?;
        match ch {
            b'n' => {
                self.expect_bytes(b"null")?;
                Ok(JsonValue::Null)
            }
            b't' => {
                self.expect_bytes(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            b'f' => {
                self.expect_bytes(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            b'"' => Ok(JsonValue::String(self.parse_string()?)),
            b'[' | b'{' => {
                if self.depth >= 128 {
                    return Err(ResadeqError::IoError("excessive JSON nesting".into()));
                }
                self.depth += 1;
                let result = if ch == b'[' {
                    self.parse_array()
                } else {
                    self.parse_object()
                };
                self.depth -= 1;
                result
            }
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(ResadeqError::IoError(format!(
                "unexpected JSON token '{}' at {}",
                ch as char, self.pos
            ))),
        }
    }

    fn expect_bytes(&mut self, lit: &[u8]) -> ResadeqResult<()> {
        if self.bytes.len() - self.pos < lit.len()
            || &self.bytes[self.pos..self.pos + lit.len()] != lit
        {
            return Err(ResadeqError::IoError(format!(
                "invalid JSON literal at byte {}",
                self.pos
            )));
        }
        self.pos += lit.len();
        Ok(())
    }

    fn parse_string(&mut self) -> ResadeqResult<String> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(ResadeqError::IoError("expected '\"'".to_string()));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                if self.pos >= self.bytes.len() {
                    return Err(ResadeqError::IoError("unterminated escape".to_string()));
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\u{8}'),
                    b'f' => out.push('\u{c}'),
                    b'u' => {
                        let first = self.code_unit()?;
                        let mut code = u32::from(first);
                        if (0xd800..=0xdbff).contains(&first) {
                            self.expect_bytes(b"\\u")?;
                            let low = self.code_unit()?;
                            if !(0xdc00..=0xdfff).contains(&low) {
                                return Err(ResadeqError::IoError("invalid surrogate pair".into()));
                            }
                            code = 0x10000 + ((code - 0xd800) << 10) + u32::from(low - 0xdc00);
                        }
                        out.push(char::from_u32(code).ok_or_else(|| {
                            ResadeqError::IoError("invalid Unicode escape".into())
                        })?);
                    }
                    _ => return Err(ResadeqError::IoError("invalid escape".into())),
                }
            } else {
                if b < 32 {
                    return Err(ResadeqError::IoError(
                        "control character in JSON string".into(),
                    ));
                }
                if b.is_ascii() {
                    out.push(b as char);
                } else {
                    let start = self.pos - 1;
                    while self.pos < self.bytes.len() && self.bytes[self.pos] & 0xc0 == 0x80 {
                        self.pos += 1;
                    }
                    out.push_str(
                        std::str::from_utf8(&self.bytes[start..self.pos])
                            .map_err(|_| ResadeqError::IoError("invalid UTF-8".into()))?,
                    );
                }
            }
        }
        Err(ResadeqError::IoError(
            "unterminated JSON string".to_string(),
        ))
    }

    fn code_unit(&mut self) -> ResadeqResult<u16> {
        let val = self
            .bytes
            .get(self.pos..self.pos + 4)
            .and_then(|b| std::str::from_utf8(b).ok())
            .and_then(|s| u16::from_str_radix(s, 16).ok())
            .ok_or_else(|| ResadeqError::IoError("invalid Unicode escape".into()))?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_number(&mut self) -> ResadeqResult<JsonValue> {
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if matches!(b, b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| ResadeqError::IoError("invalid UTF-8 in number".to_string()))?;
        let mantissa = s
            .trim_start_matches('-')
            .split(['e', 'E'])
            .next()
            .unwrap_or_default();
        if mantissa.ends_with('.')
            || (mantissa.starts_with('0')
                && mantissa.as_bytes().get(1).is_some_and(u8::is_ascii_digit))
        {
            return Err(ResadeqError::IoError("invalid JSON number".into()));
        }
        let val: f64 = s
            .parse()
            .map_err(|_| ResadeqError::IoError(format!("invalid JSON number '{s}'")))?;
        if !val.is_finite() {
            return Err(ResadeqError::IoError(format!(
                "non-finite JSON number '{s}'"
            )));
        }
        Ok(JsonValue::Number(val))
    }

    fn parse_array(&mut self) -> ResadeqResult<JsonValue> {
        self.pos += 1;
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => {
                    return Err(ResadeqError::IoError(format!(
                        "expected ',' or ']' at byte {}",
                        self.pos
                    )))
                }
            }
        }
    }

    fn parse_object(&mut self) -> ResadeqResult<JsonValue> {
        self.pos += 1;
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            if self.peek() != Some(b':') {
                return Err(ResadeqError::IoError(format!(
                    "expected ':' after key '{key}'"
                )));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            if map.insert(key, val).is_some() {
                return Err(ResadeqError::IoError("duplicate JSON field".into()));
            }
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => {
                    return Err(ResadeqError::IoError(format!(
                        "expected ',' or '}}' at byte {}",
                        self.pos
                    )))
                }
            }
        }
    }
}

/// Formats a `f64` cleanly for JSON output (never NaN/Inf).
pub fn fmt_f64(v: f64) -> String {
    if !v.is_finite() {
        "null".to_string()
    } else {
        format!("{v:?}")
    }
}

/// Escapes a string as a JSON string literal.
pub fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(ch),
        }
    }
    out.push('"');
    out
}
