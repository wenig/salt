//! The Qwen4 tokenizer: tiktoken BPE ranks plus reserved special tokens.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use base64::Engine as _;
use serde_json::Value;
use tiktoken_rs::CoreBPE;

use super::chat::{self, Segment};
use super::tools::Qwen4Tools;
use crate::error::{Error, Result};
use crate::models::{ChatMessage, ChatOptions, ChatTokenizer, Prompt, ToolFormat};

/// Pre-tokenizer pattern of `tokenization_qwen4.py`.
const PATTERN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// Special token ids that follow the base vocabulary.
const RESERVED_SPECIALS: u32 = 276;

/// Qwen4's tokenizer and chat protocol.
pub struct Qwen4Tokenizer {
    /// The BPE encoder.
    bpe: CoreBPE,
    /// Bytes of every token, by id.
    bytes: Vec<Vec<u8>>,
    /// `<|im_end|>` and `<|endoftext|>`.
    stop: Vec<u32>,
    /// `</think>`.
    think_end: u32,
    /// The first control token; all ids from here on are control tokens.
    first_special: u32,
    /// How tool calls are written.
    tools: Qwen4Tools,
}

impl Qwen4Tokenizer {
    /// Reads `tiktoken.model` and `tokenizer_config.json` from `dir`.
    pub fn load(dir: &Path) -> Result<Self> {
        let ranks = parse_ranks(&std::fs::read_to_string(dir.join("tiktoken.model"))?)?;
        let config: Value =
            serde_json::from_slice(&std::fs::read(dir.join("tokenizer_config.json"))?)?;
        let mut named = HashMap::new();
        if let Some(added) = config
            .get("added_tokens_decoder")
            .and_then(Value::as_object)
        {
            for (id, token) in added {
                let id: u32 = id
                    .parse()
                    .map_err(|_| Error::Tokenizer(format!("bad special id {id}")))?;
                if let Some(content) = token.get("content").and_then(Value::as_str) {
                    named.insert(id, content.to_owned());
                }
            }
        }
        Self::from_parts(ranks, &named)
    }

    /// Builds the tokenizer from BPE ranks and the names of known special tokens.
    pub fn from_parts(ranks: HashMap<Vec<u8>, u32>, named: &HashMap<u32, String>) -> Result<Self> {
        let first_special = u32::try_from(ranks.len())
            .map_err(|_| Error::Tokenizer("vocabulary too large".into()))?;
        let total = first_special + RESERVED_SPECIALS;
        let specials: HashMap<String, u32> = (first_special..total)
            .map(|id| {
                (
                    named
                        .get(&id)
                        .cloned()
                        .unwrap_or_else(|| format!("<|reserved_token_{id}|>")),
                    id,
                )
            })
            .collect();
        let mut bytes = vec![Vec::new(); total as usize];
        for (token, &id) in &ranks {
            let slot = bytes
                .get_mut(id as usize)
                .ok_or_else(|| Error::Tokenizer(format!("rank {id} past the vocabulary")))?;
            *slot = token.clone();
        }
        for (token, &id) in &specials {
            bytes[id as usize] = token.as_bytes().to_vec();
        }
        let id_of = |s: &str| {
            specials
                .get(s)
                .copied()
                .ok_or_else(|| Error::Tokenizer(format!("no {s} token")))
        };
        let stop = vec![id_of(chat::IM_END)?, id_of("<|endoftext|>")?];
        let think_end = id_of(chat::THINK_C)?;
        let tools = Qwen4Tools {
            start: id_of(chat::TOOL_CALL_O)?,
            end: id_of(chat::TOOL_CALL_C)?,
        };
        let bpe = CoreBPE::new(
            ranks.into_iter().collect(),
            specials.into_iter().collect(),
            PATTERN,
        )
        .map_err(|e| Error::Tokenizer(e.to_string()))?;
        Ok(Self {
            bpe,
            bytes,
            stop,
            think_end,
            first_special,
            tools,
        })
    }

    /// Encodes one segment; scaffolding segments may contain special tokens.
    fn encode_segment(&self, segment: &Segment) -> Vec<u32> {
        if segment.special {
            self.bpe.encode_with_special_tokens(&segment.text)
        } else {
            self.bpe.encode_ordinary(&segment.text)
        }
    }

    /// Encodes a rendered segment list.
    pub fn encode_segments(&self, segments: &[Segment]) -> Vec<u32> {
        segments
            .iter()
            .flat_map(|s| self.encode_segment(s))
            .collect()
    }
}

impl ChatTokenizer for Qwen4Tokenizer {
    fn token_bytes(&self, id: u32) -> &[u8] {
        self.bytes.get(id as usize).map_or(&[], Vec::as_slice)
    }

    fn render_chat(&self, messages: &[ChatMessage], options: &ChatOptions) -> Result<Prompt> {
        let rendered = chat::render(messages, options)?;
        Ok(Prompt {
            tokens: self.encode_segments(&rendered.segments),
            starts_in_reasoning: rendered.starts_in_reasoning,
        })
    }

    fn stop_tokens(&self) -> &[u32] {
        &self.stop
    }

    fn reasoning_end(&self) -> Option<u32> {
        Some(self.think_end)
    }

    fn vocab_size(&self) -> usize {
        self.bytes.len()
    }

    fn is_special(&self, id: u32) -> bool {
        id >= self.first_special
    }

    fn tool_format(&self) -> Option<&dyn ToolFormat> {
        Some(&self.tools)
    }
}

/// Parses a tiktoken ranks file: one `base64(token) rank` pair per line.
pub fn parse_ranks(text: &str) -> Result<HashMap<Vec<u8>, u32>> {
    let engine = base64::engine::general_purpose::STANDARD;
    let mut ranks = HashMap::new();
    let mut seen = HashSet::new();
    for (n, line) in text
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
    {
        let mut parts = line.split_whitespace();
        let (Some(token), Some(rank)) = (parts.next(), parts.next()) else {
            return Err(Error::Tokenizer(format!(
                "tiktoken line {}: {line:?}",
                n + 1
            )));
        };
        let token = engine
            .decode(token)
            .map_err(|e| Error::Tokenizer(format!("tiktoken line {}: {e}", n + 1)))?;
        let rank: u32 = rank
            .parse()
            .map_err(|_| Error::Tokenizer(format!("tiktoken line {}", n + 1)))?;
        if !seen.insert(rank) {
            return Err(Error::Tokenizer(format!("duplicate rank {rank}")));
        }
        ranks.insert(token, rank);
    }
    Ok(ranks)
}
