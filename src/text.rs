//! Turning generated token ids into text deltas, split into reasoning, answer and tool
//! calls.

use std::sync::Arc;

use serde_json::Value;

use crate::models::{ChatTokenizer, ToolCall, ToolFormat};

#[cfg(test)]
mod tests;

/// A new piece of the answer.
#[derive(Debug, Clone, PartialEq)]
pub enum Delta {
    /// More of the model's reasoning (inside `<think>`).
    Reasoning(String),
    /// More of the answer.
    Content(String),
    /// A whole tool call.
    ToolCall(ToolCall),
}

/// The part of the answer that tokens belong to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Part {
    /// The model's reasoning.
    Reasoning,
    /// The answer.
    Content,
    /// A tool call, kept back until it is complete.
    ToolCall,
}

/// Incremental decoder: buffers bytes until they form whole UTF-8 characters, or a whole
/// tool call, and switches parts at the model's control tokens.
pub struct TextStream {
    /// The tokenizer.
    tokenizer: Arc<dyn ChatTokenizer>,
    /// The tools the model may call; without any, calls are ordinary text.
    tools: Vec<Value>,
    /// Bytes not yet emitted.
    pending: Vec<u8>,
    /// Current part.
    part: Part,
}

impl TextStream {
    /// Starts a stream; `in_reasoning` when the prompt opened a reasoning block.
    pub fn new(tokenizer: Arc<dyn ChatTokenizer>, in_reasoning: bool, tools: Vec<Value>) -> Self {
        Self {
            tokenizer,
            tools,
            pending: Vec::new(),
            part: if in_reasoning {
                Part::Reasoning
            } else {
                Part::Content
            },
        }
    }

    /// How calls are written, if the model may call tools.
    fn format(&self) -> Option<&dyn ToolFormat> {
        self.tokenizer
            .tool_format()
            .filter(|_| !self.tools.is_empty())
    }

    /// Feeds one token; returns what it completes, if anything.
    pub fn push(&mut self, id: u32) -> Option<Delta> {
        let next = match self.part {
            Part::Reasoning if Some(id) == self.tokenizer.reasoning_end() => Some(Part::Content),
            Part::Content if self.format().is_some_and(|f| f.start() == id) => Some(Part::ToolCall),
            Part::ToolCall if self.format().is_some_and(|f| f.end() == id) => Some(Part::Content),
            _ => None,
        };
        if let Some(next) = next {
            let delta = match self.part {
                Part::ToolCall => self.call(Some(id)),
                _ => self.flush(),
            };
            self.part = next;
            return delta;
        }
        self.pending
            .extend_from_slice(self.tokenizer.token_bytes(id));
        if self.part == Part::ToolCall {
            return None;
        }
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(_) => self.pending.len(),
            // A character cut at the end: emit what precedes it.
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            // Invalid bytes: emit them lossily.
            Err(_) => self.pending.len(),
        };
        if valid == 0 {
            return None;
        }
        let rest = self.pending.split_off(valid);
        let bytes = std::mem::replace(&mut self.pending, rest);
        Some(self.text(&bytes))
    }

    /// Emits what is buffered (at the end of generation). A tool call cut off by the end
    /// is emitted as text.
    pub fn flush(&mut self) -> Option<Delta> {
        if self.part == Part::ToolCall {
            return self.call(None);
        }
        if self.pending.is_empty() {
            return None;
        }
        let bytes = std::mem::take(&mut self.pending);
        Some(self.text(&bytes))
    }

    /// The buffered tool call, closed by the token `end`. If it can't be read, its whole
    /// text becomes part of the answer, so that nothing gets lost.
    fn call(&mut self, end: Option<u32>) -> Option<Delta> {
        let body = std::mem::take(&mut self.pending);
        let format = self.format()?;
        let call = end.and_then(|_| format.parse(&String::from_utf8_lossy(&body), &self.tools));
        Some(call.map_or_else(
            || {
                let mut text = self.tokenizer.token_bytes(format.start()).to_vec();
                text.extend(body);
                text.extend(end.map_or(&[][..], |id| self.tokenizer.token_bytes(id)));
                Delta::Content(String::from_utf8_lossy(&text).into_owned())
            },
            Delta::ToolCall,
        ))
    }

    /// `bytes` as text of the current part.
    fn text(&self, bytes: &[u8]) -> Delta {
        let text = String::from_utf8_lossy(bytes).into_owned();
        match self.part {
            Part::Reasoning => Delta::Reasoning(text),
            Part::Content | Part::ToolCall => Delta::Content(text),
        }
    }
}
