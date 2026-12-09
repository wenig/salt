//! Grammars that answers must follow: JSON schemas and forced or strict tool calls.
//!
//! Before each token is sampled, the tokens that would break the grammar are ruled out.

#[cfg(test)]
mod tests;

use std::sync::Arc;

use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::{ApproximateTokEnv, SimpleVob, TokEnv, TokRxInfo, TokTrie};
use llguidance::{Matcher, ParserFactory};
use serde_json::{Value, json};
use tracing::warn;

use crate::error::{Error, Result};
use crate::models::ChatTokenizer;

/// Whitespace allowed between two parts of a JSON value. Bounded, or a model could go on
/// with blanks forever.
const WHITESPACE: &str = r"[ \t\r\n]{1,100}";

/// The tool calls an answer may hold.
#[derive(Debug, Clone)]
pub struct CallRules {
    /// Lark rules of one call, the first of which is named `call`.
    pub rules: String,
    /// Whether the answer must be a call.
    pub required: bool,
    /// Whether it may hold more than one.
    pub parallel: bool,
}

/// What an answer must look like.
#[derive(Debug, Clone, Default)]
pub struct Shape {
    /// The token that ends the reasoning before the answer, if there is reasoning.
    pub reasoning_end: Option<u32>,
    /// The JSON schema of the answer, as [`json_rule`] takes it; `None` for free text.
    pub json: Option<String>,
    /// The tool calls it may hold, if any.
    pub calls: Option<CallRules>,
}

impl Shape {
    /// The shape as a Lark grammar.
    fn lark(&self) -> String {
        let body = match (&self.json, &self.calls) {
            (_, Some(calls)) if calls.required => "calls",
            (Some(_), Some(_)) => "json | calls",
            (Some(_), None) => "json",
            (None, Some(_)) => "TEXT calls?",
            (None, None) => "TEXT",
        };
        let reasoning = match self.reasoning_end {
            Some(end) => format!("TEXT <[{end}]> "),
            None => String::new(),
        };
        let mut lark = format!("start: {reasoning}body\nbody: {body}\nTEXT: /(.|\\n)*/\n");
        if let Some(json) = &self.json {
            lark.push_str(&format!("json: {json}\n"));
        }
        if let Some(calls) = &self.calls {
            lark.push_str(if calls.parallel {
                "calls: call (\"\\n\"? call)*\n"
            } else {
                "calls: call\n"
            });
            lark.push_str(&calls.rules);
        }
        lark
    }
}

/// The Lark expression for JSON that follows `schema`.
///
/// If `strict`, a schema with keywords that can't be enforced is an error later on;
/// otherwise those keywords are ignored.
pub fn json_rule(schema: &Value, strict: bool) -> Result<String> {
    let mut schema = match schema {
        Value::Object(_) => schema.clone(),
        // `true` accepts anything, like the empty schema.
        Value::Bool(true) => json!({}),
        other => {
            return Err(Error::InvalidRequest(format!(
                "a JSON schema must be an object, not {other}"
            )));
        }
    };
    schema["x-guidance"] = json!({"lenient": !strict, "whitespace_pattern": WHITESPACE});
    Ok(format!("%json {schema}"))
}

/// Compiles grammars for the vocabulary of one model.
pub struct Grammars {
    /// The compiler, which holds the vocabulary.
    factory: ParserFactory,
}

impl Grammars {
    /// Prepares the vocabulary of `tokenizer`.
    pub fn new(tokenizer: &dyn ChatTokenizer) -> Result<Self> {
        let size = u32::try_from(tokenizer.vocab_size())
            .map_err(|_| Error::Tokenizer("vocabulary too large".into()))?;
        let &[end, ..] = tokenizer.stop_tokens() else {
            return Err(Error::Tokenizer("no token ends a turn".into()));
        };
        let words: Vec<Vec<u8>> = (0..size)
            .map(|id| {
                let bytes = tokenizer.token_bytes(id);
                if tokenizer.is_special(id) {
                    // Keeps control tokens apart from text that looks like them.
                    [&[TokTrie::SPECIAL_TOKEN_MARKER], bytes].concat()
                } else {
                    bytes.to_vec()
                }
            })
            .collect();
        let trie = TokTrie::from(&TokRxInfo::new(size, end), &words);
        let env: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
        let mut factory =
            ParserFactory::new_simple(&env).map_err(|e| Error::Tokenizer(e.to_string()))?;
        factory.quiet();
        factory.limits_mut().verbose_errors = false;
        Ok(Self { factory })
    }

    /// Compiles `shape` for one answer.
    pub fn constraint(&self, shape: &Shape) -> Result<Constraint> {
        let parser = self
            .factory
            .create_parser(TopLevelGrammar::from_lark(shape.lark()));
        let mut matcher = Matcher::new(parser);
        if let Some(e) = matcher.get_error() {
            // The rest shows our grammar, which means nothing to the client.
            let line = e.lines().next().unwrap_or_default();
            let reason = line.split_once("JSON schema: ").map_or(line, |(_, r)| r);
            return Err(Error::InvalidRequest(format!(
                "the JSON schema or tools can't be enforced: {reason}"
            )));
        }
        for warning in matcher.grammar_warnings() {
            warn!(warning, "part of a JSON schema is not enforced");
        }
        Ok(Constraint {
            matcher,
            vocab: self.factory.tok_env().tok_trie().vocab_size(),
        })
    }
}

/// The grammar of one answer and how far the answer has come.
pub struct Constraint {
    /// The state of the grammar.
    matcher: Matcher,
    /// Size of the vocabulary.
    vocab: usize,
}

impl Constraint {
    /// Which tokens may come next, by id. Once the answer is complete, only its end.
    pub fn allowed(&mut self) -> Result<Vec<bool>> {
        let set = self.matcher.compute_mask_or_eos().map_err(failed)?;
        Ok(self.by_id(&set))
    }

    /// Which tokens may come after `token`; `None` if `token` itself may not come next.
    pub fn allowed_after(&mut self, token: u32) -> Result<Option<Vec<bool>>> {
        if self.matcher.is_stopped()
            || self.matcher.try_consume_tokens(&[token]).map_err(failed)? == 0
        {
            return Ok(None);
        }
        let allowed = self.allowed()?;
        self.matcher.rollback(1).map_err(failed)?;
        Ok(Some(allowed))
    }

    /// Moves on by `token`, which must be allowed.
    pub fn accept(&mut self, token: u32) -> Result<()> {
        if self.matcher.is_stopped() {
            // Complete: this is the token that ends the turn.
            return Ok(());
        }
        self.matcher.consume_token(token).map_err(failed)
    }

    /// A token set as one flag per token.
    fn by_id(&self, set: &SimpleVob) -> Vec<bool> {
        let mut allowed = vec![false; self.vocab];
        set.iter_set_entries(|id| {
            if let Some(flag) = allowed.get_mut(id) {
                *flag = true;
            }
        });
        allowed
    }
}

/// An error of the grammar while generating.
fn failed(e: impl std::fmt::Display) -> Error {
    Error::Grammar(e.to_string())
}
