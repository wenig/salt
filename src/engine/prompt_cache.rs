//! Reuse of model state between requests that start with the same tokens.
//!
//! Recurrent layers cannot be cut back to an earlier position, so the cache holds whole
//! snapshots, each usable only by prompts that start with all of its tokens.

use crate::models::Snapshot;

/// Prefixes shorter than this are not worth a snapshot.
pub const MIN_TOKENS: usize = 64;

/// The model state after some tokens.
struct Entry {
    /// The tokens fed.
    tokens: Vec<u32>,
    /// The state after them.
    snapshot: Snapshot,
}

/// Snapshots within a memory budget, least recently used first.
pub struct PromptCache {
    /// The snapshots.
    entries: Vec<Entry>,
    /// Most bytes to hold.
    budget: usize,
}

/// Length of the common prefix of `a` and `b`.
fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl PromptCache {
    /// An empty cache that holds at most `budget` bytes; 0 turns it off.
    pub fn new(budget: usize) -> Self {
        Self {
            entries: Vec::new(),
            budget,
        }
    }

    /// The longest snapshot whose tokens all start `prompt`, with its length. Marks it as
    /// used.
    pub fn find(&mut self, prompt: &[u32]) -> Option<(&Snapshot, usize)> {
        let best = (0..self.entries.len())
            .filter(|&i| prompt.starts_with(&self.entries[i].tokens))
            .max_by_key(|&i| self.entries[i].tokens.len())?;
        let entry = self.entries.remove(best);
        self.entries.push(entry);
        self.entries.last().map(|e| (&e.snapshot, e.tokens.len()))
    }

    /// How many tokens `prompt` shares with the closest snapshot, usable or not. Prompts
    /// that split there are likely to come again (one system prompt, many chats).
    pub fn shared_prefix(&self, prompt: &[u32]) -> usize {
        self.entries
            .iter()
            .map(|e| common_prefix(&e.tokens, prompt))
            .max()
            .unwrap_or(0)
    }

    /// Whether a snapshot after `tokens` would be new and long enough to be useful.
    pub fn wants(&self, tokens: &[u32]) -> bool {
        self.budget > 0
            && tokens.len() >= MIN_TOKENS
            && self.entries.iter().all(|e| e.tokens != tokens)
    }

    /// Adds the state after `tokens` and drops the least recently used snapshots that no
    /// longer fit.
    pub fn insert(&mut self, tokens: &[u32], snapshot: Snapshot) {
        if snapshot.bytes > self.budget {
            return;
        }
        self.entries.push(Entry {
            tokens: tokens.to_vec(),
            snapshot,
        });
        while self.bytes() > self.budget {
            self.entries.remove(0);
        }
    }

    /// Bytes held.
    pub fn bytes(&self) -> usize {
        self.entries.iter().map(|e| e.snapshot.bytes).sum()
    }
}
