//! Tests of token sampling and the decode loop.

use mlx_rs::Array;
use tokio::sync::mpsc;

use super::prompt_cache::{MIN_TOKENS, PromptCache};
use super::sampler::{SamplingParams, sample};
use super::stats::{Collector, Stats};
use super::{Event, Finish, FinishReason, GenerateRequest, generate};
use crate::error::Result;
use crate::grammar::{Grammars, Shape, json_rule};
use crate::models::qwen4::tests::byte_tokenizer;
use crate::models::{ChatTokenizer, LanguageModel, Snapshot, Speculative};

/// Logits whose maximum is at index 3.
fn logits() -> Array {
    Array::from_slice(&[0.1f32, 1.0, -2.0, 5.0, 4.9, 0.0], &[6])
}

/// Samples once and reads the token.
fn draw(p: SamplingParams) -> u32 {
    let t = sample(&logits(), &p).unwrap();
    t.eval().unwrap();
    t.item_exact::<u32>()
}

#[test]
fn zero_temperature_is_greedy() {
    assert_eq!(
        draw(SamplingParams {
            temperature: 0.0,
            ..Default::default()
        }),
        3
    );
}

#[test]
fn top_k_one_keeps_only_the_best_token() {
    for _ in 0..20 {
        assert_eq!(
            draw(SamplingParams {
                temperature: 2.0,
                top_p: 1.0,
                top_k: 1
            }),
            3
        );
    }
}

#[test]
fn tiny_top_p_keeps_only_the_best_token() {
    for _ in 0..20 {
        assert_eq!(
            draw(SamplingParams {
                temperature: 1.0,
                top_p: 0.01,
                top_k: 0
            }),
            3
        );
    }
}

#[test]
fn top_k_two_stays_in_the_top_two() {
    for _ in 0..50 {
        let t = draw(SamplingParams {
            temperature: 5.0,
            top_p: 1.0,
            top_k: 2,
        });
        assert!(t == 3 || t == 4, "sampled {t}");
    }
}

/// A model that continues any text by counting up from its last token, modulo 10. Its
/// draft head is wrong before every multiple of 3.
struct Counter {
    /// Tokens fed.
    fed: Vec<u32>,
    /// Size of the verify window not settled yet.
    window: usize,
    /// Whether the draft head is loaded.
    drafts: bool,
    /// Tokens computed, rejected drafts included.
    computed: usize,
}

/// Logits `[10]` whose maximum is the token after `token`.
fn count_up(token: u32) -> Vec<f32> {
    let next = (token + 1) % 10;
    (0..10).map(|i| f32::from(u8::from(i == next))).collect()
}

impl LanguageModel for Counter {
    fn reset(&mut self) -> Result<()> {
        self.fed.clear();
        Ok(())
    }

    fn position(&self) -> usize {
        self.fed.len()
    }

    fn snapshot(&self) -> Result<Snapshot> {
        Ok(Snapshot {
            state: Box::new(self.fed.clone()),
            bytes: self.fed.len(),
        })
    }

    fn restore(&mut self, snapshot: &Snapshot) -> Result<()> {
        let fed = snapshot.state.downcast_ref::<Vec<u32>>();
        self.fed = fed.cloned().unwrap_or_default();
        Ok(())
    }

    fn forward(&mut self, tokens: &[u32]) -> Result<Array> {
        self.computed += tokens.len();
        self.fed.extend_from_slice(tokens);
        Ok(Array::from_slice(
            &count_up(tokens[tokens.len() - 1]),
            &[10],
        ))
    }

    fn state_arrays(&self) -> Vec<Array> {
        Vec::new()
    }

    fn speculative(&mut self) -> Option<&mut dyn Speculative> {
        if self.drafts { Some(self) } else { None }
    }
}

impl Speculative for Counter {
    fn draft(&mut self, next: u32) -> Result<Array> {
        let guess = (next + 1) % 10;
        let guess = if guess.is_multiple_of(3) { 7 } else { guess };
        Ok(Array::from_slice(&[guess], &[1]).reshape(&[])?)
    }

    fn verify(&mut self, tokens: &[u32]) -> Result<Array> {
        self.fed.extend_from_slice(tokens);
        self.window = tokens.len();
        let rows: Vec<f32> = tokens.iter().flat_map(|&t| count_up(t)).collect();
        Ok(Array::from_slice(&rows, &[tokens.len() as i32, 10]))
    }

    fn keep(&mut self, n: usize) -> Result<()> {
        self.fed.truncate(self.fed.len() - self.window + n);
        Ok(())
    }
}

/// Generates after the prompt `[0, 1]`; returns the tokens, the outcome and the tokens fed.
fn count(drafts: bool, max_tokens: usize, stop: u32) -> (Vec<u32>, Finish, Vec<u32>) {
    let mut model = Counter {
        fed: Vec::new(),
        window: 0,
        drafts,
        computed: 0,
    };
    let (events, mut received) = mpsc::unbounded_channel();
    let mut job = GenerateRequest {
        prompt: vec![0, 1],
        sampling: SamplingParams {
            temperature: 0.0,
            ..Default::default()
        },
        max_tokens,
        stop_tokens: vec![stop],
        constraint: None,
        events,
    };
    let finish = generate(&mut model, &mut PromptCache::new(0), &mut job)
        .unwrap()
        .unwrap();
    let mut tokens = Vec::new();
    while let Ok(Event::Token(t)) = received.try_recv() {
        tokens.push(t);
    }
    (tokens, finish, model.fed)
}

#[test]
fn drafts_do_not_change_the_output() {
    for max_tokens in 1..15 {
        let (plain, a, _) = count(false, max_tokens, 99);
        let (drafted, b, fed) = count(true, max_tokens, 99);
        assert_eq!(plain, drafted);
        assert_eq!(plain.len(), max_tokens);
        assert_eq!((a.reason, b.reason), (FinishReason::Length, b.reason));
        assert_eq!((a.drafted, a.accepted), (0, 0));
        // Rejected drafts were undone: the model was fed exactly its own text.
        assert!(fed.iter().enumerate().all(|(i, &t)| t == i as u32 % 10));
    }
    let (_, finish, _) = count(true, 14, 99);
    assert!(finish.accepted > 0 && finish.accepted < finish.drafted);
}

#[test]
fn a_stop_token_ends_the_text_inside_an_accepted_pair() {
    for stop in 2..10 {
        let (plain, _, _) = count(false, 50, stop);
        let (drafted, finish, _) = count(true, 50, stop);
        assert_eq!(plain, (2..stop).collect::<Vec<u32>>());
        assert_eq!(plain, drafted);
        assert_eq!(finish.reason, FinishReason::Stop);
    }
}

/// Generates 5 tokens after `prompt`; returns the outcome and the prompt tokens computed.
fn ask(model: &mut Counter, cache: &mut PromptCache, prompt: &[u32]) -> (Finish, usize) {
    let (events, _received) = mpsc::unbounded_channel();
    let mut job = GenerateRequest {
        prompt: prompt.to_vec(),
        sampling: SamplingParams {
            temperature: 0.0,
            ..Default::default()
        },
        max_tokens: 5,
        stop_tokens: vec![],
        constraint: None,
        events,
    };
    model.computed = 0;
    let finish = generate(model, cache, &mut job).unwrap().unwrap();
    // The model always holds the whole prompt, however much of it came from the cache.
    assert!(model.fed.starts_with(prompt));
    // Four more tokens are fed while decoding.
    (finish, model.computed - 4)
}

#[test]
fn prompts_reuse_the_state_of_earlier_ones() {
    let mut model = Counter {
        fed: Vec::new(),
        window: 0,
        drafts: false,
        computed: 0,
    };
    let mut cache = PromptCache::new(1_000_000);
    let system: Vec<u32> = (0..100).map(|i| i % 7).collect();
    let with = |tail: &[u32]| [&system[..], tail].concat();

    let first = with(&[8, 8, 1]);
    let (finish, computed) = ask(&mut model, &mut cache, &first);
    assert_eq!((finish.cached_tokens, computed), (0, 103));
    // The next turn with the answer sent back: all but the last, unfed token is cached.
    let next = [&first[..], &[2, 3, 4, 5, 6, 8, 9]].concat();
    let (finish, computed) = ask(&mut model, &mut cache, &next);
    assert_eq!((finish.cached_tokens, computed), (107, 3));
    // The next turn with another answer: only the first prompt is cached.
    let edited = [&first[..], &[9, 9, 9]].concat();
    let (finish, _) = ask(&mut model, &mut cache, &edited);
    assert_eq!(finish.cached_tokens, 102);
    // Another chat with the same system prompt pays once, the one after does not.
    let (finish, _) = ask(&mut model, &mut cache, &with(&[9, 1]));
    assert_eq!(finish.cached_tokens, 0);
    let (finish, computed) = ask(&mut model, &mut cache, &with(&[0, 0, 1]));
    assert_eq!((finish.cached_tokens, computed), (100, 3));
    // The very same prompt again.
    let (finish, computed) = ask(&mut model, &mut cache, &first);
    assert_eq!((finish.cached_tokens, computed), (102, 1));
}

#[test]
fn the_prompt_cache_stays_in_its_budget() {
    let snapshot = |bytes| Snapshot {
        state: Box::new(()),
        bytes,
    };
    let prompt = |t: u32| vec![t; MIN_TOKENS];
    let mut cache = PromptCache::new(100);
    assert!(!cache.wants(&[1, 2, 3]));
    for t in 0..3 {
        assert!(cache.wants(&prompt(t)));
        cache.insert(&prompt(t), snapshot(40));
        assert!(cache.bytes() <= 100);
    }
    // The oldest went; using 1 makes 2 the next to go.
    assert!(cache.find(&prompt(0)).is_none());
    assert!(cache.find(&prompt(1)).is_some());
    cache.insert(&prompt(3), snapshot(40));
    assert!(cache.find(&prompt(1)).is_some());
    assert!(cache.find(&prompt(2)).is_none());
    // Too large for the whole budget: nothing is dropped for it.
    cache.insert(&prompt(4), snapshot(101));
    assert_eq!(cache.bytes(), 80);
    assert!(!PromptCache::new(0).wants(&prompt(1)));
}

/// A model over the byte tokenizer that wants to write `TEXT` from any position on, and
/// whose draft head guesses the same.
struct Writer {
    /// Tokens fed so far.
    fed: usize,
    /// Size of the verify window not settled yet.
    window: usize,
    /// Whether the draft head is loaded.
    drafts: bool,
}

/// What [`Writer`] wants to write: JSON with a wrong value and text after its end.
const TEXT: &[u8] = b"{\"n\":x12} and more";

impl Writer {
    /// Logits that favor the token at position `at`, then digits, then closing braces.
    fn logits(at: usize) -> Vec<f32> {
        let mut logits = vec![0.0; 256 + 276];
        logits[usize::from(b'}')] = 1.0;
        logits[usize::from(b'7')] = if at < 8 { 2.0 } else { 0.5 };
        logits[usize::from(Self::wanted(at))] = 3.0;
        logits
    }

    /// The byte it wants at position `at`.
    fn wanted(at: usize) -> u8 {
        TEXT.get(at).copied().unwrap_or(b'.')
    }
}

impl LanguageModel for Writer {
    fn reset(&mut self) -> Result<()> {
        self.fed = 0;
        Ok(())
    }

    fn position(&self) -> usize {
        self.fed
    }

    fn snapshot(&self) -> Result<Snapshot> {
        Ok(Snapshot {
            state: Box::new(self.fed),
            bytes: 0,
        })
    }

    fn restore(&mut self, _: &Snapshot) -> Result<()> {
        Ok(())
    }

    fn forward(&mut self, tokens: &[u32]) -> Result<Array> {
        self.fed += tokens.len();
        let logits = Self::logits(self.fed - 1);
        Ok(Array::from_slice(&logits, &[logits.len() as i32]))
    }

    fn state_arrays(&self) -> Vec<Array> {
        Vec::new()
    }

    fn speculative(&mut self) -> Option<&mut dyn Speculative> {
        if self.drafts { Some(self) } else { None }
    }
}

impl Speculative for Writer {
    fn draft(&mut self, _: u32) -> Result<Array> {
        let guess = u32::from(Self::wanted(self.fed));
        Ok(Array::from_slice(&[guess], &[1]).reshape(&[])?)
    }

    fn verify(&mut self, tokens: &[u32]) -> Result<Array> {
        let rows: Vec<f32> = (self.fed..self.fed + tokens.len())
            .flat_map(Self::logits)
            .collect();
        self.window = tokens.len();
        self.fed += tokens.len();
        Ok(Array::from_slice(&rows, &[tokens.len() as i32, 256 + 276]))
    }

    fn keep(&mut self, n: usize) -> Result<()> {
        self.fed -= self.window - n;
        Ok(())
    }
}

/// The grammar rules the output with and without drafts, also where a draft breaks it
/// and where the answer ends inside an accepted pair.
#[test]
fn drafts_follow_the_grammar() {
    let tokenizer = byte_tokenizer();
    let grammars = Grammars::new(&tokenizer).unwrap();
    let schema = serde_json::json!({"type": "object", "required": ["n"],
        "properties": {"n": {"type": "integer"}}, "additionalProperties": false});
    let shape = Shape {
        json: Some(json_rule(&schema, true).unwrap()),
        ..Default::default()
    };
    for drafts in [false, true] {
        let (events, mut received) = mpsc::unbounded_channel();
        let mut job = GenerateRequest {
            prompt: vec![0],
            sampling: SamplingParams {
                temperature: 0.0,
                ..Default::default()
            },
            max_tokens: 50,
            stop_tokens: tokenizer.stop_tokens().to_vec(),
            constraint: Some(grammars.constraint(&shape).unwrap()),
            events,
        };
        let mut model = Writer {
            fed: 0,
            window: 0,
            drafts,
        };
        let finish = generate(&mut model, &mut PromptCache::new(0), &mut job)
            .unwrap()
            .unwrap();
        let mut text = Vec::new();
        while let Ok(Event::Token(t)) = received.try_recv() {
            text.extend_from_slice(tokenizer.token_bytes(t));
        }
        assert_eq!(String::from_utf8(text).unwrap(), "{\"n\":712}");
        assert_eq!(finish.reason, FinishReason::Stop);
        assert_eq!(finish.accepted > 0, drafts);
    }
}

/// Speeds are averages by time, count only prompt tokens that were read, and are missing
/// before the first request.
#[test]
fn speeds_add_up_over_requests() {
    let speeds = Collector::default();
    assert_eq!(speeds.stats(), Stats::default());
    let finish = Finish {
        reason: FinishReason::Stop,
        prompt_tokens: 1000,
        cached_tokens: 100,
        completion_tokens: 60,
        prefill_secs: 1.0,
        decode_secs: 1.0,
        drafted: 0,
        accepted: 0,
    };
    speeds.record(&finish);
    speeds.clone().record(&Finish {
        prompt_tokens: 110,
        completion_tokens: 240,
        decode_secs: 3.0,
        ..finish
    });
    let stats = speeds.stats();
    assert_eq!(stats.requests, 2);
    assert_eq!(stats.prefill_tps, Some(455.0));
    assert_eq!(stats.decode_tps, Some(75.0));
}
