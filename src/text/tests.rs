//! Tests of incremental decoding.

use std::sync::Arc;

use serde_json::{Value, json};

use super::{Delta, TextStream};
use crate::models::ToolCall;
use crate::models::qwen4::tests::byte_tokenizer;

/// `</think>` in the byte tokenizer.
const THINK_END: u32 = 260;
/// `<tool_call>`.
const CALL: u32 = 261;
/// `</tool_call>`.
const CALL_END: u32 = 262;

/// A stream of an answer that may call `tools`.
fn stream(in_reasoning: bool, tools: Vec<Value>) -> TextStream {
    TextStream::new(Arc::new(byte_tokenizer()), in_reasoning, tools)
}

/// Feeds `text` between the tokens `CALL` and, if `closed`, `CALL_END`.
fn feed_call(s: &mut TextStream, text: &str, closed: bool) -> Vec<Delta> {
    let ids = std::iter::once(CALL)
        .chain(text.bytes().map(u32::from))
        .chain(closed.then_some(CALL_END));
    let mut deltas: Vec<Delta> = ids.filter_map(|id| s.push(id)).collect();
    deltas.extend(s.flush());
    deltas
}

/// A call arrives in one piece; one that is cut off or malformed stays text.
#[test]
fn tool_calls_are_read_or_kept_as_text() {
    let tools = vec![json!({"name": "f"})];
    let body = "\n<function=f>\n</function>\n";
    let call = ToolCall {
        name: "f".into(),
        arguments: json!({}),
    };
    assert_eq!(
        feed_call(&mut stream(false, tools.clone()), body, true),
        [Delta::ToolCall(call)]
    );
    assert_eq!(
        feed_call(&mut stream(false, tools.clone()), body, false),
        [Delta::Content(format!("<tool_call>{body}"))]
    );
    assert_eq!(
        feed_call(&mut stream(false, tools), "oops", true),
        [Delta::Content("<tool_call>oops</tool_call>".into())]
    );
}

#[test]
fn multibyte_characters_wait_for_all_their_bytes() {
    let mut s = stream(false, Vec::new());
    let bytes = "ü!".as_bytes();
    assert_eq!(s.push(u32::from(bytes[0])), None);
    assert_eq!(
        s.push(u32::from(bytes[1])),
        Some(Delta::Content("ü".into()))
    );
    assert_eq!(
        s.push(u32::from(bytes[2])),
        Some(Delta::Content("!".into()))
    );
    assert_eq!(s.flush(), None);
}

#[test]
fn reasoning_switches_to_content_at_the_end_token() {
    let mut s = stream(true, Vec::new());
    assert_eq!(s.push(u32::from(b'a')), Some(Delta::Reasoning("a".into())));
    assert_eq!(s.push(THINK_END), None);
    assert_eq!(s.push(u32::from(b'b')), Some(Delta::Content("b".into())));
}

#[test]
fn a_cut_character_is_flushed_lossily() {
    let mut s = stream(false, Vec::new());
    assert_eq!(s.push(0xC3), None);
    assert_eq!(s.flush(), Some(Delta::Content("\u{FFFD}".into())));
}
