//! Tests of grammars, with one token per byte.

use serde_json::{Value, json};

use super::{Constraint, Grammars, Shape, json_rule};
use crate::models::ChatTokenizer;
use crate::models::qwen4::tests::byte_tokenizer;
use crate::routers::shape::AnswerShape;

/// `<|im_end|>` in the byte tokenizer.
const END: u32 = 258;

/// The constraint for the request fields `request`.
fn constraint(request: Value, reasoning: bool) -> Constraint {
    let tokenizer = byte_tokenizer();
    let shape = AnswerShape::new(serde_json::from_value(request).unwrap()).unwrap();
    let end = tokenizer.reasoning_end().filter(|_| reasoning);
    let grammar = shape
        .grammar(tokenizer.tool_format(), end)
        .unwrap()
        .unwrap();
    let grammars = Grammars::new(&tokenizer).unwrap();
    grammars.constraint(&grammar).unwrap()
}

/// Whether `text`, with control tokens by name, is a whole answer.
fn accepts(constraint: &mut Constraint, text: &str) -> bool {
    let tokenizer = byte_tokenizer();
    let mut rest = text.as_bytes();
    while !rest.is_empty() {
        let special = (256..263).find(|&id| rest.starts_with(tokenizer.token_bytes(id)));
        let id = special.unwrap_or(u32::from(rest[0]));
        if !constraint.allowed().unwrap()[id as usize] {
            return false;
        }
        constraint.accept(id).unwrap();
        rest = &rest[tokenizer.token_bytes(id).len()..];
    }
    constraint.allowed().unwrap()[END as usize]
}

/// A request for JSON with an integer `n`, as schemars describes it.
fn json_request() -> Value {
    json!({"response_format": {"type": "json_schema", "json_schema": {"strict": true, "schema": {
        "$schema": "https://json-schema.org/draft/2020-12/schema", "title": "T",
        "type": "object", "required": ["n"], "additionalProperties": false,
        "properties": {"n": {"type": "integer", "format": "uint32", "minimum": 0}}}}}})
}

/// Two tools, one with typed arguments.
fn tools() -> Value {
    json!([
        {"type": "function", "function": {"name": "add", "parameters": {
            "type": "object", "required": ["n", "unit"], "properties": {
                "n": {"type": "integer"}, "unit": {"enum": ["cm", "m"]},
                "note": {"type": "string"}}}}},
        {"type": "function", "function": {"name": "stop"}},
    ])
}

/// A call of `add` with the arguments `n` and `unit`.
fn add(n: &str, unit: &str) -> String {
    format!(
        "<tool_call>\n<function=add>\n<parameter=n>\n{n}\n</parameter>\n\
         <parameter=unit>\n{unit}\n</parameter>\n</function>\n</tool_call>"
    )
}

/// Only JSON that follows the schema passes, after any reasoning.
#[test]
fn answers_follow_the_schema() {
    let check = |text: &str| accepts(&mut constraint(json_request(), false), text);
    assert!(check("{\"n\": 12}"));
    for wrong in [
        "{\"n\": \"a\"}",
        "{}",
        "{\"n\": 1, \"m\": 2}",
        "Sure",
        "{\"n\": 1",
    ] {
        assert!(!check(wrong), "{wrong}");
    }
    let mut thinking = constraint(json_request(), true);
    assert!(accepts(&mut thinking, "Hm, {\n</think>{\"n\": 1}"));
    assert!(!accepts(&mut constraint(json_request(), true), "Hm"));
}

/// A required call has to be made, with arguments of the right types.
#[test]
fn required_calls_are_enforced() {
    let request = json!({"tools": tools(), "tool_choice": "required"});
    let check = |text: &str| accepts(&mut constraint(request.clone(), false), text);
    assert!(check(&add("5", "cm")));
    assert!(check(&format!("{}{}", add("5", "cm"), add("6", "m"))));
    assert!(check(
        "<tool_call>\n<function=stop>\n</function>\n</tool_call>"
    ));
    let noted = add("5", "m").replace(
        "</function>",
        "<parameter=note>\na < b\n\nc\n</parameter>\n</function>",
    );
    assert!(check(&noted));
    assert!(!check(&add("five", "cm")));
    assert!(!check(&add("5", "km")));
    assert!(!check("Hello"));
}

/// Without parallel calls, text and one call are fine, a second call is not.
#[test]
fn parallel_calls_can_be_ruled_out() {
    let request = json!({"tools": tools(), "parallel_tool_calls": false});
    let check = |text: &str| accepts(&mut constraint(request.clone(), false), text);
    assert!(check("Hello"));
    assert!(check(&format!("Hello{}", add("5", "cm"))));
    assert!(!check(&format!("{}{}", add("5", "cm"), add("5", "cm"))));
}

/// Looking past a draft token leaves the state alone, also at the end of the answer.
#[test]
fn looking_ahead_changes_nothing() {
    let mut c = constraint(json_request(), false);
    for &byte in b"{\"n\":1}" {
        let before = c.allowed().unwrap();
        assert!(c.allowed_after(u32::from(b'~')).unwrap().is_none());
        let after = c.allowed_after(u32::from(byte)).unwrap().unwrap();
        assert_eq!(c.allowed().unwrap(), before);
        c.accept(u32::from(byte)).unwrap();
        assert_eq!(c.allowed().unwrap(), after);
    }
    c.allowed_after(END).unwrap();
    c.accept(END).unwrap();
}

/// A strict schema that can't be enforced is refused with a plain reason; otherwise the
/// unknown part is ignored.
#[test]
fn unknown_keywords_are_refused_if_strict() {
    let grammars = Grammars::new(&byte_tokenizer()).unwrap();
    let compile = |strict| {
        let json = json_rule(&json!({"type": "string", "format": "nope"}), strict).unwrap();
        grammars.constraint(&Shape {
            json: Some(json),
            ..Default::default()
        })
    };
    assert!(compile(false).is_ok());
    let error = compile(true).err().unwrap().to_string();
    assert!(
        error.ends_with("can't be enforced: Unknown format: nope"),
        "{error}"
    );
}
