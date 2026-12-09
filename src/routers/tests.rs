//! Tests of request parsing.

use serde_json::json;

use super::chat::{ChatRequest, call_json, flatten_content};
use super::shape::AnswerShape;
use crate::models::ToolCall;

#[test]
fn content_parts_flatten_to_text() {
    let parts = json!([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]);
    assert_eq!(flatten_content(Some(parts)).unwrap(), Some("ab".into()));
    assert_eq!(flatten_content(Some(json!("x"))).unwrap(), Some("x".into()));
    assert_eq!(flatten_content(None).unwrap(), None);
}

#[test]
fn image_parts_are_rejected() {
    let parts = json!([{"type": "image_url", "image_url": {"url": "x"}}]);
    assert!(flatten_content(Some(parts)).is_err());
}

#[test]
fn openai_requests_parse() {
    let req: ChatRequest = serde_json::from_value(json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": true,
        "stream_options": {"include_usage": true},
        "max_completion_tokens": 5,
        "reasoning_effort": "low",
        "chat_template_kwargs": {"enable_thinking": false},
        "unknown_field": 1,
    }))
    .unwrap();
    assert!(req.stream);
    assert_eq!(req.max_completion_tokens, Some(5));
    assert_eq!(req.messages.len(), 1);
}

/// `tool_choice` narrows the tools, and impossible requests are refused.
#[test]
fn tool_choice_is_checked() {
    let shape = |choice: serde_json::Value, format: serde_json::Value| {
        let request = json!({"tools": [{"function": {"name": "f"}}, {"function": {"name": "g"}}],
            "tool_choice": choice, "response_format": format});
        AnswerShape::new(serde_json::from_value(request).unwrap()).map(|s| s.tools.len())
    };
    let text = json!({"type": "text"});
    let named = |name: &str| json!({"type": "function", "function": {"name": name}});
    assert_eq!(shape(json!("auto"), text.clone()).unwrap(), 2);
    assert_eq!(shape(json!("none"), text.clone()).unwrap(), 0);
    assert_eq!(shape(named("g"), text.clone()).unwrap(), 1);
    assert!(shape(named("h"), text.clone()).is_err());
    assert!(shape(json!("maybe"), text).is_err());
    assert!(shape(json!("auto"), json!({"type": "json_schema"})).is_err());
}

/// OpenAI sends the arguments as a string of JSON.
#[test]
fn calls_are_written_like_openai() {
    let call = call_json(&ToolCall {
        name: "f".into(),
        arguments: json!({"x": 1}),
    });
    assert_eq!(call["type"], "function");
    assert_eq!(
        call["function"],
        json!({"name": "f", "arguments": "{\"x\":1}"})
    );
    assert!(call["id"].as_str().unwrap().starts_with("call_"));
}
