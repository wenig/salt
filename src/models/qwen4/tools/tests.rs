//! Tests of reading tool calls.

use serde_json::{Value, json};

use super::Qwen4Tools;
use crate::models::ToolFormat;

/// Reads a call of `f` with the argument `x` written as `text`, where `x` has `schema`.
fn read(text: &str, schema: Value) -> Value {
    let tools = [
        json!({"type": "function", "function": {"name": "f", "parameters": {
        "properties": {"x": schema}, "$defs": {"N": {"type": "integer"}}}}}),
    ];
    let body = format!("\n<function=f>\n<parameter=x>\n{text}\n</parameter>\n</function>\n");
    let format = Qwen4Tools { start: 0, end: 1 };
    format.parse(&body, &tools).unwrap().arguments["x"].clone()
}

/// The schema decides whether a value is text or JSON.
#[test]
fn arguments_get_the_type_of_the_schema() {
    assert_eq!(read("5", json!({"type": "string"})), json!("5"));
    assert_eq!(read("5", json!({"type": "integer"})), json!(5));
    assert_eq!(read("5", json!({"$ref": "#/$defs/N"})), json!(5));
    assert_eq!(
        read("null", json!({"type": ["string", "null"]})),
        json!(null)
    );
    assert_eq!(read("\"a\"", json!({"type": "string"})), json!("\"a\""));
    assert_eq!(read("[1, 2]", json!({"type": "array"})), json!([1, 2]));
    assert_eq!(read("a\n b", json!({})), json!("a\n b"));
    assert_eq!(read("", json!({"type": "string"})), json!(""));
}

/// Anything but a whole call is refused.
#[test]
fn malformed_calls_are_refused() {
    let format = Qwen4Tools { start: 0, end: 1 };
    for body in [
        "",
        "<function=f>",
        "<function=f>\n<parameter=x>\n1\n</function>",
    ] {
        assert!(format.parse(body, &[]).is_none(), "{body}");
    }
}
