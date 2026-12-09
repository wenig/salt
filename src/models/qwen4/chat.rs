//! The Qwen4 chat protocol (`encoding_qwen4.py`), rendered as segments.
//!
//! Protocol delimiters are encoded with special tokens enabled; message data never is,
//! so text in a message cannot inject control tokens.

use serde_json::Value;

use crate::error::{Error, Result};
use crate::models::{ChatMessage, ChatOptions};

/// Start of a turn.
pub const IM_START: &str = "<|im_start|>";
/// End of a turn.
pub const IM_END: &str = "<|im_end|>";
/// Opens a reasoning block.
pub const THINK_O: &str = "<think>";
/// Closes a reasoning block.
pub const THINK_C: &str = "</think>";
/// Opens a tool call.
pub const TOOL_CALL_O: &str = "<tool_call>";
/// Closes a tool call.
pub const TOOL_CALL_C: &str = "</tool_call>";

/// One chunk of the rendered conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    /// The text.
    pub text: String,
    /// Whether special-token strings in `text` become control tokens.
    pub special: bool,
}

/// A rendered conversation.
#[derive(Debug, Clone)]
pub struct Rendered {
    /// The segments in order.
    pub segments: Vec<Segment>,
    /// Whether generation starts inside `<think>`.
    pub starts_in_reasoning: bool,
}

/// Adds a scaffolding segment.
fn sp(segs: &mut Vec<Segment>, text: impl Into<String>) {
    let text = text.into();
    if !text.is_empty() {
        segs.push(Segment {
            text,
            special: true,
        });
    }
}

/// Adds a data segment.
fn dt(segs: &mut Vec<Segment>, text: impl Into<String>) {
    let text = text.into();
    if !text.is_empty() {
        segs.push(Segment {
            text,
            special: false,
        });
    }
}

/// The effective reasoning effort for the thinking switch and requested effort.
pub fn reasoning_effort(enable: Option<bool>, effort: Option<&str>) -> Result<&'static str> {
    let effort = match effort {
        None => None,
        Some(e @ ("xhigh" | "high" | "low" | "off")) => Some(e),
        // OpenAI's names for the same levels.
        Some("medium") => Some("high"),
        Some("minimal" | "none") => Some("off"),
        Some(other) => {
            return Err(Error::InvalidRequest(format!(
                "unsupported reasoning_effort {other:?}"
            )));
        }
    };
    let resolved = match (enable, effort) {
        (None | Some(true), None) => Some("high"),
        (Some(false), None | Some("off")) | (None, Some("off")) => Some("off"),
        (None | Some(true), Some("low")) => Some("low"),
        (None | Some(true), Some("high")) => Some("high"),
        (None | Some(true), Some("xhigh")) => Some("xhigh"),
        _ => None,
    };
    resolved.ok_or_else(|| {
        Error::InvalidRequest(format!(
            "conflicting thinking settings: enable_thinking={enable:?} reasoning_effort={effort:?}"
        ))
    })
}

/// Renders `messages` with an open assistant turn at the end.
pub fn render(messages: &[ChatMessage], options: &ChatOptions) -> Result<Rendered> {
    let effort = reasoning_effort(options.enable_thinking, options.reasoning_effort.as_deref())?;
    let tools = normalize_tools(&options.tools)?;

    let mut msgs: Vec<ChatMessage> = messages.to_vec();
    for m in &mut msgs {
        if m.role == "developer" {
            m.role = "system".into();
        }
        if !matches!(m.role.as_str(), "system" | "user" | "assistant" | "tool") {
            return Err(Error::InvalidRequest(format!(
                "unsupported role {:?}",
                m.role
            )));
        }
    }
    let system = |content: &str| ChatMessage {
        role: "system".into(),
        content: Some(content.into()),
        reasoning_content: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
    };
    order_tool_results(&mut msgs);
    // The effort line is always the first system message, so it also carries the tools.
    msgs.insert(0, system(&format!("Reasoning effort is set to {effort}.")));

    let mut segs = Vec::new();
    for (i, m) in msgs.iter().enumerate() {
        match m.role.as_str() {
            "system" => {
                sp(&mut segs, format!("{IM_START}system\n"));
                let content = m.content.clone().unwrap_or_default();
                dt(&mut segs, content.clone());
                if i == 0 && !tools.is_empty() {
                    if !content.is_empty() {
                        sp(&mut segs, "\n\n");
                    }
                    render_tools(&mut segs, &tools);
                }
                sp(&mut segs, format!("{IM_END}\n"));
            }
            "user" => {
                sp(&mut segs, format!("{IM_START}user\n"));
                dt(&mut segs, m.content.clone().unwrap_or_default());
                sp(&mut segs, format!("{IM_END}\n"));
            }
            "tool" => {
                sp(&mut segs, format!("{IM_START}tool\n"));
                dt(&mut segs, m.content.clone().unwrap_or_default());
                sp(&mut segs, format!("\n{IM_END}\n"));
            }
            _ => render_assistant(&mut segs, m)?,
        }
    }
    sp(&mut segs, format!("{IM_START}assistant\n"));
    sp(&mut segs, THINK_O);
    let off = effort == "off";
    if off {
        sp(&mut segs, THINK_C);
    }
    Ok(Rendered {
        segments: segs,
        starts_in_reasoning: !off,
    })
}

/// Puts the results of each turn's tool calls in the order of the calls, which is all
/// that links them in the prompt. Results that don't all name a call stay as they are.
fn order_tool_results(messages: &mut [ChatMessage]) {
    let mut ids: Vec<String> = Vec::new();
    for group in messages.chunk_by_mut(|a, b| a.role == b.role && a.role == "tool") {
        let [first, ..] = group else { continue };
        if first.role == "assistant" {
            ids = first
                .tool_calls
                .iter()
                .map(|c| c.get("id").and_then(Value::as_str).unwrap_or("").to_owned())
                .collect();
        }
        if first.role != "tool" {
            continue;
        }
        let position = |m: &ChatMessage| {
            let id = m.tool_call_id.as_deref().filter(|id| !id.is_empty())?;
            ids.iter().position(|known| known == id)
        };
        if group.iter().all(|m| position(m).is_some()) {
            group.sort_by_key(position);
        }
    }
}

/// Renders a past assistant turn: reasoning, content, tool calls.
fn render_assistant(segs: &mut Vec<Segment>, m: &ChatMessage) -> Result<()> {
    sp(segs, format!("{IM_START}assistant\n"));
    sp(segs, THINK_O);
    dt(segs, m.reasoning_content.as_deref().unwrap_or("").trim());
    sp(segs, THINK_C);
    dt(segs, m.content.as_deref().unwrap_or("").trim());
    for call in &m.tool_calls {
        let (name, arguments) = match call.get("function") {
            Some(f @ Value::Object(_)) => (f.get("name"), f.get("arguments")),
            _ => (call.get("name"), call.get("arguments")),
        };
        let name = name.and_then(Value::as_str).unwrap_or("");
        let mut body = format!("<function={name}>\n");
        for (k, v) in normalize_arguments(arguments)? {
            body.push_str(&format!("<parameter={k}>\n{}\n</parameter>\n", as_text(&v)));
        }
        body.push_str("</function>\n");
        sp(segs, format!("{TOOL_CALL_O}\n"));
        dt(segs, body);
        sp(segs, TOOL_CALL_C);
    }
    sp(segs, IM_END);
    sp(segs, "\n");
    Ok(())
}

/// Tool-call arguments as ordered `(name, value)` pairs.
fn normalize_arguments(arguments: Option<&Value>) -> Result<Vec<(String, Value)>> {
    let parsed;
    let value = match arguments {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::String(s)) if s.trim().is_empty() => return Ok(Vec::new()),
        Some(Value::String(s)) => {
            parsed = serde_json::from_str::<Value>(s.trim()).map_err(|_| {
                Error::InvalidRequest(format!("tool arguments are not valid JSON: {s:?}"))
            })?;
            &parsed
        }
        Some(v) => v,
    };
    match value {
        Value::Object(o) => Ok(o.iter().map(|(k, v)| (k.clone(), v.clone())).collect()),
        Value::Array(items) => {
            let mut pairs = Vec::new();
            for item in items {
                let Value::Object(o) = item else {
                    return Err(Error::InvalidRequest(
                        "tool argument list holds a non-object".into(),
                    ));
                };
                pairs.extend(o.iter().map(|(k, v)| (k.clone(), v.clone())));
            }
            Ok(pairs)
        }
        other => Err(Error::InvalidRequest(format!(
            "unsupported tool arguments {other}"
        ))),
    }
}

/// Tool definitions in the `{"type": "function", "function": ...}` form.
fn normalize_tools(tools: &[Value]) -> Result<Vec<Value>> {
    tools
        .iter()
        .map(|t| match t {
            Value::Object(o)
                if o.get("type").and_then(Value::as_str) == Some("function")
                    && o.contains_key("function") =>
            {
                Ok(t.clone())
            }
            Value::Object(o) if o.contains_key("function") => {
                Ok(serde_json::json!({"type": "function", "function": o["function"]}))
            }
            Value::Object(_) => Ok(serde_json::json!({"type": "function", "function": t})),
            other => Err(Error::InvalidRequest(format!(
                "unsupported tool spec {other}"
            ))),
        })
        .collect()
}

/// The tools section of the system message.
fn render_tools(segs: &mut Vec<Segment>, tools: &[Value]) {
    sp(
        segs,
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for t in tools {
        dt(segs, python_json(t));
        sp(segs, "\n");
    }
    sp(
        segs,
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
    );
    sp(segs, format!("{TOOL_CALL_O}\n"));
    dt(
        segs,
        "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n\
         </parameter>\n</function>\n",
    );
    sp(segs, TOOL_CALL_C);
}

/// A value as text: strings verbatim, anything else as JSON.
pub fn as_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => python_json(other),
    }
}

/// JSON as Python's `json.dumps(v, ensure_ascii=False)` writes it (`", "` and `": "`).
pub fn python_json(v: &Value) -> String {
    match v {
        Value::Array(items) => {
            format!(
                "[{}]",
                items.iter().map(python_json).collect::<Vec<_>>().join(", ")
            )
        }
        Value::Object(o) => format!(
            "{{{}}}",
            o.iter()
                .map(|(k, v)| format!("{}: {}", Value::String(k.clone()), python_json(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        other => other.to_string(),
    }
}
