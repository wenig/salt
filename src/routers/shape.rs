//! `tools`, `tool_choice`, `parallel_tool_calls` and `response_format` of a chat request:
//! what the answer may look like.

use serde::Deserialize;
use serde_json::{Value, json};

use super::error::ApiError;
use crate::error::Result;
use crate::grammar::{CallRules, Shape, json_rule};
use crate::models::{ChatMessage, ToolFormat};

/// The request fields that shape the answer.
#[derive(Debug, Default, Deserialize)]
pub struct ShapeRequest {
    /// Tool definitions.
    #[serde(default)]
    tools: Option<Vec<Value>>,
    /// `auto`, `none`, `required`, or the function to call.
    #[serde(default)]
    tool_choice: Option<Value>,
    /// Whether one answer may hold several calls (the default).
    #[serde(default)]
    parallel_tool_calls: Option<bool>,
    /// `text`, `json_object` or `json_schema`.
    #[serde(default)]
    response_format: Option<Value>,
}

/// JSON the answer must be.
#[derive(Debug, Clone, PartialEq)]
struct JsonFormat {
    /// Its schema.
    schema: Value,
    /// Whether the request insists on every keyword of the schema.
    strict: bool,
}

/// The checked fields.
#[derive(Debug, Default)]
pub struct AnswerShape {
    /// The tools the model may call, none if the request rules calls out.
    pub tools: Vec<Value>,
    /// Whether the model must call one.
    required: bool,
    /// Whether it may make several calls.
    parallel: bool,
    /// The JSON the answer must be, unless it is a call.
    json: Option<JsonFormat>,
}

impl AnswerShape {
    /// Checks the fields of a request.
    pub fn new(request: ShapeRequest) -> std::result::Result<Self, ApiError> {
        let mut tools = request.tools.unwrap_or_default();
        let mut required = false;
        match request.tool_choice {
            None | Some(Value::Null) => {}
            Some(Value::String(choice)) => match choice.as_str() {
                "auto" => {}
                "none" => tools.clear(),
                "required" => required = true,
                other => {
                    return Err(ApiError::bad_request(format!(
                        "unsupported tool_choice {other:?}"
                    )));
                }
            },
            Some(choice) => {
                let Some(name) = choice.pointer("/function/name").and_then(Value::as_str) else {
                    return Err(ApiError::bad_request(format!(
                        "unsupported tool_choice {choice}"
                    )));
                };
                tools.retain(|tool| function(tool).get("name") == Some(&json!(name)));
                if tools.is_empty() {
                    return Err(ApiError::bad_request(format!(
                        "tool_choice names {name:?}, which is not among the tools"
                    )));
                }
                required = true;
            }
        }
        if required && tools.is_empty() {
            return Err(ApiError::bad_request("tool_choice requires tools"));
        }
        Ok(Self {
            tools,
            required,
            parallel: request.parallel_tool_calls.unwrap_or(true),
            json: request.response_format.map_or(Ok(None), json_format)?,
        })
    }

    /// Tells the model about the JSON it has to write, after the request's own
    /// instructions: the grammar alone would not show it what the fields mean.
    pub fn instruct(&self, messages: &mut Vec<ChatMessage>) {
        let Some(json) = self.json.as_ref().filter(|_| !self.required) else {
            return;
        };
        let at = messages
            .iter()
            .take_while(|m| matches!(m.role.as_str(), "system" | "developer"))
            .count();
        let content = format!(
            "Write the final answer as JSON only, without a code block. It must match this \
             JSON schema:\n{}",
            json.schema
        );
        messages.insert(
            at,
            ChatMessage {
                role: "system".into(),
                content: Some(content),
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
        );
    }

    /// The grammar for the answer after the reasoning that `reasoning_end` ends, if any.
    /// `None` if the model is free: it knows how to call tools without one.
    pub fn grammar(
        &self,
        format: Option<&dyn ToolFormat>,
        reasoning_end: Option<u32>,
    ) -> Result<Option<Shape>> {
        let strict = |tool| function(tool).get("strict") == Some(&Value::Bool(true));
        let calls_bound = !self.tools.is_empty()
            && (self.required || !self.parallel || self.tools.iter().any(strict));
        if self.json.is_none() && !calls_bound {
            return Ok(None);
        }
        let calls = match format {
            Some(format) if !self.tools.is_empty() => Some(CallRules {
                rules: format.rules(&self.tools)?,
                required: self.required,
                parallel: self.parallel,
            }),
            _ => None,
        };
        let json = self.json.as_ref().map(|j| json_rule(&j.schema, j.strict));
        Ok(Some(Shape {
            reasoning_end,
            json: json.transpose()?,
            calls,
        }))
    }
}

/// The definition of a tool, with or without its `{"type": "function"}` wrapper.
fn function(tool: &Value) -> &Value {
    tool.get("function").unwrap_or(tool)
}

/// Reads `response_format`; `None` for plain text.
fn json_format(format: Value) -> std::result::Result<Option<JsonFormat>, ApiError> {
    if format.is_null() {
        return Ok(None);
    }
    match format.get("type").and_then(Value::as_str) {
        Some("text") => Ok(None),
        Some("json_object") => Ok(Some(JsonFormat {
            schema: json!({"type": "object"}),
            strict: false,
        })),
        Some("json_schema") => {
            let schema = format
                .pointer("/json_schema/schema")
                .ok_or_else(|| ApiError::bad_request("response_format lacks json_schema.schema"))?;
            Ok(Some(JsonFormat {
                schema: schema.clone(),
                strict: format.pointer("/json_schema/strict") == Some(&Value::Bool(true)),
            }))
        }
        _ => Err(ApiError::bad_request(format!(
            "unsupported response_format {format}"
        ))),
    }
}
