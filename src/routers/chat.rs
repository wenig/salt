//! `POST /v1/chat/completions`, streaming (SSE) and non-streaming.

use std::convert::Infallible;
use std::sync::Arc;

use axum::{
    Json, Router,
    extract::State,
    response::{
        IntoResponse, Response,
        sse::{Event as SseEvent, KeepAlive, Sse},
    },
    routing::post,
};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tracing::debug;

use super::shape::{AnswerShape, ShapeRequest};
use super::{AppState, error::ApiError, unix_now};
use crate::engine::{Event, Finish, FinishReason, GenerateRequest, sampler::SamplingParams};
use crate::models::{ChatMessage, ChatOptions, ToolCall};
use crate::text::{Delta, TextStream};

/// The chat route.
pub fn router() -> Router<Arc<AppState>> {
    Router::new().route("/v1/chat/completions", post(completions))
}

/// A message as clients send it: content may be a string or a list of parts.
#[derive(Debug, Deserialize)]
pub struct ApiMessage {
    /// Author role.
    pub role: String,
    /// String or content parts.
    #[serde(default)]
    pub content: Option<Value>,
    /// Earlier reasoning of an assistant turn.
    #[serde(default, alias = "reasoning")]
    pub reasoning_content: Option<String>,
    /// Tool calls of an assistant turn.
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
    /// The call that a tool result answers.
    #[serde(default)]
    pub tool_call_id: Option<String>,
}

/// `stream_options` of a streaming request.
#[derive(Debug, Default, Deserialize)]
pub struct StreamOptions {
    /// Send a final chunk with token usage.
    #[serde(default)]
    pub include_usage: bool,
}

/// The request body (the subset of OpenAI's fields that applies).
#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    /// Ignored: one model is served.
    #[serde(default)]
    pub model: Option<String>,
    /// The conversation.
    pub messages: Vec<ApiMessage>,
    /// Stream server-sent events.
    #[serde(default)]
    pub stream: bool,
    /// Streaming options.
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    /// Most tokens to generate (legacy name).
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Most tokens to generate.
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    /// Sampling temperature.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Nucleus sampling mass.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Top-k sampling.
    #[serde(default)]
    pub top_k: Option<i32>,
    /// `off`, `low`, `medium`/`high` or `xhigh`.
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Explicit reasoning switch.
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    /// vLLM-style template options (`enable_thinking`).
    #[serde(default)]
    pub chat_template_kwargs: Option<Value>,
    /// Tools and the format of the answer.
    #[serde(flatten)]
    pub shape: ShapeRequest,
}

/// Flattens string or text-part content to a string.
pub fn flatten_content(content: Option<Value>) -> Result<Option<String>, ApiError> {
    match content {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s)),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            for part in parts {
                match part.get("type").and_then(Value::as_str) {
                    Some("text") | None => {
                        text.push_str(part.get("text").and_then(Value::as_str).unwrap_or(""));
                    }
                    Some(other) => {
                        return Err(ApiError::bad_request(format!(
                            "content part {other:?} is not supported (text only)"
                        )));
                    }
                }
            }
            Ok(Some(text))
        }
        Some(other) => Err(ApiError::bad_request(format!(
            "unsupported content {other}"
        ))),
    }
}

/// A request ready to run.
struct Prepared {
    /// The generation job.
    job: GenerateRequest,
    /// Where its events arrive.
    events: mpsc::UnboundedReceiver<Event>,
    /// Reads the answer.
    text: TextStream,
    /// Whether a stream ends with the token usage.
    include_usage: bool,
}

/// Validates and converts the request into a prompt and a generation job.
fn prepare(state: &AppState, req: ChatRequest) -> Result<Prepared, ApiError> {
    if req.messages.is_empty() {
        return Err(ApiError::bad_request("messages is empty"));
    }
    let shape = AnswerShape::new(req.shape)?;
    let format = state.tokenizer.tool_format();
    if format.is_none() && !shape.tools.is_empty() {
        return Err(ApiError::bad_request("this model can't call tools"));
    }
    let mut messages = req
        .messages
        .into_iter()
        .map(|m| {
            Ok(ChatMessage {
                role: m.role,
                content: flatten_content(m.content)?,
                reasoning_content: m.reasoning_content,
                tool_calls: m.tool_calls.unwrap_or_default(),
                tool_call_id: m.tool_call_id,
            })
        })
        .collect::<Result<Vec<_>, ApiError>>()?;
    shape.instruct(&mut messages);
    let kwargs_thinking = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|k| k.get("enable_thinking"))
        .and_then(Value::as_bool);
    let options = ChatOptions {
        enable_thinking: req.enable_thinking.or(kwargs_thinking),
        reasoning_effort: req.reasoning_effort,
        tools: shape.tools.clone(),
    };
    let prompt = state.tokenizer.render_chat(&messages, &options)?;
    debug!(requested = ?req.model, tokens = prompt.tokens.len(), "prompt rendered");

    let reasoning_end = state.tokenizer.reasoning_end();
    let constraint = shape
        .grammar(format, reasoning_end.filter(|_| prompt.starts_in_reasoning))?
        .map(|grammar| state.grammars.constraint(&grammar))
        .transpose()?;

    let d = state.defaults;
    let sampling = SamplingParams {
        temperature: req.temperature.or(d.temperature).unwrap_or(1.0),
        top_p: req.top_p.or(d.top_p).unwrap_or(1.0),
        top_k: req.top_k.or(d.top_k).unwrap_or(0),
    };
    if !(0.0..=2.0).contains(&sampling.temperature) || !(0.0..=1.0).contains(&sampling.top_p) {
        return Err(ApiError::bad_request(
            "temperature must be in [0, 2] and top_p in [0, 1]",
        ));
    }
    let max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(state.default_max_tokens);
    if max_tokens == 0 {
        return Err(ApiError::bad_request("max_tokens must be positive"));
    }
    let (sender, events) = mpsc::unbounded_channel();
    let job = GenerateRequest {
        prompt: prompt.tokens,
        sampling,
        max_tokens,
        stop_tokens: state.tokenizer.stop_tokens().to_vec(),
        constraint,
        events: sender,
    };
    Ok(Prepared {
        job,
        events,
        text: TextStream::new(
            state.tokenizer.clone(),
            prompt.starts_in_reasoning,
            shape.tools,
        ),
        include_usage: req.stream_options.is_some_and(|o| o.include_usage),
    })
}

/// OpenAI's name for a finish reason; `called` if the answer holds tool calls.
fn finish_name(reason: FinishReason, called: bool) -> &'static str {
    match reason {
        FinishReason::Stop if called => "tool_calls",
        FinishReason::Stop => "stop",
        FinishReason::Length => "length",
    }
}

/// A tool call as OpenAI writes it, with a new id.
pub fn call_json(call: &ToolCall) -> Value {
    json!({
        "id": format!("call_{}", uuid::Uuid::new_v4().simple()),
        "type": "function",
        "function": {"name": call.name, "arguments": call.arguments.to_string()},
    })
}

/// The `usage` object.
fn usage(f: &Finish) -> Value {
    json!({
        "prompt_tokens": f.prompt_tokens,
        "prompt_tokens_details": {"cached_tokens": f.cached_tokens},
        "completion_tokens": f.completion_tokens,
        "total_tokens": f.prompt_tokens + f.completion_tokens,
    })
}

/// Handles a chat completion request.
async fn completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatRequest>,
) -> Result<Response, ApiError> {
    let stream = req.stream;
    // Compiling a large schema takes a while.
    let shared = state.clone();
    let prepared = tokio::task::spawn_blocking(move || prepare(&shared, req))
        .await
        .map_err(|e| ApiError::internal(e.to_string()))??;
    let Prepared {
        job,
        events: rx,
        text,
        include_usage,
    } = prepared;
    state.engine.submit(job)?;
    let id = format!("chatcmpl-{}", uuid::Uuid::new_v4().simple());
    if stream {
        Ok(stream_response(state, rx, text, id, include_usage).into_response())
    } else {
        collect_response(state, rx, text, id).await
    }
}

/// Waits for the whole answer and returns one `chat.completion`.
async fn collect_response(
    state: Arc<AppState>,
    mut rx: mpsc::UnboundedReceiver<Event>,
    mut text: TextStream,
    id: String,
) -> Result<Response, ApiError> {
    let (mut content, mut reasoning, mut calls) = (String::new(), String::new(), Vec::new());
    let mut append = |delta: Option<Delta>| match delta {
        Some(Delta::Content(s)) => content.push_str(&s),
        Some(Delta::Reasoning(s)) => reasoning.push_str(&s),
        Some(Delta::ToolCall(call)) => calls.push(call_json(&call)),
        None => {}
    };
    while let Some(event) = rx.recv().await {
        match event {
            Event::Token(t) => append(text.push(t)),
            Event::Failed(e) => return Err(ApiError::internal(e)),
            Event::Finished(f) => {
                append(text.flush());
                let mut message = json!({"role": "assistant", "content": content.trim_start()});
                if !reasoning.is_empty() {
                    message["reasoning_content"] = json!(reasoning.trim());
                }
                let finish = finish_name(f.reason, !calls.is_empty());
                if !calls.is_empty() {
                    let content = content.trim();
                    message["content"] = if content.is_empty() {
                        Value::Null
                    } else {
                        json!(content)
                    };
                    message["tool_calls"] = Value::Array(calls);
                }
                return Ok(Json(json!({
                    "id": id,
                    "object": "chat.completion",
                    "created": unix_now(),
                    "model": state.model_id,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                    "usage": usage(&f),
                }))
                .into_response());
            }
        }
    }
    Err(ApiError::internal(
        "the inference thread dropped the request",
    ))
}

/// Streams `chat.completion.chunk` events.
fn stream_response(
    state: Arc<AppState>,
    mut rx: mpsc::UnboundedReceiver<Event>,
    mut text: TextStream,
    id: String,
    include_usage: bool,
) -> impl IntoResponse {
    let (tx, out) = mpsc::channel::<Result<SseEvent, Infallible>>(64);
    tokio::spawn(async move {
        let created = unix_now();
        let chunk = |delta: Value, finish: Option<&str>| {
            let body = json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": state.model_id,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            });
            Ok(SseEvent::default().data(body.to_string()))
        };
        let mut calls = 0;
        let mut delta = |d: Option<Delta>| match d? {
            Delta::Content(s) => (!s.is_empty()).then(|| json!({"content": s})),
            Delta::Reasoning(s) => (!s.is_empty()).then(|| json!({"reasoning_content": s})),
            Delta::ToolCall(call) => {
                let mut call = call_json(&call);
                call["index"] = json!(calls);
                calls += 1;
                Some(json!({"tool_calls": [call]}))
            }
        };
        if tx
            .send(chunk(json!({"role": "assistant", "content": ""}), None))
            .await
            .is_err()
        {
            return;
        }
        while let Some(event) = rx.recv().await {
            match event {
                Event::Token(t) => {
                    if let Some(d) = delta(text.push(t))
                        && tx.send(chunk(d, None)).await.is_err()
                    {
                        // Dropping `rx` here cancels the generation.
                        return;
                    }
                }
                Event::Failed(e) => {
                    let body = json!({"error": {"message": e, "type": "server_error"}});
                    let _ = tx
                        .send(Ok(SseEvent::default().data(body.to_string())))
                        .await;
                    break;
                }
                Event::Finished(f) => {
                    if let Some(d) = delta(text.flush()) {
                        let _ = tx.send(chunk(d, None)).await;
                    }
                    let _ = tx
                        .send(chunk(json!({}), Some(finish_name(f.reason, calls > 0))))
                        .await;
                    if include_usage {
                        let body = json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": state.model_id,
                            "choices": [],
                            "usage": usage(&f),
                        });
                        let _ = tx
                            .send(Ok(SseEvent::default().data(body.to_string())))
                            .await;
                    }
                    break;
                }
            }
        }
        let _ = tx.send(Ok(SseEvent::default().data("[DONE]"))).await;
    });
    Sse::new(ReceiverStream::new(out)).keep_alive(KeepAlive::default())
}
