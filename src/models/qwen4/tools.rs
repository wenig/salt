//! Qwen4's tool calls: reading them, and the grammar that enforces them.
//!
//! Between the control tokens `<tool_call>` and `</tool_call>`, a call is plain text:
//!
//! ```text
//! <function=name>
//! <parameter=key>
//! value
//! </parameter>
//! </function>
//! ```
//!
//! Strings stand there as they are and all other values as JSON, so only the tool's
//! schema tells the string `5` from the number.

#[cfg(test)]
mod tests;

use serde_json::{Map, Value};

use super::chat::as_text;
use crate::error::{Error, Result};
use crate::grammar::json_rule;
use crate::models::{ToolCall, ToolFormat};

/// Comes before the name of the function.
const FUNCTION_O: &str = "<function=";
/// Ends the call.
const FUNCTION_C: &str = "</function>";
/// Comes before the name of a parameter.
const PARAMETER_O: &str = "<parameter=";
/// Ends the value of a parameter.
const PARAMETER_C: &str = "\n</parameter>";

/// References followed while looking for the types of a schema.
const MAX_DEPTH: usize = 16;

/// Qwen4's way to write tool calls.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4Tools {
    /// `<tool_call>`.
    pub start: u32,
    /// `</tool_call>`.
    pub end: u32,
}

impl ToolFormat for Qwen4Tools {
    fn start(&self) -> u32 {
        self.start
    }

    fn end(&self) -> u32 {
        self.end
    }

    fn parse(&self, body: &str, tools: &[Value]) -> Option<ToolCall> {
        let body = body.trim().strip_prefix(FUNCTION_O)?;
        let (name, mut rest) = body.strip_suffix(FUNCTION_C)?.split_once('>')?;
        let schema = tools
            .iter()
            .map(function)
            .find(|f| f.get("name").and_then(Value::as_str) == Some(name))
            .and_then(|f| f.get("parameters"));
        let mut arguments = Map::new();
        loop {
            rest = rest.trim_start();
            if rest.is_empty() {
                break;
            }
            let (key, after) = rest.strip_prefix(PARAMETER_O)?.split_once('>')?;
            // The line break after the tag may be the one before the end: an empty value.
            let (value, after) = after.split_once(PARAMETER_C)?;
            let value = value
                .strip_prefix("\r\n")
                .or_else(|| value.strip_prefix('\n'))
                .unwrap_or(value);
            arguments.insert(key.to_owned(), argument(value, schema, key));
            rest = after;
        }
        Some(ToolCall {
            name: name.to_owned(),
            arguments: Value::Object(arguments),
        })
    }

    fn rules(&self, tools: &[Value]) -> Result<String> {
        let (start, end) = (self.start, self.end);
        let names: Vec<String> = (0..tools.len()).map(|i| format!("function_{i}")).collect();
        let mut lark = format!(
            "call: <[{start}]> \"\\n\" function \"{FUNCTION_C}\\n\" <[{end}]>\n\
             function: {}\n\
             text_value[lazy]: /(.|\\n)*\\n<\\/parameter>\\n/\n\
             any_parameter: \"{PARAMETER_O}\" /[^>\\n]+/ \">\\n\" text_value\n",
            names.join(" | ")
        );
        for (tool, rule) in tools.iter().zip(&names) {
            function_rules(&mut lark, function(tool), rule)?;
        }
        Ok(lark)
    }
}

/// The definition of a tool, with or without its `{"type": "function"}` wrapper.
fn function(tool: &Value) -> &Value {
    tool.get("function").unwrap_or(tool)
}

/// The value of the argument `key`, written as `text`, for a function whose parameters
/// follow `schema`.
fn argument(text: &str, schema: Option<&Value>, key: &str) -> Value {
    let parameter = schema.and_then(|s| Some((s, s.get("properties")?.get(key)?)));
    let allows = |kind| parameter.is_none_or(|(root, p)| allows(p, root, kind, MAX_DEPTH));
    match serde_json::from_str::<Value>(text.trim()) {
        // Quotes belong to the text, unless the value can't be text.
        Ok(Value::String(_)) | Err(_) if allows("string") => Value::String(text.to_owned()),
        Ok(value) if allows(kind(&value)) || !allows("string") => value,
        _ => Value::String(text.to_owned()),
    }
}

/// The JSON schema name of a value's type.
fn kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// The schema that the reference `schema` points to in `root`.
fn target<'a>(schema: &Value, root: &'a Value) -> Option<&'a Value> {
    root.pointer(schema.get("$ref")?.as_str()?.strip_prefix('#')?)
}

/// Whether `schema`, a part of `root`, accepts values of the type `wanted`.
fn allows(schema: &Value, root: &Value, wanted: &str, depth: usize) -> bool {
    if depth == 0 {
        return true;
    }
    let is_wanted = |name: &Value| {
        let name = name.as_str();
        name == Some(wanted) || (wanted == "number" && name == Some("integer"))
    };
    let any = |options: &[Value]| options.iter().any(|s| allows(s, root, wanted, depth - 1));
    if schema.get("$ref").is_some() {
        return target(schema, root).is_none_or(|s| allows(s, root, wanted, depth - 1));
    }
    let by_type = match schema.get("type") {
        Some(Value::Array(names)) => names.iter().any(is_wanted),
        Some(name) => is_wanted(name),
        None => true,
    };
    let values = schema.get("enum").and_then(Value::as_array);
    by_type
        && values.is_none_or(|v| v.iter().any(|v| kind(v) == wanted))
        && schema.get("const").is_none_or(|v| kind(v) == wanted)
        && ["anyOf", "oneOf"]
            .iter()
            .filter_map(|key| schema.get(*key)?.as_array())
            .all(|options| any(options))
        && schema
            .get("allOf")
            .and_then(Value::as_array)
            .is_none_or(|all| all.iter().all(|s| allows(s, root, wanted, depth - 1)))
}

/// Adds the rule `rule` for a call of `function`, with its parameters in the order of
/// their definition.
fn function_rules(lark: &mut String, function: &Value, rule: &str) -> Result<()> {
    let name = function
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::InvalidRequest("a tool has no name".into()))?;
    let strict = function.get("strict").and_then(Value::as_bool) == Some(true);
    let empty = Value::Null;
    let schema = function.get("parameters").unwrap_or(&empty);
    let mut line = format!("{rule}: {}", literal(&format!("{FUNCTION_O}{name}>\n")));
    let mut rules = String::new();
    let properties = schema.get("properties").and_then(Value::as_object);
    let required = schema.get("required").and_then(Value::as_array);
    for (i, (key, parameter)) in properties.into_iter().flatten().enumerate() {
        let is_required = required.is_some_and(|r| r.iter().any(|k| k.as_str() == Some(key)));
        line.push_str(&format!(
            " {rule}_{i}{}",
            if is_required { "" } else { "?" }
        ));
        rules.push_str(&format!(
            "{rule}_{i}: {} {}\n",
            literal(&format!("{PARAMETER_O}{key}>\n")),
            value_rule(parameter, schema, strict)?
        ));
    }
    if properties.is_none() && schema.get("additionalProperties") != Some(&Value::Bool(false)) {
        line.push_str(" any_parameter*");
    }
    lark.push_str(&format!("{line}\n{rules}"));
    Ok(())
}

/// The Lark expression for the value of `parameter` and the tag that ends it; `root` is
/// the schema of all parameters.
fn value_rule(parameter: &Value, root: &Value, strict: bool) -> Result<String> {
    let end = literal(&format!("{PARAMETER_C}\n"));
    // Text of a fixed choice is the only kind of text with a rule of its own.
    let named = target(parameter, root).unwrap_or(parameter);
    let choices = match (named.get("enum"), named.get("const")) {
        (Some(Value::Array(values)), _) => values.iter().collect(),
        (_, Some(value)) => vec![value],
        _ => Vec::new(),
    };
    if !choices.is_empty() {
        let choices: Vec<String> = choices.into_iter().map(|v| literal(&as_text(v))).collect();
        return Ok(format!("({}) {end}", choices.join(" | ")));
    }
    if allows(parameter, root, "string", MAX_DEPTH) {
        return Ok("text_value".into());
    }
    let mut schema = parameter.clone();
    // References start at the root, so the definitions have to come along.
    for key in ["$defs", "definitions"] {
        if let (Some(definitions), Some(schema)) = (root.get(key), schema.as_object_mut()) {
            schema.insert(key.into(), definitions.clone());
        }
    }
    Ok(format!("{} {end}", json_rule(&schema, strict)?))
}

/// `text` as a Lark string.
fn literal(text: &str) -> String {
    Value::from(text).to_string()
}
