use std::collections::HashMap;
use std::sync::LazyLock;

use serde_json::Value;

use crate::agent::{ContentItem, event::ToolCall, llm_request::LlmRequest};

static TOOLCALL_COMPACTION_RULES: LazyLock<HashMap<&'static str, &'static str>> =
    LazyLock::new(|| HashMap::from([("create_file", "[Content saved to file]")]));

static TOOLRESULT_COMPACTION_RULES: LazyLock<HashMap<&'static str, &'static str>> =
    LazyLock::new(|| {
        HashMap::from([
            (
                "read_file",
                "File content from {file_path}. Re-read if needed.",
            ),
            (
                "web_search",
                "Search results processed. Query: {query}. Re-search if needed.",
            ),
            (
                "tavily_search",
                "Search results processed. Query: {query}. Re-search if needed.",
            ),
        ])
    });

pub struct Compaction {
    pub keep_recent: usize,
}

impl Compaction {
    pub fn apply(&self, request: &mut LlmRequest) {
        let protect_from = request.contents.len().saturating_sub(self.keep_recent);
        let mut call_args: HashMap<String, Value> = HashMap::new();

        for (idx, item) in request.contents.iter_mut().enumerate() {
            match item {
                ContentItem::ToolCall(ToolCall {
                    tool_call_id,
                    name,
                    arguments,
                }) => {
                    call_args.insert(tool_call_id.clone(), arguments.clone());
                    if idx >= protect_from {
                        continue;
                    }
                    let Some(rule) = TOOLCALL_COMPACTION_RULES.get(name.as_str()) else {
                        continue;
                    };
                    let mut compressed_args = arguments.clone();
                    if let Some(args) = compressed_args.as_object_mut() {
                        args.insert(
                            "content".to_owned(),
                            Value::String(rule.to_string()),
                        );
                    }
                    *arguments = compressed_args;
                }
                ContentItem::ToolResult {
                    tool_call_id,
                    name,
                    content,
                    ..
                } => {
                    if idx >= protect_from {
                        continue;
                    }
                    let Some(rule) = TOOLRESULT_COMPACTION_RULES.get(name.as_str()) else {
                        continue;
                    };
                    let Some(args) = call_args.get(tool_call_id) else {
                        continue;
                    };
                    let replacement = rule
                        .replace(
                            "{file_path}",
                            args.get("file_path")
                                .or_else(|| args.get("path"))
                                .and_then(Value::as_str)
                                .unwrap_or("unknown"),
                        )
                        .replace(
                            "{query}",
                            args.get("query")
                                .and_then(Value::as_str)
                                .unwrap_or("unknown"),
                        );
                    *content = replacement;
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::ToolResultStatus;
    use serde_json::json;

    #[test]
    fn compacts_known_tool_results_but_preserves_unknown_tools() {
        let mut request = LlmRequest {
            instructions: Vec::new(),
            contents: vec![
                ContentItem::ToolCall(ToolCall {
                    tool_call_id: "read-1".to_string(),
                    name: "read_file".to_string(),
                    arguments: json!({"file_path": "notes.txt"}),
                }),
                ContentItem::ToolResult {
                    tool_call_id: "read-1".to_string(),
                    name: "read_file".to_string(),
                    status: ToolResultStatus::Success,
                    content: "large file contents".to_string(),
                },
                ContentItem::ToolResult {
                    tool_call_id: "other-1".to_string(),
                    name: "custom_tool".to_string(),
                    status: ToolResultStatus::Success,
                    content: "custom output".to_string(),
                },
            ],
            ..Default::default()
        };

        Compaction { keep_recent: 1 }.apply(&mut request);

        let ContentItem::ToolResult { content, .. } = &request.contents[1] else {
            panic!("expected a tool result");
        };
        assert!(content.contains("notes.txt"));
        let ContentItem::ToolResult { content, .. } = &request.contents[2] else {
            panic!("expected a tool result");
        };
        assert_eq!(content, "custom output");
    }
}
