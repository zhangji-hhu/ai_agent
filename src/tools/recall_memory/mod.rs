pub mod execute;
pub use execute::RecallMemoryTool;

use crate::agent::ExecutionContext;
use crate::tools::Tool;
use serde_json::{Value, json};

#[async_trait::async_trait]
impl Tool for RecallMemoryTool {
    fn name(&self) -> &str {
        "recall_memory"
    }

    fn description(&self) -> &str {
        "搜索过往的解题记录，用于检查是否遇到过类似的问题"
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": { "type": "string", "description": "要搜索的问题描述" }
            },
            "required": ["query"]
        })
    }

    async fn execute(
        &self,
        args_json: &str,
        _context: &ExecutionContext,
    ) -> anyhow::Result<String> {
        let args: Value = serde_json::from_str(args_json)?;
        let query = args
            .get("query")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("missing required string argument: query"))?;
        if query.trim().is_empty() {
            anyhow::bail!("query must not be empty");
        }

        let memories = self.memory_manager.search(query, 3).await?;
        if memories.is_empty() {
            return Ok(String::new());
        }

        Ok(Self::format_memories(&memories))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constant::{DEEPSEEK_V4_PRO, QIANWEN_EMBEDDING};
    use crate::memory::manager::TaskMemoryManager;
    use crate::tools::Tool;
    use serde_json::json;
    use std::sync::Arc;

    fn tool() -> RecallMemoryTool {
        let manager = TaskMemoryManager::new(":memory:", DEEPSEEK_V4_PRO, QIANWEN_EMBEDDING)
            .expect("in-memory memory manager should open");
        RecallMemoryTool::new(Arc::new(manager))
    }

    #[test]
    fn metadata_matches_tool_contract() {
        let tool = tool();

        assert_eq!(tool.name(), "recall_memory");
        assert_eq!(
            tool.description(),
            "搜索过往的解题记录，用于检查是否遇到过类似的问题"
        );
        assert_eq!(
            tool.parameters(),
            json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "要搜索的问题描述" }
                },
                "required": ["query"]
            })
        );
    }

    fn context() -> crate::agent::ExecutionContext {
        crate::agent::ExecutionContext::new(crate::session::model::Session::new(
            "test-session".to_string(),
            None,
        ))
    }

    #[tokio::test]
    async fn execute_rejects_invalid_arguments_before_searching() {
        let tool = tool();

        let err = tool
            .execute("not json", &context())
            .await
            .expect_err("invalid args_json should fail to parse");

        assert!(
            err.to_string().contains("line 1"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn execute_rejects_missing_wrong_or_empty_query_before_searching() {
        let tool = tool();

        for (args, expected) in [
            ("{}", "missing required string argument: query"),
            (
                r#"{"query": 123}"#,
                "missing required string argument: query",
            ),
            (r#"{"query": "   "}"#, "query must not be empty"),
        ] {
            let err = tool
                .execute(args, &context())
                .await
                .expect_err("invalid query should fail before searching");
            assert!(
                err.to_string().contains(expected),
                "args {args}: unexpected error: {err}"
            );
        }
    }
}
