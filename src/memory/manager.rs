use uuid::Uuid;

use crate::{
    agent::{ContentItem, Event},
    knowledge::embed::embed_text,
    llm::ask::ask_structured,
    memory::{
        prompt::{
            DUPLICATE_CHECK_PROMPT, MULTI_TURN_EXTRACTION_GUIDANCE, TASK_MEMORY_EXTRACTION_PROMPT,
        },
        store::TaskMemoryStore,
        task_memory::{DuplicateCheckResult, TaskMemory},
    },
};

/// 长期记忆管理器：编排“抽取 -> embedding -> 查重 -> 落库”的写入流程，
/// 以及“embedding -> 余弦相似度召回”的检索流程。
///
/// 内部的 [`TaskMemoryStore`] 已用 `Mutex` 保证 `Send + Sync`，所以本类型
/// 也可以直接放进 `Arc` 跨任务共享（`RecallMemoryTool` 与自动注入回调
/// 就是这么用的）。
pub struct TaskMemoryManager {
    store: TaskMemoryStore,
    chat_model: String,
    embedding_model: String,
}

impl TaskMemoryManager {
    /// 打开（或创建）`db_path` 对应的记忆数据库。
    pub fn new(
        db_path: &str,
        chat_model: impl Into<String>,
        embedding_model: impl Into<String>,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            store: TaskMemoryStore::open(db_path)?,
            chat_model: chat_model.into(),
            embedding_model: embedding_model.into(),
        })
    }

    /// 从一次任务的执行历史中提炼记忆并尝试落库。
    ///
    /// 返回 `Ok(Some(id))` 表示新记忆已写入；`Ok(None)` 表示跳过，可能原因：
    /// 执行历史为空、抽取失败（告警后跳过）、或查重判定为重复。
    /// embedding / 存储等基础设施错误会向上返回 `Err`，由调用方决定如何处理。
    pub async fn save(&self, events: &[Event]) -> anyhow::Result<Option<String>> {
        let execution_history = Self::format_execution_history(events);
        // 没有任何可读内容时没必要花一次 LLM 调用；也避免把空记录当成
        // 记忆抽取失败反复告警。
        if execution_history.trim().is_empty() {
            tracing::debug!("skip task memory extraction: execution history is empty");
            return Ok(None);
        }

        // 多轮上下文（例如“上一轮答错，这一轮用户纠正”）需要额外提示，
        // 让模型聚焦最新一轮，同时保留被纠正的原始尝试。
        let multi_turn = Self::count_user_turns(events) > 1;
        let memory = match self.extract_memory(&execution_history, multi_turn).await {
            Ok(memory) => memory,
            Err(err) => {
                tracing::warn!("task memory extraction failed, skip saving: {err:#}");
                return Ok(None);
            }
        };

        let embedding = embed_text(&memory.to_embedding_text(), &self.embedding_model).await?;
        let similar = self.store.query(&embedding, 3)?;

        // 库里没有相似记忆时不需要问模型；有候选时再让模型判断是否重复。
        if !similar.is_empty() && self.is_duplicate(&memory, &similar).await {
            tracing::debug!("task memory judged duplicate, skip saving");
            return Ok(None);
        }

        let memory_id = Uuid::new_v4().to_string();
        self.store.add(&memory_id, &memory, &embedding)?;
        Ok(Some(memory_id))
    }

    /// 语义检索与 `query` 最相关的 `top_k` 条历史记忆。
    ///
    /// `top_k == 0`、查询词为空或库还是空的时候直接返回空，避免无意义的
    /// embedding 请求（例如首次启动、还没有任何记忆时）。
    pub async fn search(&self, query: &str, top_k: usize) -> anyhow::Result<Vec<TaskMemory>> {
        if top_k == 0 || query.trim().is_empty() {
            return Ok(Vec::new());
        }
        if self.store.is_empty()? {
            return Ok(Vec::new());
        }

        let embedding = embed_text(query, &self.embedding_model).await?;
        self.store.query(&embedding, top_k)
    }

    /// 调用聊天模型从执行历史中抽取 `TaskMemory`。
    async fn extract_memory(
        &self,
        execution_history: &str,
        multi_turn: bool,
    ) -> anyhow::Result<TaskMemory> {
        let prompt = Self::build_extraction_prompt(execution_history, multi_turn);
        ask_structured::<TaskMemory>(&self.chat_model, &prompt).await
    }

    /// 让聊天模型判断新记忆是否与已有记忆重复。
    ///
    /// 查重只是“尽量省一次写入”的优化：模型调用失败时告警并按“不重复”
    /// 处理，确保记忆不会因为查重环节的偶发失败而丢失。
    async fn is_duplicate(&self, new_memory: &TaskMemory, existing: &[TaskMemory]) -> bool {
        let prompt = Self::build_duplicate_check_prompt(new_memory, existing);
        match ask_structured::<DuplicateCheckResult>(&self.chat_model, &prompt).await {
            Ok(result) => result.is_duplicate(),
            Err(err) => {
                tracing::warn!("task memory duplicate check failed, proceeding to store: {err:#}");
                false
            }
        }
    }

    fn build_extraction_prompt(execution_history: &str, multi_turn: bool) -> String {
        let prompt =
            TASK_MEMORY_EXTRACTION_PROMPT.replace("{execution_history}", execution_history);
        if !multi_turn {
            return prompt;
        }

        // 把多轮聚焦说明插在字段说明之前，和示例/实验中验证过的顺序一致。
        prompt.replace(
            "Fill in each field precisely:",
            &format!("{MULTI_TURN_EXTRACTION_GUIDANCE}\n\nFill in each field precisely:"),
        )
    }

    /// 统计事件流里有多少条用户消息（用于判断是否需要多轮抽取提示）。
    fn count_user_turns(events: &[Event]) -> usize {
        events
            .iter()
            .flat_map(|event| &event.content)
            .filter(|item| matches!(item, ContentItem::Message { role, .. } if role == "user"))
            .count()
    }

    fn build_duplicate_check_prompt(new_memory: &TaskMemory, existing: &[TaskMemory]) -> String {
        let existing_texts: Vec<String> = existing
            .iter()
            .map(Self::format_memory_for_duplicate_check)
            .collect();
        let new_text = Self::format_memory_for_duplicate_check(new_memory);

        DUPLICATE_CHECK_PROMPT
            .replace("{existing_memories}", &existing_texts.join("\n"))
            .replace("{new_memory}", &new_text)
    }

    /// 查重时只给模型看“问题 + 方法 + 是否正确”，足够判断是否重复，
    /// 又不至于把完整答案和分析塞进 prompt。
    fn format_memory_for_duplicate_check(memory: &TaskMemory) -> String {
        format!(
            "task_summary: {}, approach: {}, is_correct: {}",
            memory.task_summary, memory.approach, memory.is_correct
        )
    }

    /// 把事件流拍平成给抽取模型看的纯文本。
    ///
    /// - `Message` -> `[role]: content`
    /// - `ToolCall` -> `[Tool Call]: name(arguments)`
    /// - `ToolResult` -> `[Tool Result]: name -> preview`，其中工具结果可能
    ///   很长，只保留前 500 个字符作为预览，避免 prompt 爆炸。
    fn format_execution_history(events: &[Event]) -> String {
        let mut lines = Vec::new();
        for event in events {
            for item in &event.content {
                match item {
                    ContentItem::Message { role, content } => {
                        lines.push(format!("[{role}]: {content}"));
                    }
                    ContentItem::ToolCall(call) => {
                        lines.push(format!("[Tool Call]: {}({})", call.name, call.arguments));
                    }
                    ContentItem::ToolResult { name, content, .. } => {
                        let preview: String = content.chars().take(500).collect();
                        lines.push(format!("[Tool Result]: {name} -> {preview}"));
                    }
                }
            }
        }

        lines.join("\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::event::{ToolCall, ToolResultStatus};

    fn sample_event(content: Vec<ContentItem>) -> Event {
        Event::new("exec-1", "user", content)
    }

    fn sample_memory(summary: &str, approach: &str, is_correct: bool) -> TaskMemory {
        TaskMemory {
            task_summary: summary.to_string(),
            approach: approach.to_string(),
            final_answer: "42".to_string(),
            is_correct,
            error_analysis: None,
        }
    }

    /// 指向内存库的 manager：不落盘，也不会在构造阶段访问网络。
    fn test_manager() -> anyhow::Result<TaskMemoryManager> {
        TaskMemoryManager::new(":memory:", "test-chat-model", "test-embedding-model")
    }

    #[test]
    fn manager_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<TaskMemoryManager>();
    }

    #[test]
    fn format_execution_history_renders_all_content_kinds() {
        let events = vec![sample_event(vec![
            ContentItem::Message {
                role: "user".to_string(),
                content: "帮我算一下 1+1".to_string(),
            },
            ContentItem::ToolCall(ToolCall {
                tool_call_id: "call-1".to_string(),
                name: "calculator".to_string(),
                arguments: serde_json::json!({"expr": "1+1"}),
            }),
            ContentItem::ToolResult {
                tool_call_id: "call-1".to_string(),
                name: "calculator".to_string(),
                status: ToolResultStatus::Success,
                content: "2".to_string(),
            },
            ContentItem::Message {
                role: "assistant".to_string(),
                content: "答案是 2".to_string(),
            },
        ])];

        let text = TaskMemoryManager::format_execution_history(&events);

        assert_eq!(
            text,
            "[user]: 帮我算一下 1+1\n\
             [Tool Call]: calculator({\"expr\":\"1+1\"})\n\
             [Tool Result]: calculator -> 2\n\
             [assistant]: 答案是 2"
        );
    }

    #[test]
    fn format_execution_history_flattens_multiple_events_in_order() {
        let events = vec![
            sample_event(vec![ContentItem::Message {
                role: "user".to_string(),
                content: "第一问".to_string(),
            }]),
            sample_event(vec![ContentItem::Message {
                role: "assistant".to_string(),
                content: "第一答".to_string(),
            }]),
        ];

        assert_eq!(
            TaskMemoryManager::format_execution_history(&events),
            "[user]: 第一问\n[assistant]: 第一答"
        );
    }

    #[test]
    fn format_execution_history_truncates_tool_result_to_500_chars() {
        // 用多字节字符验证是按 char 而不是按字节截断。
        let long_content = "字".repeat(600);
        let events = vec![sample_event(vec![ContentItem::ToolResult {
            tool_call_id: "call-1".to_string(),
            name: "read_file".to_string(),
            status: ToolResultStatus::Success,
            content: long_content,
        }])];

        let text = TaskMemoryManager::format_execution_history(&events);

        let preview = text
            .strip_prefix("[Tool Result]: read_file -> ")
            .expect("tool result line should keep its prefix");
        assert_eq!(preview.chars().count(), 500);
        assert!(preview.starts_with(&"字".repeat(500)));
        assert!(!text.contains(&"字".repeat(501)));
    }

    #[test]
    fn format_execution_history_is_empty_without_events_or_content() {
        assert!(TaskMemoryManager::format_execution_history(&[]).is_empty());
        assert!(TaskMemoryManager::format_execution_history(&[sample_event(vec![])]).is_empty());
    }

    #[test]
    fn build_extraction_prompt_substitutes_execution_history() {
        let history = "[user]: 圆的面积怎么算\n[assistant]: 78.54";

        let prompt = TaskMemoryManager::build_extraction_prompt(history, false);

        assert!(prompt.contains(&format!(
            "<execution_history>\n{history}\n</execution_history>"
        )));
        assert!(!prompt.contains("{execution_history}"));
        assert!(!prompt.contains(MULTI_TURN_EXTRACTION_GUIDANCE));
    }

    #[test]
    fn build_extraction_prompt_adds_multi_turn_guidance_before_field_instructions() {
        let history = "[user]: 第一问\n[assistant]: 第一答\n[user]: 不对，应该这样算";

        let prompt = TaskMemoryManager::build_extraction_prompt(history, true);

        assert!(prompt.contains(MULTI_TURN_EXTRACTION_GUIDANCE));
        let guidance_pos = prompt
            .find(MULTI_TURN_EXTRACTION_GUIDANCE)
            .expect("guidance should be inserted");
        let fields_pos = prompt
            .find("Fill in each field precisely:")
            .expect("field instructions should exist");
        assert!(
            guidance_pos < fields_pos,
            "multi-turn guidance should appear before field instructions"
        );
        assert!(prompt.contains(&format!(
            "<execution_history>\n{history}\n</execution_history>"
        )));
    }

    #[test]
    fn count_user_turns_only_counts_user_messages() {
        let events = vec![
            sample_event(vec![ContentItem::Message {
                role: "user".to_string(),
                content: "第一问".to_string(),
            }]),
            sample_event(vec![
                ContentItem::Message {
                    role: "assistant".to_string(),
                    content: "第一答".to_string(),
                },
                ContentItem::ToolResult {
                    tool_call_id: "call-1".to_string(),
                    name: "calculator".to_string(),
                    status: ToolResultStatus::Success,
                    content: "42".to_string(),
                },
            ]),
            sample_event(vec![ContentItem::Message {
                role: "user".to_string(),
                content: "第二问".to_string(),
            }]),
        ];

        assert_eq!(TaskMemoryManager::count_user_turns(&events), 2);
        assert_eq!(TaskMemoryManager::count_user_turns(&[]), 0);
    }

    #[test]
    fn build_duplicate_check_prompt_lists_existing_and_new_memories() {
        let existing = vec![
            sample_memory("圆的面积怎么算", "πr²", true),
            sample_memory("苹果有多少种", "查资料", true),
        ];
        let new_memory = sample_memory("圆的面积怎么算", "2πr", false);

        let prompt = TaskMemoryManager::build_duplicate_check_prompt(&new_memory, &existing);

        assert!(!prompt.contains("{existing_memories}"));
        assert!(!prompt.contains("{new_memory}"));
        assert!(prompt.contains(
            "Existing memories:\n\
             task_summary: 圆的面积怎么算, approach: πr², is_correct: true\n\
             task_summary: 苹果有多少种, approach: 查资料, is_correct: true"
        ));
        assert!(prompt.contains(
            "New memory:\n\
             task_summary: 圆的面积怎么算, approach: 2πr, is_correct: false"
        ));
    }

    #[tokio::test]
    async fn save_with_empty_events_returns_none_without_calling_llm() -> anyhow::Result<()> {
        let manager = test_manager()?;

        assert_eq!(manager.save(&[]).await?, None);
        assert_eq!(manager.save(&[sample_event(vec![])]).await?, None);
        Ok(())
    }

    #[tokio::test]
    async fn search_with_zero_top_k_returns_empty_without_embedding() -> anyhow::Result<()> {
        let manager = test_manager()?;

        assert!(manager.search("任意查询", 0).await?.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn search_with_blank_query_returns_empty_without_embedding() -> anyhow::Result<()> {
        let manager = test_manager()?;

        assert!(manager.search("", 3).await?.is_empty());
        assert!(manager.search("   \n\t", 3).await?.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn search_on_empty_store_returns_empty_without_embedding() -> anyhow::Result<()> {
        let manager = test_manager()?;

        // 测试环境没有设置 QWEN 凭据；如果这里去调 embedding API 就会失败。
        // 空库直接返回空，正好也验证了“首次启动不浪费一次 embedding 请求”。
        assert!(manager.search("圆的面积怎么算", 3).await?.is_empty());
        Ok(())
    }
}
