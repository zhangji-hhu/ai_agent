//! 长期记忆相关 prompt 模板。
//!
//! 占位符由 `manager::TaskMemoryManager` 用 `str::replace` 填充：
//! - [`TASK_MEMORY_EXTRACTION_PROMPT`]：`{execution_history}`
//! - [`DUPLICATE_CHECK_PROMPT`]：`{existing_memories}`、`{new_memory}`
//!
//! 模型输出通过 `llm::ask::ask_structured` 按 `TaskMemory` /
//! `DuplicateCheckResult` 的 JSON Schema 严格解析，因此这里只负责
//! 交代“每个字段该怎么填”的语义，不重复描述 JSON 结构。

/// 从一次任务的执行历史中抽取一条学习记录。
///
/// 字段含义与 `task_memory::TaskMemory` 一一对应；`is_correct` 为
/// `false` 时必须给出具体的 `error_analysis`，答对时留 `null`。
pub const TASK_MEMORY_EXTRACTION_PROMPT: &str = r#"You are analyzing an agent's problem-solving record to extract a learning record.

Analyze the following execution history:

<execution_history>
{execution_history}
</execution_history>

Fill in each field precisely:
- task_summary: a short, neutral description of what the user asked — the problem itself, not the outcome.
- approach: only the method/formula/tool the agent actually used to attempt the problem. Do not describe your own analysis process, and do not mention whether it succeeded or failed here.
- final_answer: the answer the agent actually gave (or the corrected answer, if the user provided one).
- is_correct: true only if the agent's answer was correct; false if the agent made a mistake, even if it was later corrected.
- error_analysis: if is_correct is false, explain concretely what went wrong (e.g. used the wrong formula, misread the input) — this field must not be empty when is_correct is false. If is_correct is true, leave this field null.
"#;

/// 当执行历史包含多轮用户输入时追加的说明。
///
/// 终端应用会把最近两轮用户请求一起交给抽取模型：这样用户在下一轮纠正
/// 上一轮回答时，模型仍能看到原始问题和错误尝试；但普通追问又不能让模型
/// 把两件无关的任务合并成一条记忆。因此需要明确要求它聚焦最新一轮，
/// 只在“用户纠正上一轮回答”等场景下把前一轮当作上下文。
pub const MULTI_TURN_EXTRACTION_GUIDANCE: &str = r#"If the history contains more than one user turn, focus on the latest user turn. Use earlier turns only as context — for example, if the latest user message corrects an earlier answer, record that original attempt and the correction together."#;

/// 语义召回出若干相似记忆后，让模型判断新记忆是否与已有记忆重复。
///
/// 判定标准：同一问题但方法或结果不同算新信息；同一问题、同一方法、
/// 同一结果才算重复。
pub const DUPLICATE_CHECK_PROMPT: &str = r#"Compare the new memory against existing memories to determine if it's a duplicate.

Existing memories:
{existing_memories}

New memory:
{new_memory}

Respond with one of:
- ADD: This is new information that should be stored
- SKIP: Similar information already exists, no need to store

Judgment criteria:
- Same problem with different approach or different result counts as new information
- Same problem with same approach and same result is a duplicate
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extraction_prompt_has_execution_history_placeholder() {
        assert_eq!(
            TASK_MEMORY_EXTRACTION_PROMPT
                .matches("{execution_history}")
                .count(),
            1
        );
    }

    #[test]
    fn duplicate_check_prompt_has_required_placeholders() {
        assert_eq!(
            DUPLICATE_CHECK_PROMPT
                .matches("{existing_memories}")
                .count(),
            1
        );
        assert_eq!(DUPLICATE_CHECK_PROMPT.matches("{new_memory}").count(), 1);
    }
}
