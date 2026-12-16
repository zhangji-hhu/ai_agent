use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// 一条长期记忆：一次解题过程的精简学习记录。
///
/// 字段语义与 [`crate::memory::prompt::TASK_MEMORY_EXTRACTION_PROMPT`] 中的
/// 说明一一对应；`is_correct` 为 `false` 时，`error_analysis` 必须写明
/// 具体错在哪里，便于后续遇到同类问题时避开同样的坑。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct TaskMemory {
    /// 用户提出的问题本身（中性描述，不包含结果）。
    pub task_summary: String,
    /// Agent 实际采用的方法 / 公式 / 工具。
    pub approach: String,
    /// Agent 最终给出的答案（或用户纠正后的答案）。
    pub final_answer: String,
    /// 回答是否正确；即使后来被纠正，只要最初答错就是 `false`。
    pub is_correct: bool,
    /// 答错时的具体错误分析；答对时为 `None`。
    pub error_analysis: Option<String>,
}

impl TaskMemory {
    /// 用于做 embedding 的文本。
    ///
    /// 只取 `task_summary`：召回阶段关心的是“是不是同一类问题”，
    /// 具体的方法和答案不应干扰向量相似度。
    pub fn to_embedding_text(&self) -> String {
        format!("Task: {}", self.task_summary)
    }
}

/// 查重模型的输出：`decision` 为 `ADD`（新信息，应存储）或 `SKIP`
/// （已有相似记忆，跳过），`reason` 是模型给出的简短理由。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct DuplicateCheckResult {
    pub decision: String,
    pub reason: String,
}

impl DuplicateCheckResult {
    /// 大小写不敏感地判断是否应跳过存储（`SKIP`）。
    ///
    /// 顺手 `trim` 掉空白，避免模型输出 `" SKIP "` 之类的边角情况被误判为
    /// 不重复。
    pub fn is_duplicate(&self) -> bool {
        self.decision.trim().eq_ignore_ascii_case("SKIP")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_memory() -> TaskMemory {
        TaskMemory {
            task_summary: "圆的面积怎么算".to_string(),
            approach: "使用公式 πr²".to_string(),
            final_answer: "78.54 平方厘米".to_string(),
            is_correct: true,
            error_analysis: None,
        }
    }

    #[test]
    fn to_embedding_text_uses_only_task_summary() {
        let memory = sample_memory();
        assert_eq!(memory.to_embedding_text(), "Task: 圆的面积怎么算");
    }

    #[test]
    fn is_duplicate_matches_skip_case_insensitively() {
        for decision in ["SKIP", "skip", "Skip", "  skip  "] {
            let result = DuplicateCheckResult {
                decision: decision.to_string(),
                reason: "same problem, same approach".to_string(),
            };
            assert!(
                result.is_duplicate(),
                "decision {decision:?} should be treated as duplicate"
            );
        }
    }

    #[test]
    fn is_duplicate_rejects_add_and_unknown_decisions() {
        for decision in ["ADD", "add", "MAYBE", ""] {
            let result = DuplicateCheckResult {
                decision: decision.to_string(),
                reason: "new information".to_string(),
            };
            assert!(
                !result.is_duplicate(),
                "decision {decision:?} should not be treated as duplicate"
            );
        }
    }

    #[test]
    fn serde_roundtrips_error_analysis() {
        let memory = TaskMemory {
            task_summary: "圆的周长怎么算".to_string(),
            approach: "误用面积公式 πr²".to_string(),
            final_answer: "78.54".to_string(),
            is_correct: false,
            error_analysis: Some("把面积公式当成了周长公式，应该用 2πr".to_string()),
        };

        let json = serde_json::to_string(&memory).expect("serialize task memory");
        let restored: TaskMemory = serde_json::from_str(&json).expect("deserialize task memory");

        assert_eq!(restored.task_summary, memory.task_summary);
        assert!(!restored.is_correct);
        assert_eq!(
            restored.error_analysis.as_deref(),
            Some("把面积公式当成了周长公式，应该用 2πr")
        );
    }
}
