use std::sync::Arc;

use crate::memory::{manager::TaskMemoryManager, task_memory::TaskMemory};

pub struct RecallMemoryTool {
    pub memory_manager: Arc<TaskMemoryManager>,
}

impl RecallMemoryTool {
    pub fn new(memory_manager: Arc<TaskMemoryManager>) -> Self {
        Self { memory_manager }
    }

    pub fn format_memories(memories: &[TaskMemory]) -> String {
        memories
            .iter()
            .enumerate()
            .map(|(i, mem)| {
                let status = if mem.is_correct { "正确" } else { "错误" };
                let mut text = format!(
                    "[记录 {}]\n- 问题: {}\n- 方法: {}\n- 答案: {}\n- 结果: {}",
                    i + 1,
                    mem.task_summary,
                    mem.approach,
                    mem.final_answer,
                    status
                );
                if !mem.is_correct
                    && let Some(analysis) = &mem.error_analysis
                {
                    text.push_str(&format!("\n- 错误分析: {analysis}"));
                }
                text
            })
            .collect::<Vec<_>>()
            .join("\n\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn memory(is_correct: bool, error_analysis: Option<&str>) -> TaskMemory {
        TaskMemory {
            task_summary: "一个半径为 5 厘米的圆，面积是多少？".to_string(),
            approach: "使用面积公式 π × r²".to_string(),
            final_answer: "约 78.54 平方厘米".to_string(),
            is_correct,
            error_analysis: error_analysis.map(str::to_string),
        }
    }

    #[test]
    fn format_memories_renders_correct_record_without_error_analysis() {
        let text = RecallMemoryTool::format_memories(&[memory(true, Some("答对时不应输出"))]);

        assert_eq!(
            text,
            "[记录 1]\n- 问题: 一个半径为 5 厘米的圆，面积是多少？\n- 方法: 使用面积公式 π × r²\n- 答案: 约 78.54 平方厘米\n- 结果: 正确"
        );
        assert!(!text.contains("错误分析"));
    }

    #[test]
    fn format_memories_renders_wrong_record_with_error_analysis() {
        let text = RecallMemoryTool::format_memories(&[memory(false, Some("误用了周长公式 2πr"))]);

        assert!(text.starts_with("[记录 1]\n"));
        assert!(text.contains("- 结果: 错误"));
        assert!(text.contains("- 错误分析: 误用了周长公式 2πr"));
    }

    #[test]
    fn format_memories_numbers_records_and_separates_them_with_blank_line() {
        let mut second = memory(false, None);
        second.task_summary = "第二问".to_string();

        let text = RecallMemoryTool::format_memories(&[memory(true, None), second]);

        assert!(text.starts_with("[记录 1]\n"));
        assert!(text.contains("\n\n[记录 2]\n"));
        // is_correct 为 false 但 error_analysis 为 None 时，不输出“错误分析”行。
        assert!(!text.contains("错误分析"));
    }
}
