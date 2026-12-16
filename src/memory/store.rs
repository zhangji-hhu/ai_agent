use std::sync::{Mutex, MutexGuard};

use rusqlite::Connection;

use crate::{knowledge::search::cosine_similarity, memory::task_memory::TaskMemory};

/// 长期记忆的 SQLite 存储。
///
/// 用 `Mutex` 包裹 `rusqlite::Connection`：`Connection` 内部用 `RefCell`
/// 做单线程可变性，本身不满足 `Sync`，而 `TaskMemoryManager` 会被放进
/// `Arc` 供多线程 runtime 共享（`Tool` trait 要求 `Send + Sync`）。
/// `Mutex<T>` 在 `T: Send` 时自动满足 `Sync`，`Connection` 本身是 `Send`
/// 的，所以包一层之后整个 store（以及持有它的 manager）即可安全共享。
pub struct TaskMemoryStore {
    conn: Mutex<Connection>,
}

impl TaskMemoryStore {
    /// 打开（或创建）指定路径的 SQLite 数据库并初始化表结构。
    ///
    /// 传入 `":memory:"` 会得到不落盘的临时库，方便单元测试。
    pub fn open(path: &str) -> anyhow::Result<Self> {
        let conn = Connection::open(path)?;
        Self::init_schema(&conn)?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    /// 建表（幂等）。`is_correct` 以 INTEGER 0/1 存储；`embedding` 以
    /// JSON 文本存储，这样不依赖 SQLite 向量扩展也能持久化向量。
    pub fn init_schema(conn: &Connection) -> anyhow::Result<()> {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS task_memories (
                id TEXT PRIMARY KEY,
                task_summary TEXT NOT NULL,
                approach TEXT NOT NULL,
                final_answer TEXT NOT NULL,
                is_correct INTEGER NOT NULL,
                error_analysis TEXT,
                embedding_text TEXT NOT NULL,
                embedding TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );",
        )?;
        Ok(())
    }

    /// 获取连接锁。若持锁线程曾经 panic 导致锁被 poison，返回错误而不是
    /// 继续 panic，让上层能按普通失败处理（记录日志 / 返回 Err）。
    fn lock_conn(&self) -> anyhow::Result<MutexGuard<'_, Connection>> {
        self.conn
            .lock()
            .map_err(|_| anyhow::anyhow!("task memory store mutex poisoned"))
    }

    /// 写入一条记忆及其 embedding 向量。`id` 由调用方生成（UUID v4）。
    pub fn add(&self, id: &str, memory: &TaskMemory, embedding: &[f32]) -> anyhow::Result<()> {
        let embedding_json = serde_json::to_string(embedding)?;
        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT INTO task_memories
                 (id, task_summary, approach, final_answer, is_correct, error_analysis, embedding_text, embedding, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            rusqlite::params![
                id,
                &memory.task_summary,
                &memory.approach,
                &memory.final_answer,
                memory.is_correct as i64,
                &memory.error_analysis,
                memory.to_embedding_text(),
                embedding_json,
                chrono::Utc::now().timestamp(),
            ],
        )?;
        Ok(())
    }

    /// 库里是否没有任何记忆。
    ///
    /// 供检索路径在空库时短路：首次启动/还没存过记忆时，不需要为了一个
    /// 必然为空的查询去调用 embedding API。
    pub fn is_empty(&self) -> anyhow::Result<bool> {
        let conn = self.lock_conn()?;
        let count: i64 =
            conn.query_row("SELECT COUNT(*) FROM task_memories", [], |row| row.get(0))?;
        Ok(count == 0)
    }

    /// 按余弦相似度从高到低返回最相关的 `top_k` 条记忆。
    ///
    /// - `top_k == 0` 直接返回空，不触碰数据库；
    /// - 空库返回空；
    /// - 单条 embedding JSON 损坏时告警并跳过该行，不影响其余记忆召回；
    /// - 锁被 poison 时返回错误（见 [`Self::lock_conn`]）。
    pub fn query(&self, query_embedding: &[f32], top_k: usize) -> anyhow::Result<Vec<TaskMemory>> {
        if top_k == 0 {
            return Ok(Vec::new());
        }

        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT task_summary, approach, final_answer, is_correct, error_analysis, embedding
             FROM task_memories",
        )?;

        let raw_rows: Vec<(TaskMemory, String)> = stmt
            .query_map([], |row| {
                let is_correct: i64 = row.get(3)?;
                Ok((
                    TaskMemory {
                        task_summary: row.get(0)?,
                        approach: row.get(1)?,
                        final_answer: row.get(2)?,
                        is_correct: is_correct != 0,
                        error_analysis: row.get(4)?,
                    },
                    row.get::<_, String>(5)?,
                ))
            })?
            .collect::<Result<Vec<_>, _>>()?;

        let mut scored: Vec<(f32, TaskMemory)> = Vec::with_capacity(raw_rows.len());
        for (memory, embedding_json) in raw_rows {
            match serde_json::from_str::<Vec<f32>>(&embedding_json) {
                Ok(embedding) => {
                    let similarity = cosine_similarity(query_embedding, &embedding);
                    scored.push((similarity, memory));
                }
                Err(err) => {
                    tracing::warn!(
                        "skip task memory with corrupted embedding json: task_summary={:?}, error={err}",
                        memory.task_summary
                    );
                }
            }
        }

        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored.truncate(top_k);

        Ok(scored.into_iter().map(|(_, memory)| memory).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_memory(summary: &str) -> TaskMemory {
        TaskMemory {
            task_summary: summary.to_string(),
            approach: "used calculator".to_string(),
            final_answer: "42".to_string(),
            is_correct: true,
            error_analysis: None,
        }
    }

    #[test]
    fn store_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<TaskMemoryStore>();
    }

    #[test]
    fn init_schema_is_idempotent() -> anyhow::Result<()> {
        let conn = Connection::open_in_memory()?;
        TaskMemoryStore::init_schema(&conn)?;
        TaskMemoryStore::init_schema(&conn)?;
        Ok(())
    }

    #[test]
    fn add_and_query_roundtrip() -> anyhow::Result<()> {
        let store = TaskMemoryStore::open(":memory:")?;
        let memory = sample_memory("圆的面积怎么算");

        store.add("mem-1", &memory, &[1.0, 0.0, 0.0])?;

        let results = store.query(&[1.0, 0.0, 0.0], 5)?;
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].task_summary, "圆的面积怎么算");
        assert_eq!(results[0].approach, "used calculator");
        assert_eq!(results[0].final_answer, "42");
        assert!(results[0].is_correct);
        assert_eq!(results[0].error_analysis, None);
        Ok(())
    }

    #[test]
    fn query_orders_by_descending_similarity_and_respects_top_k() -> anyhow::Result<()> {
        let store = TaskMemoryStore::open(":memory:")?;
        // 故意打乱写入顺序，确认排序依据是相似度而不是插入顺序。
        store.add("far", &sample_memory("无关问题"), &[0.0, 1.0, 0.0])?;
        store.add("near", &sample_memory("最相关问题"), &[1.0, 0.0, 0.0])?;
        store.add("mid", &sample_memory("较相关问题"), &[0.8, 0.6, 0.0])?;

        let query = [1.0, 0.0, 0.0];

        let top_two = store.query(&query, 2)?;
        let top_two_summaries: Vec<&str> = top_two
            .iter()
            .map(|memory| memory.task_summary.as_str())
            .collect();
        assert_eq!(top_two_summaries, vec!["最相关问题", "较相关问题"]);

        let all = store.query(&query, 10)?;
        let all_summaries: Vec<&str> = all
            .iter()
            .map(|memory| memory.task_summary.as_str())
            .collect();
        assert_eq!(all_summaries, vec!["最相关问题", "较相关问题", "无关问题"]);
        Ok(())
    }

    #[test]
    fn query_on_empty_store_returns_empty() -> anyhow::Result<()> {
        let store = TaskMemoryStore::open(":memory:")?;
        assert!(store.is_empty()?);
        let results = store.query(&[1.0, 0.0], 5)?;
        assert!(results.is_empty());
        Ok(())
    }

    #[test]
    fn is_empty_becomes_false_after_add() -> anyhow::Result<()> {
        let store = TaskMemoryStore::open(":memory:")?;
        assert!(store.is_empty()?);

        store.add("mem-1", &sample_memory("任意问题"), &[1.0, 0.0])?;
        assert!(!store.is_empty()?);
        Ok(())
    }

    #[test]
    fn query_with_zero_top_k_returns_empty_even_with_data() -> anyhow::Result<()> {
        let store = TaskMemoryStore::open(":memory:")?;
        store.add("mem-1", &sample_memory("任意问题"), &[1.0, 0.0])?;

        assert!(store.query(&[1.0, 0.0], 0)?.is_empty());
        Ok(())
    }

    #[test]
    fn error_analysis_some_roundtrips_with_incorrect_flag() -> anyhow::Result<()> {
        let store = TaskMemoryStore::open(":memory:")?;
        let memory = TaskMemory {
            task_summary: "圆的周长怎么算".to_string(),
            approach: "误用面积公式 πr²".to_string(),
            final_answer: "78.54".to_string(),
            is_correct: false,
            error_analysis: Some("把面积公式当成了周长公式，应该用 2πr".to_string()),
        };

        store.add("mem-wrong", &memory, &[0.0, 1.0])?;

        let results = store.query(&[0.0, 1.0], 1)?;
        assert_eq!(results.len(), 1);
        assert!(!results[0].is_correct);
        assert_eq!(
            results[0].error_analysis.as_deref(),
            Some("把面积公式当成了周长公式，应该用 2πr")
        );
        Ok(())
    }

    #[test]
    fn query_skips_rows_with_corrupted_embedding_json() -> anyhow::Result<()> {
        let store = TaskMemoryStore::open(":memory:")?;
        store.add("valid", &sample_memory("有效记忆"), &[1.0, 0.0])?;
        {
            let conn = store.conn.lock().expect("lock fresh store");
            conn.execute(
                "INSERT INTO task_memories
                     (id, task_summary, approach, final_answer, is_correct, error_analysis, embedding_text, embedding, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                rusqlite::params![
                    "broken",
                    "损坏记忆",
                    "x",
                    "y",
                    1i64,
                    None::<String>,
                    "Task: 损坏记忆",
                    "not-valid-json",
                    0i64,
                ],
            )?;
        }

        let results = store.query(&[1.0, 0.0], 5)?;
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].task_summary, "有效记忆");
        Ok(())
    }

    #[test]
    fn poisoned_mutex_returns_error_instead_of_panicking() -> anyhow::Result<()> {
        let store = TaskMemoryStore::open(":memory:")?;

        // 故意在持锁时 panic，把 Mutex 置为 poisoned 状态。
        let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = store.conn.lock().expect("lock before poisoning");
            panic!("intentional panic to poison the mutex");
        }));
        assert!(poisoned.is_err(), "panic should have been caught");

        let add_err = store
            .add("mem-1", &sample_memory("任意问题"), &[1.0, 0.0])
            .expect_err("add should fail on poisoned mutex");
        assert!(
            add_err.to_string().contains("poisoned"),
            "unexpected add error: {add_err}"
        );

        let query_err = store
            .query(&[1.0, 0.0], 1)
            .expect_err("query should fail on poisoned mutex");
        assert!(
            query_err.to_string().contains("poisoned"),
            "unexpected query error: {query_err}"
        );

        Ok(())
    }
}
