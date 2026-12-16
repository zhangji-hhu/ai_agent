//! 长期记忆（long-term memory）：把一次任务的解题过程提炼成结构化的
//! `TaskMemory`，存入 SQLite，并在后续遇到相似问题时按语义相似度召回。
//!
//! 模块分工：
//! - [`task_memory`]：`TaskMemory` / `DuplicateCheckResult` 数据结构；
//! - [`prompt`]：记忆抽取与查重所用的 prompt 模板；
//! - [`store`]：基于 `rusqlite` 的持久化与余弦相似度排序；
//! - [`manager`]：串联“抽取 -> embedding -> 查重 -> 落库”与检索流程。

pub mod manager;
pub mod prompt;
pub mod store;
pub mod task_memory;
