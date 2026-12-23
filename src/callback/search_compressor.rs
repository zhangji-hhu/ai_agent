use async_openai::types::chat::ChatCompletionMessageToolCall;

use crate::{
    agent::{ExecutionContext, callback::AfterToolCallback},
    knowledge::{chunk::fixed_length_chunking, search::vector_search},
    tools::web_search::execute::WebSearchArgs,
};

const COMPRESS_THRESHOLD: usize = 2000;
const CHUNK_SIZE: usize = 500;
const CHUNK_OVERLAP: usize = 50;
const TOP_K: usize = 3;

pub struct SearchCompressorCallback;

#[async_trait::async_trait]
impl AfterToolCallback for SearchCompressorCallback {
    async fn call(
        &self,
        _context: &ExecutionContext,
        tool_call: &ChatCompletionMessageToolCall,
        tool_result: &str,
    ) -> Option<String> {
        if tool_call.function.name != "web_search" {
            return None;
        }
        if tool_result.len() < COMPRESS_THRESHOLD {
            return None;
        }

        let args: WebSearchArgs = serde_json::from_str(&tool_call.function.arguments).ok()?;

        let chunks = fixed_length_chunking(tool_result, CHUNK_SIZE, CHUNK_OVERLAP);
        if chunks.is_empty() {
            return None;
        }

        tracing::info!(
            "🔍 Compressing web_search result: {} chars → chunking into {} pieces...",
            tool_result.len(),
            chunks.len(),
        );

        match vector_search(&args.query, &chunks, TOP_K).await {
            Ok(hits) => {
                let compressed = hits
                    .into_iter()
                    .map(|hit| hit.text)
                    .collect::<Vec<_>>()
                    .join("\n\n");
                tracing::info!(
                    "✅ Compression complete: {} chars → {} chars (top {} of {} chunks)",
                    tool_result.len(),
                    compressed.len(),
                    TOP_K,
                    chunks.len(),
                );
                Some(compressed)
            }
            Err(err) => {
                tracing::warn!("Search compression skipped: {err}");
                None
            }
        }
    }
}
