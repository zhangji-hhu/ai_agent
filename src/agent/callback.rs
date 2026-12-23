use async_openai::types::chat::ChatCompletionMessageToolCall;

use crate::agent::ExecutionContext;

#[async_trait::async_trait]
pub trait BeforeToolCallback: Send + Sync {
    async fn call(
        &self,
        context: &ExecutionContext,
        tool_call: &ChatCompletionMessageToolCall,
    ) -> Option<String>;
}

#[async_trait::async_trait]
pub trait AfterToolCallback: Send + Sync {
    async fn call(
        &self,
        context: &ExecutionContext,
        tool_call: &ChatCompletionMessageToolCall,
        tool_result: &str,
    ) -> Option<String>;
}
