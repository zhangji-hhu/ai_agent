use async_openai::{
    config::OpenAIConfig,
    types::chat::{
        ChatCompletionToolChoiceOption, CreateChatCompletionRequestArgs,
        CreateChatCompletionResponse, ReasoningEffort, ToolChoiceOptions,
    },
};
use backon::{ExponentialBuilder, Retryable};

use crate::agent::{
    llm_request::{LlmRequest, ToolChoice},
    model::Agent,
};

impl Agent {
    pub async fn think(
        &self,
        client: &async_openai::Client<OpenAIConfig>,
        llm_request: LlmRequest,
    ) -> anyhow::Result<CreateChatCompletionResponse> {
        let messages = llm_request.build_message()?;
        let tool_choice = match llm_request.tool_choice {
            ToolChoice::Auto => ChatCompletionToolChoiceOption::Mode(ToolChoiceOptions::Auto),
            ToolChoice::Required => ChatCompletionToolChoiceOption::Mode(ToolChoiceOptions::Required),
        };
        let request = CreateChatCompletionRequestArgs::default()
            .model(self.model.clone())
            .max_tokens(2048u32)
            // DeepSeek 默认开启思考模式；带 tools 时必须回传 reasoning_content，
            // 而 async-openai 不支持该字段。用 reasoning_effort=none 关闭思考模式。
            .reasoning_effort(ReasoningEffort::None)
            .tools(self.tool_definitions())
            .tool_choice(tool_choice)
            .messages(messages)
            .build()?;

        let response = (|| async { client.chat().create(request.clone()).await })
            .retry(ExponentialBuilder::default().with_max_times(3))
            .await?;

        Ok(response)
    }
}
