use crate::agent::ExecutionContext;
use crate::tools::ToolBox;
use async_openai::types::chat::{
    ChatCompletionMessageToolCalls, ChatCompletionRequestAssistantMessageArgs,
    ChatCompletionRequestMessage, ChatCompletionRequestToolMessageArgs, ChatCompletionTools,
    CreateChatCompletionRequestArgs,
};

pub async fn chat_complete(
    model: &str,
    system_prompt: Option<&str>,
    user_prompt: &str,
    tools: &ToolBox,
) -> anyhow::Result<String> {
    let context = ExecutionContext::new();

    let client = async_openai::Client::new();
    let mut messages = Vec::new();

    if let Some(system_prompt) = system_prompt {
        messages.push(ChatCompletionRequestMessage::System(system_prompt.into()));
    }

    messages.push(ChatCompletionRequestMessage::User(user_prompt.into()));

    let tool_definitions: Vec<ChatCompletionTools> = tools
        .values()
        .filter_map(|tool| tool.definition().ok())
        .collect();

    loop {
        let request = CreateChatCompletionRequestArgs::default()
            .model(model)
            .messages(messages.clone())
            .tools(tool_definitions.clone())
            .build()?;

        let response = client.chat().create(request).await?;

        tracing::info!("Response: {response:#?}");

        let message = response
            .choices
            .into_iter()
            .next()
            .ok_or_else(|| anyhow::anyhow!("No choices found in response"))?
            .message;

        if let Some(tool_calls) = &message.tool_calls {
            messages.push(ChatCompletionRequestMessage::Assistant(
                ChatCompletionRequestAssistantMessageArgs::default()
                    .tool_calls(tool_calls.clone())
                    .build()?,
            ));

            for tool_call in tool_calls {
                tracing::info!("Tool call: {tool_call:#?}");
                if let ChatCompletionMessageToolCalls::Function(function_call) = tool_call {
                    let function_name = &function_call.function.name;
                    let arguments = &function_call.function.arguments;

                    tracing::info!("Function call: name={function_name}, arguments={arguments}");

                    let tool_result = match tools.get(function_name) {
                        Some(tool) => match tool.execute(&context, arguments).await {
                            Ok(result) => {
                                tracing::info!(
                                    "Tool {} executed successfully with result: {}",
                                    function_name,
                                    result
                                );
                                result
                            }
                            Err(e) => format!("Error executing tool {}: {}", function_name, e),
                        },
                        None => format!("Tool {} not found", function_name),
                    };

                    messages.push(ChatCompletionRequestMessage::Tool(
                        ChatCompletionRequestToolMessageArgs::default()
                            .tool_call_id(function_call.id.clone())
                            .content(tool_result)
                            .build()?,
                    ));
                }
            }
        } else {
            let content = message
                .content
                .ok_or_else(|| anyhow::anyhow!("No content in final response"))?;
            return Ok(content);
        }
    }
}
