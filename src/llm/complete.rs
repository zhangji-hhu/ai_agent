use async_openai::types::chat::{
    ChatCompletionMessageToolCalls, ChatCompletionRequestAssistantMessageArgs,
    ChatCompletionRequestMessage, ChatCompletionRequestToolMessageArgs, ChatCompletionTools,
    CreateChatCompletionRequestArgs,
};

use crate::tools::calculator::execute::{CalculatorArgs, calculator};
use  crate::tools::web_search::execute::{WebSearchArgs, search_web};

pub async fn chat_complete(
    model: &str,
    system_prompt: Option<&str>, 
    user_prompt: &str,
    tools: Vec<ChatCompletionTools>
) -> anyhow::Result<String> {
    let client = async_openai::Client::new();
    let mut messages = Vec::new();

    if let Some(system_prompt) = system_prompt {
        messages.push(ChatCompletionRequestMessage::System(system_prompt.into()));
    }

    messages.push(ChatCompletionRequestMessage::User(user_prompt.into()));

    let request = CreateChatCompletionRequestArgs::default()
        .model(model)
        .messages(messages.clone())
        .tools(tools.clone())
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
        messages.push(
            ChatCompletionRequestMessage::Assistant(
                ChatCompletionRequestAssistantMessageArgs::default()
                    .tool_calls(tool_calls.clone())
                    .build()?
            )
        );
        for tool_call in tool_calls {
            tracing::info!("Tool call: {tool_call:#?}");
            match tool_call {
                ChatCompletionMessageToolCalls::Function(function_call) => {
                    let function_name = &function_call.function.name;
                    let arguments = &function_call.function.arguments;
                    tracing::info!("Function call: name={function_name}, arguments={arguments}");

                    if function_name == "calculator" {
                        let args : CalculatorArgs = serde_json::from_str(arguments)
                            .map_err(|e| anyhow::anyhow!("Failed to parse arguments JSON: {}", e))?;
                        let result = calculator(&args.operator, args.first_number, args.second_number);

                        let tool_result = match result {
                            Ok(cal_result) => cal_result.to_string(),
                            Err(e) => format!("Error: {}", e),
                        };

                        tracing::info!("Calculator result: {tool_result:#?}");

                        messages.push(
                            ChatCompletionRequestMessage::Tool(
                                ChatCompletionRequestToolMessageArgs::default()
                                    .tool_call_id(function_call.id.clone())
                                    .content(tool_result)
                                    .build()?
                            )
                        );
                    } else if function_name == "web_search" {
                        let args: WebSearchArgs = serde_json::from_str(arguments)?;
                        let output = search_web(args).await?;
                        let tool_result = serde_json::to_string(&output)?;
                        messages.push(
                            ChatCompletionRequestMessage::Tool(
                                ChatCompletionRequestToolMessageArgs::default()
                                    .tool_call_id(function_call.id.clone())
                                    .content(tool_result)
                                    .build()?
                            )
                        );
                    }
                }
                _ => {
                    tracing::warn!("Unsupported tool call: {tool_call:#?}");    
                }
            }
        }

        let request = CreateChatCompletionRequestArgs::default()
            .model(model)
            .messages(messages.clone())
            .tools(tools.clone())
            .build()?;
        let response = client.chat().create(request).await?;

        let content = response
            .choices
            .into_iter()
            .next()
            .and_then(|choice| choice.message.content)
            .ok_or_else(|| anyhow::anyhow!("No content found in response"))?;

        return Ok(content);
    }

    


    let content = message
        .content
        .ok_or_else(|| anyhow::anyhow!("No content found in response"))?;
    Ok(content)
} 