use async_openai::types::chat::{
    ChatCompletionRequestMessage, CreateChatCompletionRequestArgs, ResponseFormat, ResponseFormatJsonSchema,
};

use crate::model::ActionPlan;

pub async fn chat_complete_structed(
    model: &str,
    system_prompt: Option<&str>,
    user_prompt: &str,
) -> anyhow::Result<ActionPlan> {
    let client = async_openai::Client::new();
    let mut messages = Vec::new();

    if let Some(system_prompt) = system_prompt {
        messages.push(ChatCompletionRequestMessage::System(system_prompt.into()));
    }

    messages.push(ChatCompletionRequestMessage::User(user_prompt.into()));

    let schema_json = schemars::schema_for!(ActionPlan).as_value().clone();
    let format_setting = ResponseFormat::JsonSchema {
        json_schema: ResponseFormatJsonSchema{
            description: Some("The response should be a JSON object that conforms to the ActionPlan schema.".to_string()),
            name: "action_plan".to_string(),
            schema: schema_json,
            strict: Some(true),
        },
    };

    let request = CreateChatCompletionRequestArgs::default()
        .model(model)
        .messages(messages)
        .response_format(format_setting)
        .build()?;
    let response = client.chat().create(request).await?;

    tracing::info!("Response: {response:#?}");

    let plan = response
        .choices
        .into_iter()
        .next()
        .and_then(|choice| choice.message.content)
        .ok_or_else(|| anyhow::anyhow!("No content found in response"))
        .and_then(|s|serde_json::from_str::<ActionPlan>(&s).map_err(|e| anyhow::anyhow!("Failed to parse JSON: {}", e)))?;

    Ok(plan)
}