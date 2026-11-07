use async_openai::types::chat::{
    ChatCompletionRequestMessage, CreateChatCompletionRequestArgs, ResponseFormat,
};
use crate::model::ActionPlan;

pub async fn chat_complete_structed_ds(
    model: &str,
    user_prompt: &str,
) -> anyhow::Result<ActionPlan> {
    let client = async_openai::Client::new();
    let mut messages = Vec::new();

    messages.push(ChatCompletionRequestMessage::User(build_system_prompt().into()));
    messages.push(ChatCompletionRequestMessage::User(user_prompt.into()));

    let format_setting = ResponseFormat::JsonObject;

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

fn build_system_prompt() -> String {
    let schema = schemars::schema_for!(ActionPlan);
    let schema_str = serde_json::to_string_pretty(&schema).unwrap();

    format!(
        r#"You are a planning assistant. Analyze the user's request and respond with a JSON object.

        The output must be valid JSON that strictly conforms to this JSON Schema:

        {schema_str}

        Rules:
        - Output ONLY the raw JSON object, no markdown fences, no explanation
        - All required fields must be present
        - `difficulty` must be exactly one of: "Easy", "Medium", "Hard"
        - `steps` must be a non-empty array
        - Respond with JSON only"#
    )
}