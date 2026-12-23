use crate::agent::Agent;
use crate::gaia::model::GaiaOutput;
use crate::tools::ToolBox;
use async_openai::types::chat::{
    ChatCompletionRequestSystemMessageArgs, ChatCompletionRequestUserMessageArgs,
    CreateChatCompletionRequestArgs, FinishReason, ResponseFormat, ResponseFormatJsonSchema,
};
use backon::{ExponentialBuilder, Retryable};
use std::sync::Arc;
use uuid::Uuid;

pub async fn solve_problem_with_retry(
    model: &str,
    system: &str,
    prompt: &str,
) -> anyhow::Result<GaiaOutput> {
    let op = || async { solve_problem(model, system, prompt).await };
    op.retry(ExponentialBuilder::default().with_max_times(3))
        .await
}

async fn solve_problem(model: &str, system: &str, prompt: &str) -> anyhow::Result<GaiaOutput> {
    let schema = schemars::schema_for!(GaiaOutput);
    let schema_json = serde_json::to_value(&schema)?;
    let format_setting = ResponseFormat::JsonSchema {
        json_schema: ResponseFormatJsonSchema {
            description: Some("GAIA problem solving output".into()),
            name: "gaia_output".into(),
            schema: schema_json,
            strict: Some(true),
        },
    };

    let client = async_openai::Client::new();
    let mut request_builder = CreateChatCompletionRequestArgs::default();
    request_builder.model(model).messages([
        ChatCompletionRequestSystemMessageArgs::default()
            .content(system)
            .build()?
            .into(),
        ChatCompletionRequestUserMessageArgs::default()
            .content(prompt)
            .build()?
            .into(),
    ]);

    if !model.to_ascii_lowercase().starts_with("deepseek") {
        request_builder.response_format(format_setting);
    }

    let request = request_builder.build()?;

    let response = client.chat().create(request).await?;

    let choice = response
        .choices
        .into_iter()
        .next()
        .ok_or_else(|| anyhow::anyhow!("No choices in response"))?;

    if choice.finish_reason == Some(FinishReason::ContentFilter) {
        return Ok(GaiaOutput {
            is_solvable: false,
            unsolvable_reason: "Model refuse to answer".to_string(),
            final_answer: String::new(),
        });
    }

    let content = choice
        .message
        .content
        .ok_or_else(|| anyhow::anyhow!("No content in response"))?;
    let output: GaiaOutput = serde_json::from_str(&content)?;

    Ok(output)
}

pub async fn solve_problem_with_tools_with_retry(
    model: &str,
    system_prompt: &str,
    user_prompt: &str,
    toolbox: Arc<ToolBox>,
) -> anyhow::Result<GaiaOutput> {
    let op = || async {
        solve_problem_with_tools(model, system_prompt, user_prompt, toolbox.clone()).await
    };
    op.retry(ExponentialBuilder::default().with_max_times(3))
        .await
}

pub async fn solve_problem_with_tools(
    model: &str,
    system_prompt: &str,
    user_prompt: &str,
    toolbox: Arc<ToolBox>,
) -> anyhow::Result<GaiaOutput> {
    let agent = Agent::new(model, Some(system_prompt), toolbox).with_max_steps(15);
    let result = agent
        .run::<GaiaOutput>(Some(user_prompt), &Uuid::new_v4().to_string(), None)
        .await?;
    Ok(result.output.unwrap_or(GaiaOutput {
        is_solvable: false,
        unsolvable_reason: String::from("Agent returns no answer"),
        final_answer: String::default(),
    }))
}
