use serde::de::DeserializeOwned;

use crate::agent::{
    confirmation::ToolConfirmation,
    context::ExecutionContext,
    event::{ContentItem, Event},
    model::{Agent, AgentResult, AgentStatus},
    runtime::step::StepResult,
};

mod act;
mod step;
mod think;

impl Agent {
    pub async fn run<T: DeserializeOwned>(
        &self,
        user_input: Option<&str>,
        session_id: &str,
        tool_confirmations: Option<Vec<ToolConfirmation>>,
    ) -> anyhow::Result<AgentResult<T>> {
        let session = self.session_manager.get_or_create(session_id, None).await?;
        let mut context = ExecutionContext::new(session);

        if let Some(input) = user_input {
            context.add_event(Event::new(
                context.execution_id.clone(),
                "user",
                vec![ContentItem::Message {
                    role: "user".to_string(),
                    content: input.to_string(),
                }],
            ));
        }

        if let Some(confirmations) = tool_confirmations {
            let value = serde_json::to_value(&confirmations)?;
            context
                .session
                .state
                .insert("tool_confirmations".to_string(), value);
        }

        let client = async_openai::Client::new();

        loop {
            if context.current_step >= self.max_steps {
                anyhow::bail!(
                    "Agent exceeded the maximum of {} steps without a final answer",
                    self.max_steps
                );
            }

            match self.step(&client, &mut context).await? {
                StepResult::Continue => {
                    context.increment_step();
                    if !context.session.pending_tool_calls.is_empty() {
                        self.session_manager.save(context.session.clone()).await?;
                        return Ok(AgentResult::new(
                            None,
                            context,
                            AgentStatus::PendingConfirmation,
                        ));
                    }
                }
                StepResult::Final(final_result) => {
                    let value = if self.has_final_answer_tool() {
                        serde_json::from_str::<serde_json::Value>(&final_result)?
                    } else {
                        serde_json::Value::String(final_result)
                    };
                    let output = serde_json::from_value::<T>(value)?;
                    self.session_manager.save(context.session.clone()).await?;
                    return Ok(AgentResult::new(
                        Some(output),
                        context,
                        AgentStatus::Complete,
                    ));
                }
            }
        }
    }
}
