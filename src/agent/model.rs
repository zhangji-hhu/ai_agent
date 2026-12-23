use std::{collections::HashMap, fmt, sync::Arc};

use async_openai::types::chat::ChatCompletionTools;

use crate::{
    agent::{
        callback::{AfterToolCallback, BeforeToolCallback},
        confirmation::{PendingToolCall, ToolConfirmation},
        context::ExecutionContext,
        event::{ContentItem, Event, ToolResultStatus},
        llm_request::{BeforeLlmCallback, LlmRequest, ToolChoice},
    },
    constant::FINAL_ANSWER_TOOL_NAME,
    session::manager::{InMemorySessionManager, SessionManager},
    tools::ToolBox,
};

/// 编排者：持有模型、工具箱、回调与会话管理器，
/// 驱动 think-act 循环直到拿到最终答案或遇到需要确认的工具调用。
pub struct Agent {
    pub(crate) model: String,
    pub(crate) instructions: Option<String>,
    pub(crate) toolbox: Arc<ToolBox>,
    pub(crate) max_steps: u32,
    pub(crate) before_tool_callbacks: Vec<Arc<dyn BeforeToolCallback>>,
    pub(crate) after_tool_callbacks: Vec<Arc<dyn AfterToolCallback>>,
    pub(crate) before_llm_callbacks: Vec<Arc<dyn BeforeLlmCallback>>,
    pub(crate) session_manager: Box<dyn SessionManager>,
}

impl Agent {
    pub fn new(
        model: impl Into<String>,
        instructions: Option<impl Into<String>>,
        toolbox: Arc<ToolBox>,
    ) -> Self {
        Self {
            model: model.into(),
            instructions: instructions.map(|s| s.into()),
            toolbox,
            max_steps: 10,
            before_tool_callbacks: Vec::new(),
            after_tool_callbacks: Vec::new(),
            before_llm_callbacks: Vec::new(),
            session_manager: Box::new(InMemorySessionManager::new()),
        }
    }

    /// 覆盖默认的步数上限（默认 10），避免 agent 陷入死循环。
    pub fn with_max_steps(mut self, max_steps: u32) -> Self {
        self.max_steps = max_steps;
        self
    }

    pub fn with_before_tool_callback(mut self, callback: Arc<dyn BeforeToolCallback>) -> Self {
        self.before_tool_callbacks.push(callback);
        self
    }

    pub fn with_after_tool_callback(mut self, callback: Arc<dyn AfterToolCallback>) -> Self {
        self.after_tool_callbacks.push(callback);
        self
    }

    pub fn with_before_llm_callback(mut self, callback: Arc<dyn BeforeLlmCallback>) -> Self {
        self.before_llm_callbacks.push(callback);
        self
    }

    pub fn with_session_manager(mut self, session_manager: impl SessionManager + 'static) -> Self {
        self.session_manager = Box::new(session_manager);
        self
    }

    pub async fn prepare_llm_request(
        &self,
        context: &mut ExecutionContext,
    ) -> anyhow::Result<LlmRequest> {
        if !context.session.pending_tool_calls.is_empty()
            && context.session.state.contains_key("tool_confirmations")
        {
            let confirmation_results = self.process_confirmations(context).await?;

            if !confirmation_results.is_empty() {
                context.add_event(Event::new(
                    context.execution_id.clone(),
                    "tool",
                    confirmation_results,
                ));
            }

            context.session.pending_tool_calls.clear();
            context.session.state.remove("tool_confirmations");
        }

        let tool_choice = if self.has_final_answer_tool() {
            ToolChoice::Required
        } else {
            ToolChoice::Auto
        };

        let instructions: Vec<String> = self.instructions.iter().cloned().collect();
        let content_items = context
            .events()
            .iter()
            .flat_map(|ev| ev.content.iter().cloned())
            .collect();
        let mut llm_request =
            LlmRequest::new(instructions, content_items).with_tool_choice(tool_choice);

        for before_llm_callback in &self.before_llm_callbacks {
            before_llm_callback
                .call(&mut context.session, &mut llm_request)
                .await;
        }

        Ok(llm_request)
    }

    async fn process_confirmations(
        &self,
        context: &ExecutionContext,
    ) -> anyhow::Result<Vec<ContentItem>> {
        let pending_calls = &context.session.pending_tool_calls;
        let confirmations: Vec<ToolConfirmation> = serde_json::from_value(
            context
                .session
                .state
                .get("tool_confirmations")
                .unwrap()
                .clone(),
        )?;

        let confirmation_map: HashMap<String, ToolConfirmation> = confirmations
            .into_iter()
            .map(|c| (c.tool_call_id.clone(), c))
            .collect();

        let mut results = Vec::with_capacity(pending_calls.len());

        for pending_call in pending_calls {
            let tool_call_id = pending_call.tool_call.tool_call_id.clone();
            let name = pending_call.tool_call.name.clone();
            let confirmation = confirmation_map.get(&tool_call_id);

            let (status, content) = match confirmation {
                Some(c) if c.approved => {
                    let mut arguments = pending_call
                        .tool_call
                        .arguments
                        .as_object()
                        .cloned()
                        .unwrap_or_default();
                    if let Some(overrides) = &c.modified_arguments {
                        arguments.extend(overrides.clone());
                    }
                    let args_json = serde_json::Value::Object(arguments).to_string();

                    match self.toolbox.get(&name) {
                        Some(tool) => match tool.execute(&args_json, context).await {
                            Ok(result) => (ToolResultStatus::Success, result),
                            Err(err) => (
                                ToolResultStatus::Error,
                                format!("Tool execution error: {err}"),
                            ),
                        },
                        None => (
                            ToolResultStatus::Error,
                            format!("Tool execution error: unknown tool {name}"),
                        ),
                    }
                }
                Some(c) => {
                    let reason = c
                        .reason
                        .clone()
                        .unwrap_or_else(|| "Tool execution was rejected by user.".to_string());
                    (ToolResultStatus::Error, reason)
                }
                None => (
                    ToolResultStatus::Error,
                    "Tool execution was not approved.".to_string(),
                ),
            };

            results.push(ContentItem::ToolResult {
                tool_call_id,
                name,
                status,
                content,
            });
        }

        Ok(results)
    }

    pub fn tool_definitions(&self) -> Vec<ChatCompletionTools> {
        self.toolbox
            .values()
            .filter_map(|t| match t.definition() {
                Ok(def) => Some(def),
                Err(e) => {
                    tracing::warn!("Skip tool {}, failed to get its definition: {e}", t.name());
                    None
                }
            })
            .collect()
    }

    pub fn has_final_answer_tool(&self) -> bool {
        self.toolbox.contains_key(FINAL_ANSWER_TOOL_NAME)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentStatus {
    Complete,
    PendingConfirmation,
}

#[derive(Debug)]
/// 一次 Agent 执行的结果：最终答案 + 完整的执行轨迹（ExecutionContext），
/// 方便事后调试、查看每一步到底发生了什么。
pub struct AgentResult<T> {
    pub output: Option<T>,
    pub context: ExecutionContext,
    pub status: AgentStatus,
    pub pending_tool_calls: Vec<PendingToolCall>,
}

impl<T> AgentResult<T> {
    pub fn new(output: Option<T>, context: ExecutionContext, status: AgentStatus) -> Self {
        let pending_tool_calls = context.session.pending_tool_calls.clone();
        Self {
            output,
            context,
            status,
            pending_tool_calls,
        }
    }
}

impl<T: fmt::Display> fmt::Display for AgentResult<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.output {
            Some(output) => write!(f, "{output}"),
            None => write!(f, "No output"),
        }
    }
}
