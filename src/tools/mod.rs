pub mod calculator;
pub mod code;
pub mod file_delete;
pub mod file_list;
pub mod file_read;
pub mod file_unzip;
pub mod final_answer;
pub mod mcp;
pub mod plan;
pub mod read_image;
pub mod recall_memory;
pub mod reflect;
pub mod web_search;

pub use recall_memory::RecallMemoryTool;

use crate::agent::ExecutionContext;
use crate::memory::manager::TaskMemoryManager;
use crate::tools::{
    calculator::CalculatorTool, file_delete::DeleteFileTool, file_list::ListFileTool,
    file_read::ReadFileTool, file_unzip::UnzipFileTool, mcp::McpTool, mcp::client::McpClient,
    plan::CreateTasksTool, read_image::ReadImageTool, reflect::ReflectionTool,
    web_search::WebSearchTool,
};
use async_openai::types::chat::{ChatCompletionTool, ChatCompletionTools, FunctionObjectArgs};
use serde_json::Value;
use std::{collections::HashMap, sync::Arc};

#[async_trait::async_trait]
pub trait Tool: Send + Sync {
    fn name(&self) -> &str;

    fn description(&self) -> &str;

    fn parameters(&self) -> Value;

    async fn execute(&self, args_json: &str, context: &ExecutionContext) -> anyhow::Result<String>;

    fn requires_confirmation(&self) -> bool {
        false
    }

    fn confirmation_message_template(&self) -> &str {
        "The agent wants to execute '{name}' with arguments: {arguments}. Do you approve?"
    }

    fn get_confirmation_message(&self, arguments: &Value) -> String {
        self.confirmation_message_template()
            .replace("{name}", self.name())
            .replace("{arguments}", &arguments.to_string())
    }

    fn definition(&self) -> anyhow::Result<ChatCompletionTools> {
        let function = FunctionObjectArgs::default()
            .name(self.name())
            .description(self.description())
            .parameters(self.parameters())
            .build()
            .map_err(|e| {
                anyhow::anyhow!("Failed to build tool definition for {}: {e}", self.name())
            })?;

        Ok(ChatCompletionTools::Function(ChatCompletionTool {
            function,
        }))
    }
}

pub type ToolBox = HashMap<String, Box<dyn Tool>>;

pub async fn build_toolbox() -> anyhow::Result<ToolBox> {
    let mut tools: Vec<Box<dyn Tool>> = vec![
        Box::new(CalculatorTool),
        Box::new(WebSearchTool),
        Box::new(CreateTasksTool),
        Box::new(ReflectionTool),
    ];

    let mcp_client = Arc::new(McpClient::connect().await?);
    for tool in mcp_client.list_tools().await? {
        tools.push(Box::new(McpTool::new(mcp_client.clone(), tool)));
    }

    Ok(into_toolbox(tools))
}

/// GAIA 解题场景的 toolbox：在通用工具之上，加上长期记忆的工具式检索
/// （RecallMemoryTool）。自动注入（MemoryInjectionCallback）走的是
/// Agent::with_before_llm_callback，不经过这里，两者共享同一份
/// Arc<TaskMemoryManager>。
pub async fn build_gaia_toolbox(memory_manager: Arc<TaskMemoryManager>) -> anyhow::Result<ToolBox> {
    let mut tools: Vec<Box<dyn Tool>> = vec![
        Box::new(CalculatorTool),
        Box::new(WebSearchTool),
        Box::new(CreateTasksTool),
        Box::new(ReflectionTool),
    ];

    let mcp_client = Arc::new(McpClient::connect().await?);
    for tool in mcp_client.list_tools().await? {
        tools.push(Box::new(McpTool::new(mcp_client.clone(), tool)));
    }

    tools.push(Box::new(RecallMemoryTool::new(memory_manager)));

    Ok(into_toolbox(tools))
}

pub fn build_file_explorer_toolbox(vision_model: impl Into<String>) -> ToolBox {
    let tools: Vec<Box<dyn Tool>> = vec![
        Box::new(UnzipFileTool),
        Box::new(ListFileTool),
        Box::new(ReadFileTool),
        Box::new(ReadImageTool::new(vision_model)),
        Box::new(DeleteFileTool),
    ];
    into_toolbox(tools)
}

fn into_toolbox(tools: Vec<Box<dyn Tool>>) -> ToolBox {
    tools
        .into_iter()
        .map(|t| (t.name().to_string(), t))
        .collect()
}
