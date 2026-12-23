use ai_agent::{
    agent::Agent, callback::search_compressor::SearchCompressorCallback, constant::DEEPSEEK_V4_PRO,
    tools::build_toolbox,
};
use std::sync::Arc;
use uuid::Uuid;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .init();

    let toolbox = Arc::new(build_toolbox().await?);

    let agent = Agent::new(
        DEEPSEEK_V4_PRO,
        Some("你是一个善用网页搜索的助手".to_string()),
        toolbox,
    )
    .with_max_steps(5)
    .with_after_tool_callback(Arc::new(SearchCompressorCallback));

    let result = agent
        .run::<String>(
            Some("2026世界人工智能大会 WAIC 有什么亮点？"),
            &Uuid::new_v4().to_string(),
            None,
        )
        .await?;
    println!("\n最终回答: {}", result.output.unwrap());

    Ok(())
}
