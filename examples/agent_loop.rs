use ai_agent::{constant::DEEPSEEK_V4_PRO, llm::complete::chat_complete, tools};
use anyhow::Ok;
use tracing::Level;
use tracing_subscriber::FmtSubscriber;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv()?;

    let subscriber = FmtSubscriber::builder()
        .with_max_level(Level::INFO)
        .finish();
    tracing::subscriber::set_global_default(subscriber)?;

    let tools = tools::build_toolbox();


    let plan = chat_complete(
        DEEPSEEK_V4_PRO, 
        Some("你是一个全能的助手，使用工具箱中的工具来回答问题"), 
        "411+21*3777等于多少", 
        &tools,
    ).await?;
    tracing::info!("Response: {plan:#?}");
    tracing::info!("----------------------------------------");

    let plan = chat_complete(
        DEEPSEEK_V4_PRO, 
        Some("你是一个全能的助手"), 
        "2026 LOL世界赛前四强分别有哪些队伍", 
        &tools,
    ).await?;
    tracing::info!("Response: {plan:#?}");

    Ok(())
}