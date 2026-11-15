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

    let tools = tools::build_toolbox().await?;

    // let plan = chat_complete(
    //     DEEPSEEK_V4_PRO,
    //     Some("你是一个全能的助手"),
    //     "尼泊尔的首都在哪里",
    //     tools.clone()
    // ).await?;
    // tracing::info!("Response: {plan:#?}");

    // let plan = chat_complete(
    //     DEEPSEEK_V4_PRO,
    //     Some("你是一个全能的助手"),
    //     "5 * 2",
    //     tools.clone(),
    // ).await?;
    // tracing::info!("Response: {plan:#?}");

    let plan = chat_complete(
        DEEPSEEK_V4_PRO,
        Some("你是一个全能的助手"),
        "2026 LPL世界赛前四强是谁",
        &tools,
    )
    .await?;
    tracing::info!("Response: {plan:#?}");

    Ok(())
}
