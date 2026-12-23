use ai_agent::{agent::Agent, constant::DEEPSEEK_V4_PRO, tools::build_toolbox};
use std::sync::Arc;
use tracing::Level;
use tracing_subscriber::FmtSubscriber;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv()?;

    let subscriber = FmtSubscriber::builder()
        .with_max_level(Level::INFO)
        .finish();
    tracing::subscriber::set_global_default(subscriber)?;

    let toolbox = Arc::new(build_toolbox().await?);

    let agent = Agent::new(
        DEEPSEEK_V4_PRO,
        Some("你是一个全能助手".to_string()),
        toolbox,
    )
    .with_max_steps(8);

    let result = agent
        .run::<String>(Some("我的名字是John, 我是一个软件工程师"), "turn1", None)
        .await?;
    println!("Result1: {}\n", result.output.unwrap());

    let result = agent
        .run::<String>(Some("我是谁？我的工作是什么？"), "turn1", None)
        .await?;
    println!("Result2 : {}\n", result.output.unwrap());

    Ok(())
}
