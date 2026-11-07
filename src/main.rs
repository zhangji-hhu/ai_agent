use ai_agent::{llm::stream::chat_complete_stream, constant::DEEPSEEK_V4_PRO,
};
use tracing::Level;
use tracing_subscriber::FmtSubscriber;
use futures::StreamExt;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv()?;

    let subscriber = FmtSubscriber::builder()
        .with_max_level(Level::INFO)
        .finish();
    tracing::subscriber::set_global_default(subscriber)?;

    let s = chat_complete_stream(
        DEEPSEEK_V4_PRO,
        Some("你是一个全能的助手"),
        "我要去美加墨世界杯观看比赛，如果安排？",
    );

    futures::pin_mut!(s);
    let mut output = String::new();
    while let Some(result) = s.next().await {
        match result {
            Ok(content) => {
                tracing::info!("Content: {content}");
                output.push_str(&content);
            }
            Err(e) => {
                tracing::error!("Error: {e}");
            }   
        }
    }

    tracing::info!("output: {output:#?}");
    Ok(())
}