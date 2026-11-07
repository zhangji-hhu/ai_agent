use ai_agent::{constant::DEEPSEEK_V4_PRO, llm::{stream::chat_stream_with_retry, 
    semaphore::get_semaphore},
};
use tokio::task::JoinSet;
use tracing::Level;
use tracing_subscriber::FmtSubscriber;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv()?;

    let subscriber = FmtSubscriber::builder()
        .with_max_level(Level::INFO)
        .finish();
    tracing::subscriber::set_global_default(subscriber)?;

    let prompts = vec![
        "用三句话解释 Rust 的所有权机制",
        "什么是异步编程，和多线程有什么区别",
        "解释一下 TCP 三次握手的过程",
        "用简单的话说明什么是大语言模型",
        "Rust 中 Arc 和 Rc 的区别是什么",
        "什么是 RAG，为什么 AI 应用里常用它",
        "解释 HTTP 和 HTTPS 的区别",
        "什么是死锁，怎么避免",
        "用生活比喻解释什么是递归",
        "为什么说 Rust 没有 GC 但内存还是安全的",
    ];

    let mut set = JoinSet::new();
    for prompt in prompts {
        let prompt = prompt.to_string();
        tracing::info!("Spawning task for prompt: {prompt}");
        set.spawn(async move {  
            let permit = get_semaphore().acquire().await.expect("Failed to acquire semaphore permit");
            let output = chat_stream_with_retry(
                DEEPSEEK_V4_PRO,
                Some("你是一个全能的助手"),
                &prompt
            ).await;
            drop(permit);
            (prompt, output)
        });
    }

    while let Some(res) = set.join_next().await {
        match res {
            Ok((prompt, Ok(output))) => {
                tracing::info!("Prompt: {prompt}");
                tracing::info!("Output: {output:#?}");
            }
            Ok((prompt, Err(e))) => {
                tracing::error!("Prompt: {prompt}");
                tracing::error!("Error: {e}");
            }
            Err(e) => {
                tracing::error!("Join error: {e}");
            }
        }
    }

    Ok(())
}