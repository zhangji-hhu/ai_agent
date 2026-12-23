use std::{
    io::{self, Write},
    sync::Arc,
};

use ai_agent::{
    agent::{Agent, AgentStatus, PendingToolCall, ToolConfirmation},
    callback::search_compressor::SearchCompressorCallback,
    constant::DEEPSEEK_V4_PRO,
    tools::build_file_explorer_toolbox,
};
use tracing::Level;
use tracing_subscriber::FmtSubscriber;
use uuid::Uuid;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv()?;

    let subscriber = FmtSubscriber::builder()
        .with_max_level(Level::INFO)
        .finish();
    tracing::subscriber::set_global_default(subscriber)?;

    let toolbox = Arc::new(build_file_explorer_toolbox(DEEPSEEK_V4_PRO));

    let instructions = r#"你是一位善于探索文件的助手。
拿到一个压缩包时，先解压，再用 list_files 看目录结构，
靠文件名判断哪些文件可能相关，用 read_file 或 read_image 逐一确认，
最后再给出结论。不要跳过探索步骤直接猜答案。"#;

    // delete_file 属于需要确认的高危操作，Agent 会暂停并返回 PendingConfirmation，
    // 由下面的循环询问用户后再继续执行。
    let agent = Agent::new(DEEPSEEK_V4_PRO, Some(instructions), toolbox)
        .with_max_steps(20)
        // web_search 结果太长时自动向量压缩，不用每次手动处理
        .with_after_tool_callback(Arc::new(SearchCompressorCallback));

    let session_id = Uuid::new_v4().to_string();
    let mut result = agent
        .run::<String>(
            Some(
                r#"读一下这个压缩包里的候选人信息和职位要求，判断出最合适的候选人。
确认完之后，把 job_description.txt 删掉，因为信息已经用完了，不需要再占地方。
压缩包路径：/Users/zj/rust/ai_agent/测试压缩包.zip"#,
            ),
            &session_id,
            None,
        )
        .await?;

    while result.status == AgentStatus::PendingConfirmation {
        let confirmations = ask_for_confirmations(&result.pending_tool_calls)?;
        result = agent.run::<String>(None, &session_id, Some(confirmations)).await?;
    }

    println!("回答: {}", result.output.unwrap());
    println!(
        "\n本次执行一共走了 {} 步，记录了 {} 条 Event",
        result.context.current_step,
        result.context.events().len()
    );

    Ok(())
}

fn ask_for_confirmations(
    pending_tool_calls: &[PendingToolCall],
) -> anyhow::Result<Vec<ToolConfirmation>> {
    let mut confirmations = Vec::with_capacity(pending_tool_calls.len());

    for pending in pending_tool_calls {
        println!("\n⚠️  需要确认");
        println!("{}", pending.confirmation_message);
        print!("确认执行？(y/n): ");
        io::stdout().flush()?;

        let mut input = String::new();
        io::stdin().read_line(&mut input)?;
        let approved = input.trim().eq_ignore_ascii_case("y");
        confirmations.push(ToolConfirmation {
            tool_call_id: pending.tool_call.tool_call_id.clone(),
            reason: (!approved).then(|| "用户拒绝了这次操作".to_string()),
            approved,
            modified_arguments: None,
        });
    }

    Ok(confirmations)
}
