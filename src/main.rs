use std::{
    io::{self, Write},
    sync::Arc,
};

use ai_agent::{
    agent::{
        Agent, AgentStatus, ContentItem, Event, ExecutionContext, PendingToolCall, TokenUsage,
        ToolConfirmation,
    },
    callback::{
        context_optimizer::ContextOptimizer, memory_injection::MemoryInjectionCallback,
        search_compressor::SearchCompressorCallback,
    },
    constant::{DEEPSEEK_V4_PRO, QIANWEN_EMBEDDING},
    memory::manager::TaskMemoryManager,
    tools::{RecallMemoryTool, build_file_explorer_toolbox, build_toolbox, code::register_code_tools},
};
use chrono::Local;
use uuid::Uuid;

const DEFAULT_MEMORY_DB: &str = "task_memories.db";
const MEMORY_TOP_K: usize = 3;
/// 写入记忆时连同上一轮用户请求一起交给抽取模型：
/// 这样用户下一轮纠正上一轮回答时，模型能看到原始问题和错误尝试；
/// 普通追问则由抽取 prompt 的多轮说明聚焦到最新一轮。
const MEMORY_CONTEXT_USER_TURNS: usize = 2;

const HELP: &str = r#"命令：
  /help       显示帮助
  /new        开始一个新的会话（不会清空长期记忆）
  /session    显示当前会话 ID
  /quit       退出

直接输入问题即可。助手可以搜索网页、计算、管理费用、拆解任务计划并反思执行进度，
探索文件，并在执行删除文件前请求确认。每次任务完成后，助手会把本次解题经验
存入长期记忆（task_memories.db，可用 TASK_MEMORY_DB 指定路径），
下次遇到类似问题时自动参考。

若在 .env 中设置 CODE_EXECUTION=podman，还可以在 Podman 沙箱中执行 Python / bash、
上传 UPLOAD_ROOT 下的文件，并挂载 SKILLS_DIR 中的技能。"#;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    tracing_subscriber::fmt()
        .with_target(false)
        .with_max_level(tracing::Level::WARN)
        .init();

    // 长期记忆数据库：默认放在当前目录，可用 TASK_MEMORY_DB 覆盖。
    let memory_db =
        std::env::var("TASK_MEMORY_DB").unwrap_or_else(|_| DEFAULT_MEMORY_DB.to_string());
    let memory_manager = Arc::new(TaskMemoryManager::new(
        &memory_db,
        DEEPSEEK_V4_PRO,
        QIANWEN_EMBEDDING,
    )?);

    println!("Rust AI Agent");
    println!("输入 /help 查看命令，输入 /quit 退出。\n");
    println!("长期记忆数据库：{memory_db}");
    println!("正在连接工具...");

    // Combine the tutorial's general and file-exploration toolboxes into the
    // complete toolbox used by the terminal application.
    let mut toolbox = build_toolbox().await?;
    toolbox.extend(build_file_explorer_toolbox(DEEPSEEK_V4_PRO));
    // 工具式检索：LLM 可以主动调用 recall_memory 查找过往解题记录。
    toolbox.insert(
        "recall_memory".to_string(),
        Box::new(RecallMemoryTool::new(memory_manager.clone())),
    );
    // CODE_EXECUTION=podman 时启动沙箱并注册 execute_python / bash_tool 等工具，
    // 同时返回沙箱 host 工具与 SKILLS_DIR 技能的提示词。
    let sandbox_prompt = register_code_tools(&mut toolbox).await?;
    let toolbox = Arc::new(toolbox);

    let now = Local::now().format("%Y-%m-%d %H:%M:%S");
    let mut instructions = format!(
        r#"你是一位可靠、简洁、会主动使用工具的终端 AI 助手。

当前本地时间：{now}
请将“今天、昨天、明天、本周、本月”等相对时间解释为相对于这个时间。

工具执行流程（必须遵守）：
- 只要任务需要两步及以上，或预计需要调用 2 次及以上工具（即使每一步都很简单，例如“先查询数据再计算”“先算第一步再拿结果算第二步”“先查资料再总结”），第一个工具调用必须是 create_tasks，先拆分出分步计划并把当前步骤标记为 in_progress；不要因为任务简单就直接跳过规划。
- 只有不需要工具、或只调用一次工具就能完成的问题，才可以省略 create_tasks。
- 每完成计划中的一步或任务状态变化后，必须重新调用 create_tasks 提交完整任务列表（已完成 completed、当前 in_progress、后续 pending）。
- 准备给出最终回答前必须调用 reflection 做一次自检，总结已获得的关键信息和结论；执行中遇到工具失败、信息冲突或需要调整计划时也要调用 reflection，若需调整计划则把 need_replan 设为 true，随后用 create_tasks 更新计划。

工具原则：
1. 可以直接回答的问题直接回答；需要最新信息时使用 web_search。
2. 需要精确计算时使用 calculator，不要心算猜测。
3. 涉及费用数据时使用 Expense MCP 工具，不要编造记录。
4. 探索压缩包或文件时，先 list_files/read_file/read_image 获取事实再下结论。
5. 删除文件是不可逆操作，只有用户明确要求且确认后才执行。
6. 工具返回后直接给出自然、准确的结论，不要泄露内部推理。
7. 系统会自动提供与当前问题相关的历史经验；需要主动查找过往解题记录时，可调用 recall_memory。
8. 如果用户指出之前的回答有误，请承认并修正，不要坚持错误结论。"#
    );
    if !sandbox_prompt.is_empty() {
        instructions.push_str("\n\n");
        instructions.push_str(&sandbox_prompt);
    }

    // 每轮 LLM 调用前，MemoryInjectionCallback 会先检索并注入相关长期记忆；
    // ContextOptimizer 再根据 token 预算做压缩/摘要。
    let mut agent = Agent::new(DEEPSEEK_V4_PRO, Some(instructions), toolbox)
        .with_max_steps(20)
        .with_after_tool_callback(Arc::new(SearchCompressorCallback))
        .with_before_llm_callback(Arc::new(
            MemoryInjectionCallback::new(memory_manager.clone()).with_top_k(MEMORY_TOP_K),
        ));
    agent = agent.with_before_llm_callback(Arc::new(ContextOptimizer {
        token_threshold: 20_000,
        compaction_keep_recent: 6,
        keep_recent: 6,
        ..ContextOptimizer::new(DEEPSEEK_V4_PRO)
    }));

    let mut session_id = new_session_id();
    let mut session_usage = TokenUsage::default();
    loop {
        print!("\n你 [{}]> ", short_session_id(&session_id));
        io::stdout().flush()?;

        let mut input = String::new();
        if io::stdin().read_line(&mut input)? == 0 {
            println!("\n再见！");
            break;
        }
        let input = input.trim();

        if input.is_empty() {
            continue;
        }
        match input {
            "/help" => {
                println!("\n{HELP}");
                continue;
            }
            "/quit" | "/exit" => {
                println!("再见！");
                break;
            }
            "/new" => {
                session_id = new_session_id();
                session_usage = TokenUsage::default();
                println!("已开始新会话：{}", short_session_id(&session_id));
                continue;
            }
            "/session" => {
                println!("当前会话：{session_id}");
                continue;
            }
            command if command.starts_with('/') => {
                println!("未知命令：{command}（输入 /help 查看帮助）");
                continue;
            }
            prompt => {
                println!("\n助手正在处理...");
                if let Err(error) = run_turn(
                    &agent,
                    &memory_manager,
                    prompt,
                    &session_id,
                    &mut session_usage,
                )
                .await
                {
                    eprintln!("\n执行失败：{error:#}");
                    eprintln!("你可以继续输入问题，或使用 /new 开始新会话。\n");
                }
            }
        }
    }

    Ok(())
}

fn new_session_id() -> String {
    Uuid::new_v4().to_string()
}

fn short_session_id(session_id: &str) -> &str {
    session_id.get(..8).unwrap_or(session_id)
}

async fn run_turn(
    agent: &Agent,
    memory_manager: &TaskMemoryManager,
    prompt: &str,
    session_id: &str,
    session_usage: &mut TokenUsage,
) -> anyhow::Result<()> {
    let mut result = agent.run::<String>(Some(prompt), session_id, None).await?;
    *session_usage = add_usage(*session_usage, result.context.usage);
    print_tool_trace(&result.context);

    // 支持连续多轮确认：一次工具确认后模型可能还会请求确认另一个高危操作，
    // 必须一直执行到最终回答，不能在第一次恢复后就当成任务完成。
    while result.status == AgentStatus::PendingConfirmation {
        let confirmations = ask_for_confirmations(&result.pending_tool_calls)?;
        result = agent
            .run::<String>(None, session_id, Some(confirmations))
            .await?;
        *session_usage = add_usage(*session_usage, result.context.usage);
        print_tool_trace(&result.context);
    }

    print_result(&result, session_usage);

    // 只有拿到最终回答的完整任务才写入长期记忆。
    if result.status == AgentStatus::Complete {
        remember_turn(memory_manager, &result.context).await;
    }

    Ok(())
}

async fn remember_turn(memory_manager: &TaskMemoryManager, context: &ExecutionContext) {
    let events = recent_turn_events(context.events(), MEMORY_CONTEXT_USER_TURNS);
    if events.is_empty() {
        return;
    }

    match memory_manager.save(events).await {
        Ok(Some(_)) => println!("🧠 已将本次任务存入长期记忆。"),
        Ok(None) => {}
        Err(error) => eprintln!("长期记忆保存失败：{error:#}"),
    }
}

/// 取事件流里最近 `max_user_turns` 轮用户请求（从对应 user 消息开始）。
///
/// - 普通单轮：只包含当前这一轮；
/// - 多轮：包含上一轮 + 当前轮，让“用户纠正上一轮回答”的场景仍能看到
///   原始问题和错误尝试；
/// - 待确认工具调用恢复时，同一条 user 消息会被保留，但事件可跨多个
///   execution_id，因此按 user 消息切片而不是按 execution_id 过滤。
fn recent_turn_events(events: &[Event], max_user_turns: usize) -> &[Event] {
    if max_user_turns == 0 {
        return &[];
    }

    let user_turn_starts: Vec<usize> = events
        .iter()
        .enumerate()
        .filter_map(|(index, event)| {
            event
                .content
                .iter()
                .any(|item| matches!(item, ContentItem::Message { role, .. } if role == "user"))
                .then_some(index)
        })
        .collect();

    let start_position = user_turn_starts.len().saturating_sub(max_user_turns);
    let Some(&start) = user_turn_starts.get(start_position) else {
        return &[];
    };

    &events[start..]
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

fn print_result(result: &ai_agent::agent::AgentResult<String>, session_usage: &TokenUsage) {
    println!(
        "\n助手：{}",
        result
            .output
            .clone()
            .unwrap_or_else(|| "这次操作没有生成最终回答。".to_string())
    );
    println!(
        "（本次 {} 步，本次 {} tokens；会话累计 prompt={} completion={} total={} tokens）",
        result.context.current_step,
        result.context.usage.total_tokens,
        session_usage.prompt_tokens,
        session_usage.completion_tokens,
        session_usage.total_tokens,
    );
}

fn add_usage(mut total: TokenUsage, current: TokenUsage) -> TokenUsage {
    total.add(
        current.prompt_tokens,
        current.completion_tokens,
        current.total_tokens,
    );
    total
}

fn print_tool_trace(context: &ExecutionContext) {
    for event in context.events() {
        if event.execution_id != context.execution_id {
            continue;
        }

        for item in &event.content {
            match item {
                ContentItem::ToolCall(tool_call) => {
                    println!(
                        "\n🔧 调用工具：{}\n   参数：{}",
                        tool_call.name, tool_call.arguments
                    );
                }
                ContentItem::ToolResult {
                    name,
                    status,
                    content,
                    ..
                } => {
                    let char_count = content.chars().count();
                    let preview: String = content.chars().take(500).collect();
                    let suffix = if char_count > 500 { "..." } else { "" };
                    println!("   工具结果：{name} [{status:?}]\n   {preview}{suffix}");
                }
                ContentItem::Message { .. } => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message_event(execution_id: &str, author: &str, role: &str, content: &str) -> Event {
        Event::new(
            execution_id,
            author,
            vec![ContentItem::Message {
                role: role.to_string(),
                content: content.to_string(),
            }],
        )
    }

    fn assert_user_message(event: &Event, expected: &str) {
        assert!(
            event.content.iter().any(|item| matches!(
                item,
                ContentItem::Message { role, content } if role == "user" && content == expected
            )),
            "event should contain user message {expected:?}: {event:?}"
        );
    }

    #[test]
    fn recent_turn_events_with_one_turn_keeps_resumed_confirmation_events_together() {
        let events = vec![
            message_event("old-exec", "user", "user", "旧问题"),
            message_event("exec-1", "user", "user", "删除这个文件"),
            message_event("exec-1", "tool", "tool", "等待确认"),
            message_event("exec-2", "tool", "tool", "文件已删除"),
            message_event("exec-2", "agent", "assistant", "已删除"),
        ];

        let current = recent_turn_events(&events, 1);

        assert_eq!(current.len(), 4);
        assert_eq!(current[0].execution_id, "exec-1");
        assert_user_message(&current[0], "删除这个文件");
        assert_eq!(current[3].execution_id, "exec-2");
        assert!(matches!(
            &current[3].content[0],
            ContentItem::Message { role, content } if role == "assistant" && content == "已删除"
        ));
    }

    #[test]
    fn recent_turn_events_with_two_turns_includes_previous_turn_for_corrections() {
        let events = vec![
            message_event("exec-1", "user", "user", "第一问"),
            message_event("exec-1", "agent", "assistant", "第一答"),
            message_event("exec-2", "user", "user", "不对，应该这样算"),
            message_event("exec-2", "agent", "assistant", "第二答"),
        ];

        let current = recent_turn_events(&events, 2);

        assert_eq!(current.len(), 4);
        assert_user_message(&current[0], "第一问");
        assert_user_message(&current[2], "不对，应该这样算");
        assert!(matches!(
            &current[3].content[0],
            ContentItem::Message { role, content } if role == "assistant" && content == "第二答"
        ));
    }

    #[test]
    fn recent_turn_events_keeps_only_last_two_user_turns() {
        let events = vec![
            message_event("exec-1", "user", "user", "第一问"),
            message_event("exec-1", "agent", "assistant", "第一答"),
            message_event("exec-2", "user", "user", "第二问"),
            message_event("exec-2", "agent", "assistant", "第二答"),
            message_event("exec-3", "user", "user", "第三问"),
            message_event("exec-3", "agent", "assistant", "第三答"),
        ];

        let current = recent_turn_events(&events, 2);

        assert_eq!(current.len(), 4);
        assert_user_message(&current[0], "第二问");
        assert_user_message(&current[2], "第三问");
        assert!(matches!(
            &current[3].content[0],
            ContentItem::Message { role, content } if role == "assistant" && content == "第三答"
        ));
    }

    #[test]
    fn recent_turn_events_is_empty_without_user_message_or_when_limit_is_zero() {
        let assistant_only = vec![message_event(
            "exec-1",
            "agent",
            "assistant",
            "没有用户输入",
        )];
        assert!(recent_turn_events(&assistant_only, 2).is_empty());

        let one_turn = vec![message_event("exec-1", "user", "user", "第一问")];
        assert!(recent_turn_events(&one_turn, 0).is_empty());
    }
}
