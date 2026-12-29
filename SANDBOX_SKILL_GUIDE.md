# 沙箱与 Skill 机制说明

本文档说明当前项目中 Podman 沙箱、宿主工具桥接与 skill 挂载的实现机制，配合架构图、流程图和代码索引阅读。

## 1. 核心思想

整体分为两层：

- **宿主机**：`Agent` 通过统一的 `Tool` 接口调用 `execute_python`、`bash_tool`、`upload_file`。这些工具只依赖领域接口 `CodeExecutor`，不直接依赖 Podman。
- **容器**：只运行常驻的 `runner.py` 和用户代码。容器默认断网、根文件系统只读、权限受限；需要外部能力时通过 `SandboxTool` 桥接回宿主机执行。

```mermaid
flowchart LR
  subgraph Host["宿主机进程"]
    A["Agent + ToolBox"] --> B["tools::code<br/>execute_python / bash_tool / upload_file"]
    B --> C["PodmanSandbox"]
    C --> D["sandbox::bridge<br/>dispatch 宿主工具"]
  end
  subgraph Container["Podman 容器"]
    R["runner.py<br/>常驻 Python 执行器"]
    W["/workspace<br/>可写 bind mount"]
    S["/skills:ro<br/>只读技能目录"]
    O["/opt/agent:ro<br/>只读 runner.py"]
  end
  C <-->|"podman exec -i<br/>JSON 行协议"| R
  D -.->|"宿主工具执行结果"| C
```

关键点：

- `Agent` 只认统一的 `Tool` 接口：[src/tools/mod.rs:30](src/tools/mod.rs#L30)。
- 工具通过 `CodeExecutor` 解耦 Podman：[src/sandbox/mod.rs:65](src/sandbox/mod.rs#L65)。
- `runner.py` 在编译期通过 `include_str!` 嵌入二进制：[src/sandbox/runner.rs:2](src/sandbox/runner.rs#L2)。
- `/workspace` 可写、`/skills` 只读、`/opt/agent:ro` 只读，挂载参数在 `build_run_args` 中生成：[src/sandbox/podman.rs:63](src/sandbox/podman.rs#L63)。

## 2. 启动与注册流程

`main` 在组装完常规工具箱后调用 `register_code_tools`：

```mermaid
flowchart TD
  A["main()"] --> B["register_code_tools()"]
  B --> C{"settings_from()<br/>读取 CODE_EXECUTION"}
  C -->|off / 未设置| D["返回空字符串<br/>不启用沙箱"]
  C -->|podman| E["PodmanSandbox::start_with_tools()"]
  E --> F["build_run_args + podman run -d"]
  E --> G["podman exec python runner.py"]
  E --> H["注入 SandboxTool Python stub"]
  F --> I["插入工具并拼接提示词"]
  G --> I
  H --> I
  I --> J["main 追加到 system prompt"]
```

具体步骤：

1. 配置解析：[`settings_from`](src/sandbox/config.rs#L21) 读取四个环境变量：
   - `CODE_EXECUTION`（[src/sandbox/config.rs:4](src/sandbox/config.rs#L4)）：未设置、空字符串、`off`、`disabled` 都表示关闭；只有 `podman` 会启用；其他值报错。
   - `SANDBOX_WORKSPACE`（[src/sandbox/config.rs:6](src/sandbox/config.rs#L6)）：宿主机工作区，默认 `./workspace`。
   - `UPLOAD_ROOT`（[src/sandbox/config.rs:8](src/sandbox/config.rs#L8)）：允许上传的宿主根目录，可选。
   - `SKILLS_DIR`（[src/sandbox/config.rs:10](src/sandbox/config.rs#L10)）：技能目录，可选。
2. 关闭时：`register_code_tools` 直接返回空字符串，后续流程不受影响：[src/tools/code/mod.rs:27](src/tools/code/mod.rs#L27)。
3. 启用时：[`PodmanSandbox::start_with_tools`](src/sandbox/podman.rs#L191) 依次完成：
   - 生成随机容器名，创建工作区，写入临时 `runtime_dir/runner.py`。
   - 用 [`build_run_args`](src/sandbox/podman.rs#L63) 启动 `podman run -d --rm ... sleep infinity`。
   - 用 `podman exec -i <name> python -u /opt/agent/runner.py` 启动常驻 runner，并接管 stdin/stdout，配置 `kill_on_drop(true)`。
   - 保存工具映射表，创建带 `Mutex` 的 `Runner`。
   - 为每个 `SandboxTool` 执行一次 `python_stub`（[`python_stub`](src/sandbox/bridge.rs#L19)），在 Python 中定义对应函数；失败则返回 `Protocol` 错误。
4. 注册工具：[src/tools/code/mod.rs:27](src/tools/code/mod.rs#L27) 插入 `execute_python`、`bash_tool`；配置了 `UPLOAD_ROOT` 时再插入 `upload_file`。
5. 生成提示词并追加：`sandbox_tools_prompt`（[src/sandbox/bridge.rs:32](src/sandbox/bridge.rs#L32)）描述沙箱内可直接调用的宿主函数；`generate_skills_prompt`（[src/skill/mod.rs:63](src/skill/mod.rs#L63)）描述技能列表；`main` 在 [src/main.rs:102](src/main.rs#L102) 追加到 system prompt。
6. 确认机制：三个执行类工具都返回 `requires_confirmation() == true`：
   - [`execute_python`](src/tools/code/execute_python.rs#L54)
   - [`bash_tool`](src/tools/code/bash.rs#L67)
   - [`upload_file`](src/tools/code/upload.rs#L109)

   因此 LLM 调用时先由 [`act_all`](src/agent/runtime/act.rs#L37) 挂起为 `PendingToolCall`，用户确认后再由 [`process_confirmations`](src/agent/model.rs#L120) 执行。

## 3. 单次 Python 执行链路

```mermaid
sequenceDiagram
  participant LLM
  participant Tool as ExecutePythonTool
  participant SB as PodmanSandbox
  participant R as runner.py
  participant B as bridge::dispatch
  participant T as SandboxTool

  LLM->>Tool: tool_call execute_python(code)
  Tool->>SB: run_python(code)
  SB->>R: {"type":"exec","id":1,"code":...,"timeout":30}
  R->>R: _run 在常驻 _globals 中 exec
  opt 代码调用宿主工具
    R->>SB: {"type":"tool_call","name":...,"args":...}
    SB->>B: dispatch(msg)
    B->>T: call(args)
    T-->>B: result / error
    B-->>SB: {"result":...} / {"error":...}
    SB-->>R: JSON 行回复
  end
  R-->>SB: {"type":"result","id":1,stdout,stderr,value,error}
  SB-->>Tool: ExecutionResult
  Tool-->>LLM: ExecutionResult::to_json()
```

逐步说明：

1. [`ExecutePythonTool::execute`](src/tools/code/execute_python.rs#L44) 反序列化 `code` 参数，调用 `CodeExecutor::run_python`，最后把 [`ExecutionResult`](src/sandbox/mod.rs#L37) 序列化为 JSON 返回给 LLM。
2. [`PodmanSandbox::run_python`](src/sandbox/podman.rs#L290)：
   - 用 `Mutex` 串行化 runner 访问；
   - 自增请求 `id`；
   - 写入 `{"type":"exec","id":...,"code":...,"timeout":...}`；
   - 宿主侧硬超时为 `exec_timeout + 5s`（[src/sandbox/podman.rs:302](src/sandbox/podman.rs#L302)），作为容器内软超时的兜底。
3. [`exchange`](src/sandbox/podman.rs#L270) 循环读取 runner 输出：
   - 收到 `tool_call` 时调用 [`dispatch`](src/sandbox/bridge.rs#L45) 并把结果写回；
   - 收到 `id` 匹配的 `result` 时反序列化为 `ExecutionResult`；
   - 其他旧消息或未知消息忽略。
4. 容器内 [`main()`](src/sandbox/runner.py#L81) 循环读取 stdin，每次 `exec` 请求交给 [`_run`](src/sandbox/runner.py#L50)：
   - 先 `ast.parse`；如果最后一条语句是表达式，会单独弹出编译，执行后把 `repr` 作为 `value` 返回。
   - 使用 `redirect_stdout` / `redirect_stderr` 捕获输出。
   - 在模块级 `_globals` 中 `exec`，因此变量、函数、import 在多次调用间保持。
   - 用 `signal.setitimer` 设置软超时（[src/sandbox/runner.py:58](src/sandbox/runner.py#L58)）。
   - 超时异常 [`_Timeout`](src/sandbox/runner.py#L16) 继承 `BaseException`，不会被用户代码的 `except Exception` 吞掉。
   - 用户异常作为 `error: {name, value, traceback}` 返回，不会导致 runner 退出。
   - stdout/stderr 超过 100k 字符会被截断（[src/sandbox/runner.py:45](src/sandbox/runner.py#L45)）。

协议示例：

```json
{"type":"exec","id":1,"code":"x = 1 + 1\nx * 2","timeout":30}
{"type":"result","id":1,"stdout":"","stderr":"","value":"4","error":null}
```

## 4. 宿主工具桥接（SandboxTool）

桥接的目标：容器保持断网，但 Python 代码可以调用宿主机上受控的工具。

- [`SandboxTool`](src/sandbox/bridge.rs#L10) 接口包含 `name`、`definition`、`call`；它不接收 `ExecutionContext`，因此不能依赖 Agent 状态。
- [`python_stub`](src/sandbox/bridge.rs#L19) 生成如下 Python 函数，在启动时注入 runner：

  ```python
  def get_wikipedia_revisions(**kwargs):
      """..."""
      return _call_tool("get_wikipedia_revisions", kwargs)
  ```

- Python 侧 [`_call_tool`](src/sandbox/runner.py#L32) 发出 `tool_call` 消息后阻塞读取 stdin，等待宿主回复；如果回复中有 `error` 字段则抛 `RuntimeError`。
- 宿主侧 `exchange` 收到 `tool_call` 后调用 [`dispatch`](src/sandbox/bridge.rs#L45)：按 `name` 查找工具，成功返回 `{"result": ...}`，失败返回 `{"error": ...}`。
- [`sandbox_tools_prompt`](src/sandbox/bridge.rs#L32) 把这些函数的 JSON 定义写入 system prompt，让 LLM 知道 Python 里可以直接调用它们。
- 具体示例：[`WikipediaRevisions`](src/tools/code/wikipedia.rs#L57) 在宿主机发 HTTP 请求（[`impl SandboxTool`](src/tools/code/wikipedia.rs#L79)、[`call`](src/tools/code/wikipedia.rs#L102)），由 [`sandbox_tool_set`](src/tools/code/mod.rs#L20) 注册。容器断网也能间接访问网络。

## 5. bash_tool、upload_file 与安全边界

### bash_tool

[`BashTool::execute`](src/tools/code/bash.rs#L57) 调用 [`run_bash`](src/sandbox/podman.rs#L309)，本质是：

```bash
podman exec <name> timeout -s KILL <exec_timeout> bash -lc "<command>"
```

返回结果包含 `stdout`、`stderr`、`exit_code` 三段（[`CommandResult`](src/sandbox/mod.rs#L57)）。

### upload_file

- [`UploadFileTool`](src/tools/code/upload.rs#L49) 只在配置了 `UPLOAD_ROOT` 时注册。
- [`UploadPolicy::check`](src/tools/code/upload.rs#L20) 对 `allowed_root` 和待上传文件都做 `canonicalize`，要求真实路径位于根目录下且为普通文件，从而拦截 `../` 和指向外部的符号链接。
- 目标路径用 [`WorkspacePath::parse`](src/sandbox/workspace.rs#L11) 校验：只允许相对路径或 `/workspace/...`，拒绝 `..`、空路径和其他非普通路径分量。
- 策略拒绝会作为 `Ok("Error: ...")` 返回给 LLM，而不是中断 Agent：[`UploadFileTool::execute`](src/tools/code/upload.rs#L81)。

### 安全边界汇总

| 边界 | 位置 | 作用 |
| --- | --- | --- |
| 容器隔离参数 | [`build_run_args`](src/sandbox/podman.rs#L63) | `--network=none`、`--read-only` + `/tmp` tmpfs、`--cap-drop=ALL`、`no-new-privileges`、内存/CPU/PID 限制 |
| 沙箱内目标路径 | [`WorkspacePath::parse`](src/sandbox/workspace.rs#L11) | 保证目标停留在 `/workspace` |
| 上传源文件 | [`UploadPolicy::check`](src/tools/code/upload.rs#L20) | 防止读取允许目录之外的文件，包括符号链接逃逸 |
| 宿主写入工作区 | [`write_into_workspace`](src/sandbox/podman.rs#L125) / [`reject_symlinks`](src/sandbox/podman.rs#L109) | 逐级检查路径分量，拒绝跟随容器内创建的符号链接 |
| runner 只读 | [`build_run_args`](src/sandbox/podman.rs#L79) | `/opt/agent:ro`，LLM 代码无法篡改执行器 |
| 技能只读 | [`build_run_args`](src/sandbox/podman.rs#L89) | `/skills:ro`，沙箱只能读技能，不能修改 |
| 生命周期清理 | [`Drop`](src/sandbox/podman.rs#L343) / [`shutdown`](src/sandbox/podman.rs#L337) | 提前返回、panic 或取消时兜底 `podman rm -f` |

默认的容器加固参数：

```text
--memory=512m
--cpus=1
--pids-limit=256
--cap-drop=ALL
--security-opt=no-new-privileges
--network=none
--read-only
--tmpfs=/tmp:rw,size=64m
--timeout=300            # 仅 podman 支持
-v <workspace>:/workspace
-v <runtime_dir>:/opt/agent:ro
-v <skills_dir>:/skills:ro
```

相关默认值定义在 [`PodmanConfig::new`](src/sandbox/podman.rs#L44)。

## 6. Skill 挂载机制

```mermaid
flowchart TD
  A["SKILLS_DIR（可选）"] --> B["PodmanConfig.skills_dir"]
  B --> C["只读挂载到容器 /skills:ro"]
  B --> D["discover_skills()"]
  D --> E["parse_frontmatter / load_skill"]
  E --> F["generate_skills_prompt()"]
  F --> G["追加到 system prompt"]
  G --> H["模型按需 cat /skills/&lt;name&gt;/SKILL.md"]
```

代码集中在 [src/skill/mod.rs](src/skill/mod.rs)：

- [`SkillInfo`](src/skill/mod.rs#L7)：只保存 `name`、`description`、`path`。
- [`parse_frontmatter`](src/skill/mod.rs#L15)：解析 `---` 之间的 `key: value`，只按第一个冒号切分，所以 `description` 中可以包含冒号，并会去掉值两侧的引号。
- [`load_skill`](src/skill/mod.rs#L34)：读取 `<dir>/SKILL.md`，缺少文件或 `name`/`description` 为空时返回 `None`。
- [`discover_skills`](src/skill/mod.rs#L47)：扫描 `SKILLS_DIR` 的直接子目录，跳过无效目录并按名称排序；目录不存在时返回空列表。
- [`generate_skills_prompt`](src/skill/mod.rs#L63)：只列出技能名称、描述和读取方式，例如：

  ```text
  ## Available Skills
  Skills are installed at `/skills`. Read the SKILL.md file before using a skill.

  - **pdf-merge**: Merge multiple PDF files into one.

  To use a skill:
  ```bash
  cat /skills/<skill-name>/SKILL.md
  ```
  ```

挂载发生在 [`build_run_args`](src/sandbox/podman.rs#L89)：当 `skills_dir` 存在时追加 `-v <host_dir>:/skills:ro`。`SKILLS_DIR` 在 [`settings_from`](src/sandbox/config.rs#L31) 中读入。

技能目录结构：

```text
skills/
└── pdf-merge/
    ├── SKILL.md        # --- 开头，含 name / description 的 frontmatter
    └── scripts/...     # 可选辅助文件
```

`SKILL.md` 示例：

```markdown
---
name: pdf-merge
description: Merge multiple PDF files into one. Use when: the user wants to combine PDFs.
---

# PDF Merge

这里写完整的操作说明、脚本路径和使用步骤。
```

注意：技能机制依赖沙箱。只有 `CODE_EXECUTION=podman` 时才会挂载目录并生成提示词；关闭沙箱时 `SKILLS_DIR` 不生效。

## 7. 配置与运行

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `CODE_EXECUTION` | 未设置 / `off` | 设为 `podman` 才启用沙箱 |
| `SANDBOX_WORKSPACE` | `./workspace` | 宿主机工作区目录，挂载到容器 `/workspace` |
| `UPLOAD_ROOT` | 未设置 | 允许上传的宿主机根目录；未设置时不注册 `upload_file` |
| `SKILLS_DIR` | 未设置 | 技能目录，只读挂载到 `/skills` |

示例配置见 [.env.example](.env.example)。

构建镜像：

```bash
podman build -t localhost/ai-agent-sandbox:latest -f sandbox/Containerfile sandbox/
```

[`Containerfile`](sandbox/Containerfile#L1) 基于 `python:3.12-slim`，预装 `pandas`、`openpyxl`、`numpy`、`pypdf`、`requests`、`matplotlib` 等常用库。

## 8. 代码索引速查

| 文件 | 职责 |
| --- | --- |
| [src/sandbox/mod.rs](src/sandbox/mod.rs) | `CodeExecutor` 领域接口、错误类型与结果值对象 |
| [src/sandbox/config.rs](src/sandbox/config.rs) | 环境变量与 `CodeExecutionSettings` |
| [src/sandbox/podman.rs](src/sandbox/podman.rs) | 容器参数、启动、协议交换、路径写入安全 |
| [src/sandbox/runner.py](src/sandbox/runner.py) | 容器内常驻 Python 执行器 |
| [src/sandbox/runner.rs](src/sandbox/runner.rs) | 编译期嵌入 `runner.py` |
| [src/sandbox/bridge.rs](src/sandbox/bridge.rs) | `SandboxTool`、Python stub 生成、`dispatch` |
| [src/sandbox/workspace.rs](src/sandbox/workspace.rs) | `/workspace` 相对路径校验 |
| [src/skill/mod.rs](src/skill/mod.rs) | 技能发现、frontmatter 解析与提示词生成 |
| [src/tools/code/mod.rs](src/tools/code/mod.rs) | 注册代码工具、组装提示词、测试替身 `FakeExecutor` |
| [src/tools/code/execute_python.rs](src/tools/code/execute_python.rs) | `execute_python` 工具 |
| [src/tools/code/bash.rs](src/tools/code/bash.rs) | `bash_tool` 工具 |
| [src/tools/code/upload.rs](src/tools/code/upload.rs) | `upload_file` 工具与 `UploadPolicy` |
| [src/tools/code/wikipedia.rs](src/tools/code/wikipedia.rs) | `SandboxTool` 的宿主实现示例 |
| [src/main.rs](src/main.rs) | 调用 `register_code_tools` 并追加提示词 |

## 9. 设计取舍与注意事项

1. **领域接口隔离**：`CodeExecutor` 把工具实现和 Podman 解耦，单元测试可以用 `FakeExecutor` 验证工具行为，不需要启动容器；`build_run_args` 是纯函数，可以直接断言参数是否锁死。
2. **一个进程一个容器**：容器在 `register_code_tools` 时启动，之后复用；所有 `run_python` 共享同一个容器和 `_globals`，状态可以跨调用保留，但并发调用会被 [`Runner`](src/sandbox/podman.rs#L140) 的 `Mutex` 串行化。
3. **超时分层**：单次 Python 执行默认 `exec_timeout = 30s`，容器内用 `SIGALRM` 做软超时，宿主侧再等 5 秒做硬超时；硬超时返回 `SandboxError::HardTimeout`，意味着 runner 状态可能不可靠，需要重建 sandbox 会话。容器本身还有 300 秒的 `--timeout` 寿命限制（仅 Podman 支持该参数）。
4. **技能按需读取**：技能只在系统提示词里出现名称和描述，模型需要时用 `bash_tool` 执行 `cat` 读取完整 `SKILL.md`。技能数量增加不会线性撑大上下文，但依赖模型主动判断何时读取。
5. **默认断网**：`NetworkPolicy::Disabled` 是默认值，容器内 Python 不能直接访问互联网；需要外部数据时通过 `SandboxTool` 在宿主机执行受控的网络工具（例如 `WikipediaRevisions`）。
6. **当前验证状态**：库单元测试 108 项通过，`cargo check --all-targets` 通过；容器集成测试需要 Podman 与 `localhost/ai-agent-sandbox:latest` 镜像，在未安装 Podman 的环境中会保持 ignored。

## 10. 设计深度分析

本节从设计者视角进一步分析沙箱的威胁模型、模块边界、生命周期、协议状态机、故障模型与残余风险。

### 10.1 设计目标与威胁模型

**威胁模型**：LLM 生成的 Python / bash 代码被视为不可信输入；容器是主要的隔离边界，宿主侧的路径校验、确认门和工具白名单是纵深防御。协议层只保证正常路径下的健壮性，不承担防篡改职责。

信任边界与能力暴露面：

```mermaid
flowchart LR
  subgraph Host["宿主机（可信边界内）"]
    Gate["Agent 确认门<br/>危险工具需用户批准"] --> Path["路径安全校验<br/>路径与符号链接校验"]
    Path --> SB["PodmanSandbox + bridge<br/>协议分发宿主工具"]
    SB --> Res["宿主资源<br/>文件 / 网络 / Agent 状态"]
  end
  subgraph Container["容器（不可信代码）"]
    Code["LLM 生成代码<br/>Python / bash"]
    WS["/workspace<br/>唯一可写挂载"]
    Skills["/skills:ro<br/>只读技能目录"]
    AgentDir["/opt/agent:ro<br/>只读 runner.py"]
  end
  SB <-->|"JSON 行协议"| Code
```

核心设计目标：

1. **保护宿主**：限制文件系统、网络、进程与资源；所有跨边界的操作在宿主侧校验。
2. **支持持续迭代分析**：Python 变量、函数与 import 跨多次调用保留。
3. **返回结构化结果**：stdout、stderr、最后一个表达式的值、异常信息分开返回。
4. **离线容器 + 受控扩展**：需要外部能力时通过 `SandboxTool` 桥接回宿主，而不是让容器联网。
5. **可测试、可替换**：工具层不依赖 Podman，无需真实容器即可做单元测试。

### 10.2 模块边界与依赖方向

- **领域端口**：[`CodeExecutor`](src/sandbox/mod.rs#L65) 只定义 `run_python`、`run_bash`、`write_file`、`shutdown`。
- **基础设施适配器**：[`PodmanSandbox` 的 `impl CodeExecutor`](src/sandbox/podman.rs#L289) 是唯一知道 Podman 命令与协议细节的实现。
- **应用层工具**：[`ExecutePythonTool`](src/tools/code/execute_python.rs#L16)、[`BashTool`](src/tools/code/bash.rs#L29)、[`UploadFileTool`](src/tools/code/upload.rs#L49) 只负责参数解析、结果格式化与确认策略。
- **组合根**：[`register_code_tools`](src/tools/code/mod.rs#L27) 读取配置、创建适配器、注册工具并拼接提示词。
- **值对象与策略**：[`ExecutionResult`](src/sandbox/mod.rs#L37)、[`CommandResult`](src/sandbox/mod.rs#L57)、[`WorkspacePath`](src/sandbox/workspace.rs#L8) 是纯数据；[`settings_from`](src/sandbox/config.rs#L21) 通过注入 `get` 闭包读取环境变量，便于测试。
- **能力端口**：[`SandboxTool`](src/sandbox/bridge.rs#L10) 与 `Tool` 刻意分离，且不接收 `ExecutionContext`，避免沙箱代码依赖或修改 Agent 状态。

依赖方向保证了测试可以替换基础设施：`FakeExecutor` 替换真实容器，[`build_run_args`](src/sandbox/podman.rs#L63) 是纯函数，[`WorkspacePath::parse`](src/sandbox/workspace.rs#L11) 可独立测试。

### 10.3 生命周期与所有权

[`PodmanSandbox::start_with_tools`](src/sandbox/podman.rs#L191) 体现 RAII 思路：

1. 生成随机容器名、创建工作区、把 `runner.py` 写入临时目录。
2. `podman run -d --rm ... sleep infinity` 启动容器；容器 PID1 只是占位。
3. `podman exec -i ... python -u /opt/agent/runner.py` 启动常驻 runner，接管 stdin/stdout；`stderr` 被丢弃（[src/sandbox/podman.rs:221](src/sandbox/podman.rs#L221)），`kill_on_drop(true)` 保证子进程随宿主退出。
4. 任何一步失败都会显式清理容器；局部 `PodmanSandbox` 析构时 [`Drop`](src/sandbox/podman.rs#L343) 再执行一次阻塞的 `podman rm -f` 兜底。
5. `_runtime_dir` 字段保证只读挂载的 `runner.py` 在沙箱存活期间不被删除。

一个 `PodmanSandbox` 对应一个容器、一个常驻 runner、一份 `_globals`、一个工作区，且在进程内被所有会话共享。单用户 CLI 下这是高效率复用；多会话/多用户场景需要按会话创建或重置，以避免状态串用。

### 10.4 协议与执行模型

协议是 JSON Lines，宿主侧由 [`Runner`](src/sandbox/podman.rs#L140) 封装：

- **请求带自增 `id`**：[`run_python`](src/sandbox/podman.rs#L290) 发送 `{"type":"exec","id":...,"code":...,"timeout":...}`。
- **单飞行**：`runner: Mutex<Runner>` 让 Python 调用串行化，避免竞争 stdin/stdout 与 `_globals`。
- **穿插服务端请求**：[`exchange`](src/sandbox/podman.rs#L270) 等待匹配 `id` 的 `result` 时，会处理 runner 发来的 `tool_call`，调用 [`dispatch`](src/sandbox/bridge.rs#L45) 并把回复写回。
- **状态与 AST 处理**：[`_run`](src/sandbox/runner.py#L50) 在模块级 `_globals` 中执行代码；最后一条表达式会单独 `eval`，其 `repr` 作为 `value` 返回。
- **错误即数据**：[src/sandbox/runner.py:65](src/sandbox/runner.py#L65) 捕获 `BaseException`，将异常打包进 `error`，runner 进程继续存活。
- **协议通道保护**：`_proto_out` 保存原始 stdout，用户代码的 `print` 被 `redirect_stdout` 重定向到 `StringIO`。

协议状态机可以简化为：

```mermaid
stateDiagram-v2
  [*] --> Idle
  Idle --> Executing: 宿主发送 exec, id=N
  Executing --> ToolCallWait: Python 调用 _call_tool
  ToolCallWait --> Executing: 宿主回复 JSON 行
  Executing --> Idle: runner 返回 result, id=N
  Executing --> Poisoned: 宿主硬超时
  Poisoned --> [*]: 需要重建 sandbox
```

两个隐含假设：

1. **`_call_tool` 假设单线程调用**：它不是线程安全的，Python 多线程并发调用宿主工具会导致协议行交错。
2. **`bash_tool` 不走 runner 协议**：[`run_bash`](src/sandbox/podman.rs#L309) 是独立的 `podman exec`，不持有 runner 的 `Mutex`，可以与 Python 并发并共享 `/workspace`。

### 10.5 超时与故障模型

三层超时与故障升级：

```mermaid
flowchart TD
  Soft["软超时：exec_timeout（默认 30s）<br/>SIGALRM → _Timeout(BaseException)<br/>返回 error，runner 存活"]
  Hard["宿主硬超时：exec_timeout + 5s<br/>tokio::time::timeout → HardTimeout<br/>协议可能失步"]
  Life["容器寿命：300s（仅 podman --timeout）<br/>容器被杀 → stdout EOF → Protocol error"]
  Soft -.->|"runner 仍未返回"| Hard
  Hard -.->|"仍未重建"| Life
```

| 层级 | 机制 | 结果 | 可恢复性 |
| --- | --- | --- | --- |
| 软超时（默认 30s） | 容器内 `SIGALRM` → [`_Timeout(BaseException)`](src/sandbox/runner.py#L16) | 作为 `error` 返回，[`finally`](src/sandbox/runner.py#L72) 取消定时器 | 可恢复，runner 继续存活，部分状态修改不回滚 |
| 宿主硬超时（`exec_timeout + 5s`） | [`tokio::time::timeout`](src/sandbox/podman.rs#L303) 包住 `exchange` | 返回 `SandboxError::HardTimeout` | 当前不可自动恢复；协议可能失步，需要重建 sandbox |
| 容器寿命（默认 300s） | Podman `--timeout=300`（[src/sandbox/podman.rs:93](src/sandbox/podman.rs#L93)） | 容器被杀，下次读到 EOF → `Protocol` 错误 | 需要重建 sandbox |
| bash 超时 | 容器内 `timeout -s KILL`（[src/sandbox/podman.rs:311](src/sandbox/podman.rs#L311)） | 返回退出码 | 无宿主侧硬超时兜底 |
| runner 异常退出 | [`Runner::recv`](src/sandbox/podman.rs#L158) 读到 EOF | `Protocol("runner closed its stdout")` | 需要重建 sandbox |

需要特别理解的几个故障细节：

- **硬超时会让协议失步**：`tokio::time::timeout` 只是取消 `exchange` future，不会杀掉或重置 runner。如果 runner 正阻塞在 `_call_tool` 等待宿主回复，下一条 `exec` JSON 会被它当作上一条 `tool_call` 的回复读走；随后返回的旧 id `result` 会被 [`exchange`](src/sandbox/podman.rs#L282) 当作过期消息忽略，宿主继续等待直到再次超时。
- **硬超时覆盖了宿主工具调用**：`exchange` 内的 `dispatch` await 也计入硬超时，因此耗时超过 `exec_timeout + 5s` 的 `SandboxTool::call` 也会触发 `HardTimeout`。
- **输出限制不对称**：Python `stdout`/`stderr` 有 [`_MAX_CHARS = 100_000`](src/sandbox/runner.py#L13) 截断，但 `value`（[src/sandbox/runner.py:64](src/sandbox/runner.py#L64)）、`traceback`（[src/sandbox/runner.py:69](src/sandbox/runner.py#L69)）、bash 输出和上传文件大小都没有上限。
- **恢复能力尚未实现**：错误信息要求重建 sandbox，但工具持有创建时传入的 `Arc<dyn CodeExecutor>`，当前没有自动重建或重置流程。

### 10.6 安全不变量与残余风险

| 不变量 | 保证方式 | 代码位置 |
| --- | --- | --- |
| 容器不能直接访问宿主文件系统 | 最小挂载面 + 只读 rootfs | [`build_run_args`](src/sandbox/podman.rs#L63) |
| 容器不能直接联网 | `--network=none`（默认 `NetworkPolicy::Disabled`） | [src/sandbox/podman.rs:82](src/sandbox/podman.rs#L82) |
| 容器不能提权或耗尽资源 | `--cap-drop=ALL`、`no-new-privileges`、memory/cpu/pids 限制 | [src/sandbox/podman.rs:69](src/sandbox/podman.rs#L69) |
| 宿主写入不越界、不跟随符号链接 | `WorkspacePath::parse` + `reject_symlinks` | [`workspace.rs:11`](src/sandbox/workspace.rs#L11)、[`podman.rs:109`](src/sandbox/podman.rs#L109) |
| 上传只读白名单目录 | `canonicalize` 后检查 `starts_with(root)` 且为普通文件 | [`UploadPolicy::check`](src/tools/code/upload.rs#L20) |
| 宿主能力仅通过白名单暴露 | `SandboxTool` 注册表 + `dispatch` | [`bridge.rs:45`](src/sandbox/bridge.rs#L45) |
| 危险操作需用户批准 | 执行类工具 `requires_confirmation = true` | [`execute_python.rs:54`](src/tools/code/execute_python.rs#L54) |

**残余风险与设计边界：**

1. **确认只在入口做一次**：批准一次 `execute_python` 后，代码内部可以多次调用任意已注册的 `SandboxTool`，不会逐次确认。因此 `sandbox_tool_set()` 中的工具必须是只读/低风险、参数经过校验的能力。
2. **宿主写入存在 TOCTOU 窗口**：[`write_into_workspace`](src/sandbox/podman.rs#L125) 先检查符号链接再写入；`bash_tool` 或后台进程可在检查与写入之间把目录替换为符号链接。更稳妥的实现是使用 `openat` + `O_NOFOLLOW`（Linux 可用 `openat2` + `RESOLVE_BENEATH`）逐级打开。
3. **容器默认以 root 运行**：[`sandbox/Containerfile`](sandbox/Containerfile#L1) 未设置 `USER`。建议在镜像中创建普通用户，作为额外纵深防御。
4. **磁盘与输出配额不完整**：`/workspace` 是宿主 bind mount，没有磁盘配额；`value`、`traceback`、bash 输出、上传文件大小没有上限。
5. **协议不是安全边界**：用户代码可通过 `sys.__stdout__` 或 `__main__._proto_out` 写入原始协议行，扰乱 JSON 协议；宿主隔离依赖容器本身。
6. **单容器跨会话共享**：`_globals`、`/workspace`、`/skills`、`tools` 绑定在 `PodmanSandbox` 实例上，CLI 单用户复用效率高，多会话场景需要隔离或重置。

### 10.7 设计评析与改进优先级

**优点：**

- 端口与适配器分层清晰，工具层与 Podman 解耦，测试性好。
- RAII 生命周期管理完整，启动失败路径与 `Drop` 都有清理兜底。
- 软超时、硬超时、容器寿命形成三层防线，软超时使用 `BaseException` 防止被用户代码吞掉。
- 宿主工具桥接把离线隔离与受控能力扩展结合得自然。
- 路径校验、上传白名单、符号链接检查都在宿主侧，符合“容器不可信”的威胁模型。

**改进优先级建议：**

1. **可恢复性**：增加 sandbox 健康检查与自动重建；`HardTimeout`、`Protocol` 错误后销毁旧容器并重建 runner；让工具持有可替换的执行器代理。
2. **超时与输出预算对齐**：为 `run_bash` 增加宿主侧硬超时；把 `dispatch` 耗时从 Python 执行超时中剥离或单独设工具超时；对 `value`、`traceback`、bash 输出、上传大小设置上限。
3. **安全加固**：镜像使用非 root 用户；工作区写入使用防 TOCTOU 的原子打开方式；增加工作区磁盘配额或清理策略。
4. **协议健壮性**：为 `_call_tool` 加锁或明确禁止多线程并行桥接；捕获 runner stderr 用于诊断；检测 runner 子进程退出并及时标记失效。
5. **多会话隔离**：桌面端或多会话服务中按会话创建/重置沙箱，避免 `_globals` 和工作区状态串用。
