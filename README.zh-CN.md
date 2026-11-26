# RISE BM25 Enhanced

[English](README.md) · 简体中文

RISE BM25 Enhanced 是一个面向自有文档的检索问答与评测系统。它基于 [RISE](https://github.com/texttron/RISE/tree/32672b59ead8381decae7d412f05bb53d399946a) 的文档检索流程。模型先找候选文档，再定位相关证据片段，必要时回到原文核实后作答。

评测方提供自己的文档、题集和模型服务地址。仓库只提供运行代码、文档和回归测试。下文的可复制示例会在临时目录生成虚构文本和题目。

## 系统设计

~~~mermaid
flowchart LR
    C["UTF-8 文档"] --> I["本地建索引"]
    I --> D["文档级 BM25 索引"]
    I --> P["片段级 BM25 索引"]
    Q["JSONL 题单"] --> A["RISE 智能体"]
    A --> S["search 检索文档"]
    D --> S
    S --> V["候选目录：q001、q002、all"]
    V --> H["search_chunks 定位片段"]
    P --> H
    V --> R["read 或沙箱内的 bash"]
    H --> A
    R --> A
    A --> O["答案、运行轨迹和 token 汇总"]
~~~

相比原版 RISE 的文档检索与查阅流程，这个版本增加了 **按查询隔离候选目录、在目录内检索证据片段、按文档排名重排 `rg` 结果，以及证据充分时停止检索**。

1. **在本地构建两类索引。** 文档级 BM25 给整篇文档排序。片段索引用 SQLite 保存原文片段，按 `cl100k_base` 分词，每个片段最多 **300 token**，相邻片段目标重叠 **40 token**。片段 BM25 的统计量在入库时按全库计算，随后用于各个检索范围内的打分。两类索引均使用英文停用词和词干处理。建索引阶段不调用模型 API。
2. **先召回文档，再找证据。** `search` 在全库做文档检索，每条不同的查询创建一个稳定的候选目录，如 `q001`，最多纳入 **1,000 篇文档**，预览前 **10 篇**。同样的查询会复用该目录。`all` 是本题已召回文档的去重并集。`search_chunks` 在指定的一个或多个候选目录内检索，每次合计最多返回 **5 个片段**，跳过本题已返回过的片段。
3. **回看原文，证据充分时作答。** 片段结果包含正文、候选目录、相对文件路径和原文位置。模型可用 `read` 核实上下文，或在有明确匹配线索时用沙箱内的 `bash` 执行 `rg`。对支持重排的 `rg` 模式，系统先按文档检索排名排序，再交给 `head` 等下游命令。提示词引导模型在证据足够时停止，最多 **50 轮常规模型调用**，必要时追加 **1 轮最终作答**。

回答下文第一道示例题时，模型可能这样调用工具：

| 工具调用 | 用途 |
| --- | --- |
| `search({"queries":["unopened item returns"]})` | 召回候选文档并取得目录，例如 `q001`。 |
| `search_chunks({"query":"return period unopened","directories":["q001"]})` | 定位包含退货期限的片段。 |
| `read({"cwd":"q001","file_path":"policies/returns.txt"})` | 回到原文核实具体条件。 |

每道题有独立的工作区。对于语料，`bash` 沙箱只读挂载本次工具调用选定的候选视图，沙箱没有网络访问。问答阶段会将问题和工具返回的证据发送给配置的模型服务。启用内置评分后，评分阶段还会向该服务发送参考答案。处理内部数据时，请使用获准的端点，并按语料的访问权限管理运行轨迹。

## 环境要求

- Linux、Python 3.10、Bash、ripgrep 和 [bubblewrap](https://github.com/containers/bubblewrap)。沙箱依赖 Linux 命名空间及 `/usr/bin/python3`，后者用于执行 `rg` 重排脚本。运行器会在发送问答请求前检查沙箱。
- 兼容 OpenAI **Chat Completions** 的端点，支持函数工具调用、`max_tokens`、`temperature` 和完整的 `usage`。若使用内置评分，端点还需支持 JSON 响应模式。
- 足够的内存用于构建文档 BM25 索引，以及足够的磁盘空间保存语料、两类索引和运行轨迹。

在仓库根目录执行：

~~~bash
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
~~~

首次建索引时，如本地缺少 `cl100k_base` 词表，`tiktoken` 会填充缓存。离线环境可将 `TIKTOKEN_CACHE_DIR` 指向预先准备好的缓存。

## 端到端使用示例

### 1. 生成示例输入并建立索引

在仓库根目录运行。示例文件会生成在仓库之外的临时目录。这里保留英文虚构文档和问题，以对应系统默认的英文 BM25 分词和检索配置。

~~~bash
demo="$(mktemp -d)"
mkdir -p "$demo/corpus/policies"

cat > "$demo/corpus/policies/returns.txt" <<'EOF'
Unopened items can be returned within 30 days of delivery.
EOF

cat > "$demo/corpus/policies/replacements.txt" <<'EOF'
Customer Operations approves urgent replacements.
EOF

cat > "$demo/questions.jsonl" <<'EOF'
{"id":"q-001","question":"What is the return period for unopened items?","gold_answers":["30 days from delivery"]}
{"id":"q-002","question":"Which team approves an urgent replacement?","gold_answers":["Customer Operations"]}
EOF

python -m rise_bm25 index \
  --corpus "$demo/corpus" \
  --index "$demo/index"
~~~

实际使用时，把 UTF-8 纯文本按一篇文档一个 `.txt` 文件放入语料目录。支持子目录，文档 ID 为相对于语料根目录的路径。题单用 JSONL，每行包括唯一的字符串 `id`、非空的 `question`，以及可选的字符串列表 `gold_answers`。请将题单、索引和运行输出分别放在语料目录之外。只要语料及索引配置一致，不同题集可以复用同一份索引。

### 2. 接入模型并运行问答

在步骤 1 的同一个 shell 中设置以下变量，把占位值改为内部服务的实际参数。通过获准的密钥管理方式将 `RISE_API_KEY` 注入环境。

~~~bash
export RISE_BASE_URL='https://llm.example.com/v1'   # Replace with your endpoint.
export RISE_MODEL='your-served-model'              # Model ID in requests.
export RISE_RESPONSE_MODEL='your-returned-model-id' # Model ID in responses.

python -m rise_bm25 run \
  --corpus "$demo/corpus" \
  --questions "$demo/questions.jsonl" \
  --index "$demo/index" \
  --output "$demo/run" \
  --concurrency 3
~~~

并发数控制同时执行的题目数。运行器会核对 API 响应中的模型 ID。若需要使用题单中的 `gold_answers` 评分，请在首次运行时加上 `--judge`。中断后使用原命令和原输出目录继续，运行器会跳过已完成的问答及有效评分。独立复跑或更换配置时，请指定新的输出目录。

### 3. 查看答案和指标

~~~bash
cat "$demo/run/answers.jsonl"
python -m json.tool "$demo/run/summary.json"
~~~

比较 token 时，先检查 `successful_qa` 和 `qa_usage_complete`。示例原文支持的答案分别是「送达后 30 天内」和「Customer Operations」。内部评测可直接把 `answers.jsonl` 交给自己的评分系统。

## 输出文件与对比口径

| 文件 | 内容 |
| --- | --- |
| `answers.jsonl` | 每道已尝试题目的输入 ID、生成答案、执行状态和 API 用量。 |
| `summary.json` | 完成情况、总 token、平均 token、中位数、P90、平均轮次和耗时。启用内置评分时同时记录评分覆盖率。 |
| `config.json` | 语料、索引、题单、代码和模型端点的配置指纹。 |
| `qa/<id-hash>/attempt_*/` | 每次尝试的结果、智能体轨迹及 HTTP 请求体和响应体。轨迹不记录 HTTP 请求头，HTTP 和智能体记录会遮盖配置的 API key。 |

问答 token 以完成问答的尝试为准，包含 API 上报的缓存输入 token。失败尝试及评分请求不计入这些汇总，缺失用量会单独标记。内置准确率为 0–4 分的平均值除以 4，全部题目完成评分后才是最终值。对比两套系统时，请使用相同语料、题单、模型和并发，同时报告 token 分布及答案质量。

离线回归命令为 `python -m unittest discover -s tests -v`。测试使用合成输入和模拟 API。把 `RISE_TEST_RG` 设置为 ripgrep 的绝对路径，可一并测试 Linux 沙箱。

## 代码目录

~~~text
rise_bm25/
  __main__.py         index 和 run 的命令行入口
  inputs.py           校验语料和题单，构建与校验索引
  evaluate.py         问答调度、可选评分、断点恢复和指标汇总
  workspaces.py       每题的候选目录及证据工具
  sandbox.py          bash 工具的隔离执行
  ranked_rg.py        按文档检索排名重排 ripgrep 输出
  service.py          Chat Completions 客户端、轨迹和凭据处理
  storage.py          文件原子写入、指纹计算和用量统计
  system_prompt.txt   智能体系统提示词
  tools.json          工具参数定义
  judge.txt           可选评分规则
  rise/               智能体循环、BM25 索引、基础工具和 API 重试
tests/
  test_delivery.py    使用临时合成输入的端到端回归测试
~~~

## 来源与许可

智能体和检索流程改编自 [texttron 的 RISE](https://github.com/texttron/RISE)，仓库保留上游的 [MIT 许可](LICENSE)。可选评分提示词来自 [RARG 评分规则](https://github.com/oahnuyz/community_view/blob/ceb0b0ed041c092228ecead79feae05c2bb4f283/prompts/judge.txt)。
