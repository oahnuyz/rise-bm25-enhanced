# RISE BM25 Enhanced

English · [简体中文](README.zh-CN.md)

RISE BM25 Enhanced is a retrieval agent for evaluating question answering over your own documents. It builds on the document-based workflow from [RISE](https://github.com/texttron/RISE/tree/32672b59ead8381decae7d412f05bb53d399946a). The agent can search for candidate documents, find likely evidence at passage level, and verify it against the original text before answering.

Bring your own corpus, questions, and model endpoint. The repository ships the runner, documentation, and a regression test whose inputs are generated in memory or in a temporary directory. The example below uses fictional text written directly in the README.

## System design

~~~mermaid
flowchart LR
    C["UTF-8 documents"] --> I["Local indexing"]
    I --> D["Document BM25 index"]
    I --> P["Chunk BM25 index"]
    Q["Question JSONL"] --> A["RISE agent"]
    A --> S["search"]
    D --> S
    S --> V["Candidate directories: q001, q002, all"]
    V --> H["search_chunks"]
    P --> H
    V --> R["read or sandboxed bash"]
    H --> A
    R --> A
    A --> O["Answers, traces, and token summary"]
~~~

1. **Build two local indexes from the same corpus.** Document BM25 ranks whole documents. The chunk index stores original text in SQLite, using up to **300 `cl100k_base` tokens** per chunk and a **40-token target overlap**. Chunk BM25 statistics are computed across the indexed corpus once and reused when scoring within a scope. Both indexes use English stop words and stemming. Indexing makes no model requests.
2. **Retrieve candidates, then locate evidence.** `search` runs document BM25 against the full corpus. Each distinct query gets a directory such as `q001`, with up to **1,000** documents and a preview of up to **10**. Repeating a query reuses its directory. `all` is the deduplicated union of what this question's searches retrieved. `search_chunks` runs inside one or more of those directories and returns up to **5** chunks total per call. Results already returned for the same question are skipped.
3. **Verify against the original and stop.** A chunk result gives its text, directory, relative file path, and positions in the original document. The agent can verify the passage with `read` or use `bash` for focused checks such as an exact `rg` match. Supported `rg` modes rank matches by document retrieval rank before downstream commands such as `head` run. The prompt asks the agent to answer when the evidence is sufficient, with a ceiling of **50 regular model turns plus one final answer turn**.

For example, the agent might issue these calls while answering the first sample question below:

| Tool call | Purpose |
| --- | --- |
| `search({"queries":["unopened item returns"]})` | Retrieve candidate documents and get a directory such as `q001`. |
| `search_chunks({"query":"return period unopened","directories":["q001"]})` | Locate passages that contain the return window. |
| `read({"cwd":"q001","file_path":"policies/returns.txt"})` | Check the exact wording in the source document. |

Each question has a separate workspace. The `bash` sandbox mounts only the selected candidate view for corpus access, exposes it read-only, and has no network access. The model endpoint receives questions and whatever evidence the tools return. The optional judge runs after QA and also receives the reference answers. Choose an approved endpoint and store run traces with the same access controls as the corpus.

## Requirements

- Linux with Python 3.10, Bash, ripgrep, and [bubblewrap](https://github.com/containers/bubblewrap). The sandbox uses Linux namespaces and `/usr/bin/python3` for the ranked ripgrep helper. The runner checks the sandbox before sending QA requests.
- An OpenAI-compatible **Chat Completions** endpoint with function tool calls, `max_tokens`, `temperature`, and complete `usage`. The optional judge also needs JSON response mode.
- Memory for document BM25 indexing and disk space for the corpus, both indexes, and run traces.

From the repository root:

~~~bash
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
~~~

The first index build fills the `cl100k_base` tokenizer cache if needed. Set `TIKTOKEN_CACHE_DIR` to a pre-populated cache in a network-restricted environment.

## End-to-end example

### 1. Create sample inputs and build the indexes

Run from the repository root. This creates the sample outside the checkout.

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

For your own run, store one UTF-8 document per `.txt` file under the corpus directory. Subdirectories are supported and relative paths serve as document IDs. Questions are JSONL with a unique string `id`, a nonempty `question`, and optional `gold_answers` as a list of strings. Keep questions, indexes, and run outputs in separate paths outside the corpus. An existing index can be reused across question sets as long as the corpus and index settings match.

### 2. Run QA with your model endpoint

Set the following values in the same shell as step 1. Inject `RISE_API_KEY` into the environment through your approved secret store.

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

Concurrency limits active questions. The runner checks the returned model ID against the expected ID. Add `--judge` to the first run command if you want to score against the JSONL reference answers. For an interrupted run, repeat the same command and use the same output directory. The runner skips completed answers and valid scores. Start with a new output directory for a fresh repeat or a configuration change.

### 3. Inspect answers and metrics

~~~bash
cat "$demo/run/answers.jsonl"
python -m json.tool "$demo/run/summary.json"
~~~

Check `successful_qa` and `qa_usage_complete` before comparing token use. For the sample, the source documents support a 30-day window and Customer Operations. For an internal evaluation, pass `answers.jsonl` to your own scorer or use the built-in judge.

## Outputs and comparison

| File | Contents |
| --- | --- |
| `answers.jsonl` | One answer row per attempted question, with its input ID, answer, status, and API usage. |
| `summary.json` | Coverage, total and mean tokens, median and P90 tokens, mean rounds and latency, plus score coverage when judging is enabled. |
| `config.json` | Fingerprints of the corpus, index, questions, code, and configured endpoint. |
| `qa/<id-hash>/attempt_*/` | Per-attempt result, agent trace, and HTTP request and response bodies. HTTP headers are omitted and the configured API key is redacted from HTTP and agent records. |

QA token metrics use completed answer attempts and include cached input where reported. Failed attempts and judge requests are outside those totals. The summary flags missing usage. Built-in accuracy is the mean 0–4 judge score divided by four and is final when every question has a score. To compare two systems, use the same corpus, questions, model, and concurrency, and report both token distribution and answer quality.

Run the offline regression check with `python -m unittest discover -s tests -v`. It uses synthetic inputs and a mock API. Set `RISE_TEST_RG` to the absolute ripgrep path to also exercise the Linux sandbox.

## Code layout

~~~text
rise_bm25/
  __main__.py         CLI for index and run
  inputs.py           Corpus and question validation, index build and verification
  evaluate.py         QA scheduling, optional judging, resume, and summaries
  workspaces.py       Per-question candidate directories and evidence tools
  sandbox.py          Isolated execution of the bash tool
  ranked_rg.py        Retrieval-ranked ripgrep wrapper
  service.py          Chat Completions client, traces, and credential handling
  storage.py          Atomic files, input fingerprints, and usage accounting
  system_prompt.txt   Agent instructions
  tools.json          Tool schemas
  judge.txt           Optional scoring rubric
  rise/               Agent loop, BM25 indexes, core tools, and bounded API retries
tests/
  test_delivery.py    End-to-end test with temporary synthetic inputs
~~~

## Credits and license

The agent and retrieval behavior are adapted from [RISE by texttron](https://github.com/texttron/RISE). This repository retains the upstream [MIT license](LICENSE). The optional scoring prompt is from the [RARG evaluation rubric](https://github.com/oahnuyz/community_view/blob/ceb0b0ed041c092228ecead79feae05c2bb4f283/prompts/judge.txt).
