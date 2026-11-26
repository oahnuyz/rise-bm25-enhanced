"""Evaluate a set of questions against the same immutable corpus index."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
import re
from statistics import mean, median

from .inputs import check_separate, exclusive_lock, inventory, read_questions, verify_index
from .rise.agent import Agent
from .rise.chunks import ChunkIndex, DEFAULT_TOP_K
from .rise.retrieval import load_index, retrieve
from .sandbox import Sandbox, check_sandbox
from .service import Activity, Endpoint, QA_MAX_TOKENS, TEMPERATURE, client_for, retry_logger
from .storage import atomic_json, atomic_text, digest, new_attempt, now, read_json, safe_id, sha, usage_totals
from .workspaces import QueryWorkspaces

PACKAGE = Path(__file__).parent
MAX_TURNS = 50
QUESTION_TIMEOUT = 3600
OUTER_ATTEMPTS = 3
DOC_TOP_K = 1000
PREVIEW = 10


class Evaluation:
    def __init__(self, corpus, index, output, rg, questions, manifest, endpoint, workers, judge):
        self.corpus = corpus
        self.output = output
        self.rg = rg
        self.questions = questions
        self.endpoint = endpoint
        self.workers = workers
        self.judge = judge
        self.activity = Activity()
        self.qa_activity = Activity()
        self.judge_activity = Activity()
        self.system_prompt = (PACKAGE / "system_prompt.txt").read_text(encoding="utf-8").removesuffix("\n")
        self.tools = read_json(PACKAGE / "tools.json")
        self.judge_template = (PACKAGE / "judge.txt").read_text(encoding="utf-8") if judge else None
        self.config = {
            "schema": 1,
            "corpus_sha256": manifest["corpus_sha256"],
            "index_sha256": digest(manifest["files"]),
            "questions_sha256": digest(questions),
            "question_count": len(questions),
            "qa_concurrency": workers,
            "judge": judge,
            "model": endpoint.identity(),
            "max_turns": MAX_TURNS, "forced_final_turn": True,
            "max_tokens": QA_MAX_TOKENS, "temperature": TEMPERATURE,
            "wall_clock_seconds": QUESTION_TIMEOUT, "reasoning_controls": "omitted",
            "rg_sha256": sha(rg),
            "code": {p.relative_to(PACKAGE).as_posix(): sha(p) for p in sorted(PACKAGE.rglob("*"))
                     if p.is_file() and p.suffix in {".py", ".txt", ".json"}},
            "packages": {p: version(p) for p in ("bm25s", "PyStemmer", "numpy", "scipy", "tiktoken", "httpx", "openai")},
        }
        self.signature = digest(self.config)
        config_file = output / "config.json"
        if config_file.exists():
            if read_json(config_file) != self.config:
                raise ValueError("Run configuration changed. Choose a new output directory")
        elif any(p.name != "run.lock" for p in output.iterdir()):
            raise ValueError("Choose an empty output directory for a new run")
        else:
            atomic_json(config_file, self.config)
        self.document_index, self.doc_ids = load_index(index / "documents")
        self.chunk_index = ChunkIndex(index / "chunks")

    def case_root(self, q):
        return self.output / "qa" / safe_id(q["id"])

    def saved(self, q, name):
        path = self.case_root(q) / name
        if not path.is_file():
            return None
        row = read_json(path)
        if row and (row["signature"] != self.signature or row["id"] != q["id"]):
            raise ValueError("Saved case does not match the run configuration")
        return row

    def answer(self, q):
        root = self.case_root(q)
        attempt = new_attempt(root)
        client, transport = client_for(attempt, self.endpoint, "qa", self.qa_activity)
        result = {"id": q["id"], "question": q["question"], "signature": self.signature,
                  "attempt": str(attempt.relative_to(self.output)), "status": "failed", "started_at": now()}
        try:
            views = QueryWorkspaces(workspace=attempt / "workspace", corpus=self.corpus,
                                    chunk_index=self.chunk_index, k=DOC_TOP_K,
                                    preview=PREVIEW, chunk_top_k=DEFAULT_TOP_K,
                                    retrieve=lambda query, k: retrieve(self.document_index, self.doc_ids, query, k))
            sandbox = Sandbox(views, attempt / "scratch", self.rg)
            agent = Agent(client=client, model=self.endpoint.model, tool_specs=self.tools,
                          tools={"search": views.search, "search_chunks": views.search_chunks,
                                 "read": views.read, "bash": views.bash(sandbox.execute)},
                          max_turns=MAX_TURNS, per_call_max_tokens=QA_MAX_TOKENS,
                          temperature=TEMPERATURE, max_retries=OUTER_ATTEMPTS,
                          wall_clock_timeout_sec=QUESTION_TIMEOUT, coerce_final_on_max_turns=True,
                          retry=retry_logger(attempt))
            run = agent.run(system_prompt=self.system_prompt, user_prompt="QUESTION:\n" + q["question"])
            choice = ((transport.last_payload or {}).get("choices") or [{}])[0]
            valid = (
                run.terminated_reason in {"done", "coerced_max_turns"}
                and bool(run.final_answer.strip()) and choice.get("finish_reason") == "stop"
                and transport.first_send is not None and transport.last_final is not None
                and transport.last_response == transport.last_final and not transport.protocol_errors
            )
            result.update(status="complete" if valid else "failed", answer=run.final_answer,
                          iteration=len(run.turns), terminated_by=run.terminated_reason,
                          finish_reason=choice.get("finish_reason"), tool_counts=run.tool_call_breakdown,
                          protocol_errors=transport.protocol_errors, error=run.error,
                          elapsed_seconds=transport.last_final - transport.first_send if valid else None)
            atomic_json(attempt / "trace.json", self.endpoint.redact(asdict(run)))
        except Exception as exc:
            result["error"] = str(exc)
        finally:
            client.close()
        result.update(usage=usage_totals(transport.events), finished_at=now())
        result = self.endpoint.redact(result)
        atomic_json(attempt / "result.json", result)
        atomic_json(root / "result.json", result)

    def score(self, q):
        answer = self.saved(q, "result.json")
        root = self.case_root(q)
        attempt = new_attempt(root / "judge")
        client, transport = client_for(attempt, self.endpoint, "judge", self.judge_activity)
        values = {"question": q["question"], "gold_answers_joined_by_pipe": " | ".join(q["gold_answers"]),
                  "generated_answer": answer["answer"]}
        prompt = re.sub(r"\{(question|gold_answers_joined_by_pipe|generated_answer)\}",
                        lambda m: values[m[1]], self.judge_template)
        record = {"id": q["id"], "signature": self.signature, "status": "failed",
                  "answer_sha256": digest(answer["answer"]), "attempt": str(attempt.relative_to(self.output))}
        try:
            response = retry_logger(attempt)(client, model=self.endpoint.model,
                         messages=[{"role": "user", "content": prompt}], temperature=TEMPERATURE,
                         response_format={"type": "json_object"}, max_retries=OUTER_ATTEMPTS)
            choice = response.choices[0]
            value = json.loads(choice.message.content or "")
            if (choice.finish_reason != "stop" or transport.protocol_errors or not isinstance(value, dict)
                    or type(value.get("score")) is not int or not 0 <= value["score"] <= 4
                    or not isinstance(value.get("reasoning"), str) or not value["reasoning"].strip()):
                raise ValueError("Expected a valid judge score between 0 and 4 with reasoning")
            record.update(status="complete", score=value["score"], reasoning=value["reasoning"])
        except Exception as exc:
            record["error"] = str(exc)
        finally:
            client.close()
        record = self.endpoint.redact(record)
        atomic_json(attempt / "result.json", record)
        atomic_json(root / "evaluation.json", record)

    def summary(self, stage):
        records = [row for q in self.questions if (row := self.saved(q, "result.json"))]
        good = [row for row in records if row["status"] == "complete"]
        scores = []
        if self.judge:
            for q in self.questions:
                row = self.saved(q, "evaluation.json")
                if row and row["status"] == "complete":
                    scores.append(row["score"])
        usage = [row["usage"] for row in good]
        total = sorted(row["total_tokens"] for row in usage)
        result = {
            "stage": stage, "updated_at": now(), "question_count": len(self.questions),
            "successful_qa": len(good), "failed_qa": len(records) - len(good),
            "pending_qa": len(self.questions) - len(records), "scores": len(scores),
            "accuracy": mean(scores) / 4 if scores else None,
            "accuracy_is_final": self.judge and len(scores) == len(self.questions),
            "qa_usage_complete": all(item["usage_complete"] for item in usage),
            "missing_usage_responses": sum(item["missing_usage_requests"] for item in usage),
            "total_qa_tokens": sum(total),
            "mean_qa_tokens": mean(total) if total else None,
            "median_qa_tokens": median(total) if total else None,
            "p90_qa_tokens": total[(9 * len(total) + 9) // 10 - 1] if total else None,
            "mean_input_tokens": mean(u["input_tokens"] for u in usage) if usage else None,
            "mean_output_tokens": mean(u["output_tokens"] for u in usage) if usage else None,
            "mean_rounds": mean(row["iteration"] for row in good) if good else None,
            "mean_qa_seconds": mean(row["elapsed_seconds"] for row in good) if good else None,
            "forced_final": sum(row["terminated_by"] == "coerced_max_turns" for row in good),
            "qa_concurrency_peak": self.activity.peak, "qa_http_concurrency_peak": self.qa_activity.peak,
        }
        atomic_json(self.output / "summary.json", result)
        return result

    def run(self):
        jobs = []
        for q in self.questions:
            row = self.saved(q, "result.json")
            if row is None or (row["status"] == "failed" and row.get("terminated_by") in {None, "api_error"}):
                jobs.append(q)

        def active_answer(q):
            self.activity.enter()
            try:
                self.answer(q)
            finally:
                self.activity.leave()

        self.summary("qa")
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = [pool.submit(active_answer, q) for q in jobs]
            for completed in as_completed(futures):
                completed.result()
                self.summary("qa")

        qa_rows = [(q, self.saved(q, "result.json")) for q in self.questions]
        if self.judge:
            self.summary("judge")
            for q, row in qa_rows:
                if not row or row["status"] != "complete":
                    continue
                prior = self.saved(q, "evaluation.json")
                if (not prior or prior["status"] != "complete"
                        or prior["answer_sha256"] != digest(row["answer"])):
                    self.score(q)
                    self.summary("judge")

        atomic_text(self.output / "answers.jsonl", "".join(
            json.dumps({key: row.get(key) for key in ("id", "question", "status", "answer", "attempt", "usage")},
                       ensure_ascii=False) + "\n" for _, row in qa_rows if row is not None))
        summary = self.summary("finished")
        return summary


def evaluate(corpus, questions_path, index, output, rg, workers, judge):
    check_separate((corpus, questions_path, index, output))
    if any(output.is_relative_to(Path(p)) for p in ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/proc", "/dev", "/etc")):
        raise ValueError("Choose an output directory outside system paths")
    questions = read_questions(questions_path, judge)
    endpoint = Endpoint.from_environment()
    check_sandbox(rg)
    documents = inventory(corpus)
    manifest = verify_index(index, documents)
    output.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(output / "run.lock"):
        return Evaluation(corpus, index, output, rg, questions, manifest,
                          endpoint, workers, judge).run()
