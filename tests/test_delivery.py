"""Verify the delivery entry point with a synthetic corpus and a mock provider."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import httpx

from rise_bm25 import __main__, service


class DeliveryTest(unittest.TestCase):
    def test_index_answer_score_and_resume(self):
        api_key = "fixture-key-7e6127a"
        requests = []

        def fake(request):
            body = json.loads(request.content)
            requests.append(body)
            self.assertEqual(request.headers["authorization"], "Bearer " + api_key)
            self.assertFalse(body.keys() & {"reasoning", "reasoning_effort", "thinking"})
            messages = body["messages"]
            finish = "stop"
            if "response_format" in body:
                self.assertNotIn("max_tokens", body)
                msg = {"role": "assistant", "content": '{"score":4,"reasoning":"Supported by the fixture."}'}
            else:
                self.assertEqual(body["max_tokens"], 32000)
                turns = [m for m in messages if m["role"] == "tool"]
                functions = [
                    ("search", {"queries": ["Orchid retention"]}),
                    ("search_chunks", {"query": "Orchid", "directories": ["q001"]}),
                    ("search_chunks", {"query": "retention", "directories": ["all"]}),
                    ("bash", {"cwd": "q001", "command": "rg -n 'Orchid' team/policy.txt"}),
                    ("read", {"cwd": "q001", "file_path": "team/policy.txt"}),
                ]
                if len(turns) < len(functions):
                    name, args = functions[len(turns)]
                    finish = "tool_calls"
                    msg = {"role": "assistant", "content": None, "reasoning_content": "Find evidence.",
                           "tool_calls": [{"id": f"call_{len(turns)}", "type": "function",
                                           "function": {"name": name, "arguments": json.dumps(args)}}]}
                else:
                    chunks = json.loads(turns[1]["content"])["chunks"]
                    more = json.loads(turns[2]["content"])["chunks"]
                    self.assertEqual((len(chunks), len(more)), (5, 5))
                    self.assertTrue({x["start_char"] for x in chunks}.isdisjoint(x["start_char"] for x in more))
                    self.assertEqual(chunks[0]["cwd"], "q001")
                    self.assertEqual(chunks[0]["file_path"], "team/policy.txt")
                    self.assertIn("Orchid", turns[3]["content"])
                    self.assertIn("30 days", turns[4]["content"])
                    msg = {"role": "assistant", "content": "30 days"}
            return httpx.Response(200, json={"id": "fixture", "object": "chat.completion", "created": 1,
                            "model": "internal-fixture-v1",
                            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                            "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11}})

        original = service.Transport.__init__

        def init(transport, *args, **kwargs):
            original(transport, *args, **kwargs)
            transport.inner.close()
            transport.inner = httpx.MockTransport(fake)

        with TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            corpus = root / "corpus"
            (corpus / "team").mkdir(parents=True)
            (corpus / "team/policy.txt").write_text("Orchid retention is 30 days.\n" * 600, encoding="utf-8")
            (corpus / "team/notes.txt").write_text("Tulip releases are monthly.\n", encoding="utf-8")
            qs = root / "questions.jsonl"
            qs.write_text('{"id":"fixture","question":"How long is Orchid retention?","gold_answers":["30 days"]}\n')
            common = ["--corpus", str(corpus), "--index", str(root / "index")]
            stack.enter_context(patch.object(service.Transport, "__init__", init))
            stack.enter_context(patch.dict(os.environ, {"RISE_BASE_URL": "http://fixture.invalid/v1",
                "RISE_API_KEY": api_key, "RISE_MODEL": "internal-fixture",
                "RISE_RESPONSE_MODEL": "internal-fixture-v1"}))
            rg = os.getenv("RISE_TEST_RG")
            if not rg:
                rg = str(Path(sys.executable).resolve())
                stack.enter_context(patch("rise_bm25.evaluate.check_sandbox"))
                sandbox = stack.enter_context(patch("rise_bm25.evaluate.Sandbox"))
                sandbox.return_value.execute.return_value = "1:Orchid retention is 30 days."
            with patch.object(sys, "argv", ["rise", "index", *common]):
                self.assertEqual(__main__.main(), 0)
            args = ["rise", "run", *common, "--questions", str(qs), "--output", str(root / "run"),
                    "--rg", rg, "--judge"]
            with patch.object(sys, "argv", args):
                status = __main__.main()
                self.assertEqual(status, 0, [p.read_text() for p in (root / "run/qa").glob("*/result.json")])
                self.assertEqual(__main__.main(), 0)
            summary = json.loads((root / "run/summary.json").read_text())
            self.assertEqual(summary["successful_qa"], 1)
            self.assertEqual(summary["accuracy"], 1)
            self.assertEqual(summary["total_qa_tokens"], 66)
            self.assertEqual(len(requests), 7)
            for traces in (root / "run").rglob("http.jsonl"):
                self.assertNotIn(api_key, traces.read_text())
