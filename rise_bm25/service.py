"""Use Chat Completions while recording HTTP bodies and API usage."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
import json
import os
import threading
import time
from urllib.parse import urlsplit

import httpx
from openai import OpenAI

from .storage import append, digest, now
from .rise.api_retry import chat_with_retry

QA_MAX_TOKENS = 32000
TEMPERATURE = 0.0
DEFAULT_MODEL = "deepseek-v4-flash"
DEFAULT_RESPONSE_MODEL = "deepseek-v4-flash-ga-260731"


@dataclass(frozen=True)
class Endpoint:
    model: str
    response_model: str
    base_url: str = field(repr=False)
    api_key: str = field(repr=False)

    @classmethod
    def from_environment(cls):
        base_url = os.environ.get("RISE_BASE_URL", "").strip()
        api_key = os.environ.get("RISE_API_KEY", "")
        model = os.environ.get("RISE_MODEL", DEFAULT_MODEL).strip()
        fallback = DEFAULT_RESPONSE_MODEL if model == DEFAULT_MODEL else model
        response_model = os.environ.get("RISE_RESPONSE_MODEL", fallback).strip()
        if not all((base_url, api_key.strip(), model, response_model)):
            raise ValueError("Set RISE_BASE_URL and RISE_API_KEY, and use nonempty model names")
        parts = urlsplit(base_url)
        if (parts.scheme not in ("http", "https") or not parts.hostname
                or parts.username is not None or parts.query or parts.fragment):
            raise ValueError("RISE_BASE_URL must be an HTTP(S) base URL without user info, query or fragment")
        return cls(model, response_model, base_url, api_key)

    def identity(self):
        return {"model": self.model, "expected_response_model": self.response_model,
                "endpoint_sha256": digest(self.base_url.rstrip("/"))}

    def redact(self, value):
        if isinstance(value, str):
            return value.replace(self.api_key, "[REDACTED]")
        if isinstance(value, dict):
            return {self.redact(key): self.redact(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.redact(item) for item in value]
        return value


class Activity:
    def __init__(self):
        self.lock = threading.Lock()
        self.active = self.peak = 0

    def enter(self):
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
            return self.active

    def leave(self):
        with self.lock:
            self.active -= 1


class Transport(httpx.BaseTransport):
    def __init__(self, directory, endpoint, stage, activity):
        self.directory = directory
        self.endpoint = endpoint
        self.stage = stage
        self.activity = activity
        self.inner = httpx.HTTPTransport(retries=0)
        self.counter = 0
        self.first_send = self.last_response = self.last_final = None
        self.last_payload = None
        self.events = []
        self.protocol_errors = []

    def record(self, event, **fields):
        record = self.endpoint.redact({"event": event, "timestamp": now(), **fields})
        append(self.directory / "http.jsonl", record)
        if event == "response":
            self.events.append({k: v for k, v in record.items() if k != "response"})

    def handle_request(self, request):
        body = json.loads(request.content)
        forbidden = {"reasoning", "reasoning_effort", "thinking", "max_completion_tokens", "max_output_tokens"}
        budget = QA_MAX_TOKENS if self.stage == "qa" else None
        if (body.keys() & forbidden or body.get("model") != self.endpoint.model
                or body.get("max_tokens") != budget or body.get("temperature") != TEMPERATURE):
            raise ValueError("Unexpected model request parameters")
        active = self.activity.enter()
        self.counter += 1
        start = time.monotonic()
        if self.first_send is None:
            self.first_send = start
        common = {"http_id": self.counter, "sdk_retry": request.headers.get("x-stainless-retry-count")}
        try:
            self.record("request", request=body, service_active=active, **common)
            response = self.inner.handle_request(request)
            response.read()
            end = time.monotonic()
            try:
                payload = response.json()
            except ValueError:
                payload = {"unparsed_body": response.text}
            if not isinstance(payload, dict):
                payload = {"unparsed_body": payload}
            self.last_payload, self.last_response = payload, end
            if response.is_success:
                if payload.get("model") != self.endpoint.response_model:
                    observed = self.endpoint.redact(str(payload.get("model")))
                    self.protocol_errors.append(f"Unexpected response model: {observed}")
                choices = payload.get("choices") or [{}]
                choice = choices[0]
                msg = choice.get("message") or {}
                if choice.get("finish_reason") == "stop" and str(msg.get("content") or "").strip() and not msg.get("tool_calls"):
                    self.last_final = end
            self.record("response", response=payload, usage=payload.get("usage"),
                        http_status=response.status_code, elapsed_seconds=end - start, **common)
            return response
        except Exception as exc:
            self.record("transport_error", error=str(exc), **common)
            raise
        finally:
            self.activity.leave()

    def close(self):
        self.inner.close()


def client_for(directory, endpoint, stage, activity):
    transport = Transport(directory, endpoint, stage, activity)
    client = OpenAI(base_url=endpoint.base_url, api_key=endpoint.api_key, max_retries=2,
                    http_client=httpx.Client(transport=transport, timeout=900.0, trust_env=False))
    return client, transport


def retry_logger(directory):
    def record(seconds):
        append(directory / "retries.jsonl", {"timestamp": now(), "wait_seconds": seconds})

    return partial(chat_with_retry, on_backoff=record)
