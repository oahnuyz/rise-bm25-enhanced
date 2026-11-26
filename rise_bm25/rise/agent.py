"""RISE tool-calling agent for Chat Completions."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .api_retry import chat_with_retry, extract_cached_tokens, extract_reasoning_tokens

Tool = Callable[[dict], str]


@dataclass
class ToolCallRecord:
    name: str
    args: dict[str, Any]
    result: str
    result_chars: int
    # First 200 chars of `result` — duplicated for easy trace browsing
    # without loading the (potentially KB-sized) full `result` field.
    result_text_preview: str = ""
    truncated: bool = False
    duration_seconds: float = 0.0
    error: str = ""


@dataclass
class TurnRecord:
    turn: int
    content: str = ""
    reasoning_content: str = ""
    finish_reason: str = ""
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    prompt_tokens: int = 0
    cached_prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0


@dataclass
class AgentRun:
    model: str
    system_prompt: str
    user_prompt: str
    final_answer: str = ""
    terminated_reason: str = ""  # done | max_turns | coerced_max_turns | coerce_failed | api_error
    error: str = ""
    turns: list[TurnRecord] = field(default_factory=list)
    total_prompt_tokens: int = 0
    total_cached_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_reasoning_tokens: int = 0
    tool_call_count: int = 0
    tool_call_breakdown: dict[str, int] = field(default_factory=dict)
    elapsed_seconds: float = 0.0


class Agent:

    """Run RISE tool calls until a final response or the round budget."""

    DEFAULT_COERCE_MSG = (
        "Your tool budget has been exhausted. Based ONLY on the information you "
        "have already gathered from previous tool calls, produce your final "
        "answer now. Do NOT call any more tools — output the answer directly as "
        "text. If the evidence is insufficient, say so explicitly."
    )

    def __init__(
        self,
        *,
        client: OpenAI,
        model: str,
        tools: dict[str, Tool],
        tool_specs: list[dict],
        max_turns: int,
        per_call_max_tokens: int = 32000,
        temperature: float = 0.7,
        max_retries: int = 5,
        coerce_final_on_max_turns: bool = True,
        coerce_message: str | None = None,
        wall_clock_timeout_sec: float = 120 * 60,  # 2 hours per agent run
        retry: Callable = chat_with_retry,
    ) -> None:
        self.client = client
        self.model = model
        self.tools = tools
        self.tool_specs = tool_specs
        self.max_turns = max_turns
        self.per_call_max_tokens = per_call_max_tokens
        self.temperature = temperature
        self.max_retries = max_retries
        self.wall_clock_timeout_sec = wall_clock_timeout_sec
        self.coerce_final_on_max_turns = coerce_final_on_max_turns
        self.coerce_message = coerce_message or self.DEFAULT_COERCE_MSG
        self.retry = retry

    def run(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> AgentRun:
        run = AgentRun(
            model=self.model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        t0 = time.time()

        messages: list[dict] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        terminated = False
        for turn_idx in range(self.max_turns):
            # Wall-clock cap: bound the worst case (a single query shouldn't
            # ever take longer than `wall_clock_timeout_sec`). If exceeded
            # before the next LLM call, break out and let the coerce path
            # below try to produce a final answer from what we have.
            if (time.time() - t0) > self.wall_clock_timeout_sec:
                run.terminated_reason = "wall_clock_timeout"
                break
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "max_tokens": self.per_call_max_tokens,
                "temperature": self.temperature,
                "max_retries": self.max_retries,
            }
            if self.tool_specs:
                kwargs["tools"] = self.tool_specs
                kwargs["tool_choice"] = "auto"
            try:
                response = self.retry(self.client, **kwargs)
            except Exception as e:
                run.terminated_reason = "api_error"
                run.error = f"{type(e).__name__}: {str(e)[:300]}"
                terminated = True
                break

            choice = response.choices[0]
            msg = choice.message
            content = msg.content or ""
            tool_calls = list(msg.tool_calls or [])
            reasoning_content = (getattr(msg, "reasoning_content", "") or "")

            usage = response.usage
            prompt_t = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
            cache_t = extract_cached_tokens(usage)
            comp_t = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
            reason_t = extract_reasoning_tokens(usage)

            non_cached_in = max(0, prompt_t - cache_t)

            turn = TurnRecord(
                turn=turn_idx,
                content=content,
                reasoning_content=reasoning_content,
                finish_reason=(choice.finish_reason or ""),
                prompt_tokens=non_cached_in,
                cached_prompt_tokens=cache_t,
                completion_tokens=comp_t,
                reasoning_tokens=reason_t,
            )
            run.total_prompt_tokens += turn.prompt_tokens
            run.total_cached_prompt_tokens += turn.cached_prompt_tokens
            run.total_completion_tokens += turn.completion_tokens
            run.total_reasoning_tokens += turn.reasoning_tokens

            assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
            if tool_calls:
                assistant_msg["tool_calls"] = [tc.model_dump() for tc in tool_calls]
            # Preserve provider reasoning alongside content in later requests.
            if reasoning_content:
                assistant_msg["reasoning_content"] = reasoning_content
            messages.append(assistant_msg)

            if not tool_calls:
                # A length-truncated turn with no content and no tool_calls is
                # NOT a successful finish — the reasoner blew its output budget
                # before emitting anything visible. Falling out of the loop here
                # would set final_answer="" and call it "done". Instead: drop
                # the failed turn from history and continue, so the model gets
                # another shot. (With per_call_max_tokens=32000 default this is
                # rare, but cheap to defend against.)
                if (choice.finish_reason or "").lower() == "length" and not content:
                    messages.pop()
                    turn.content = "(empty — length-truncated, retrying)"
                    run.turns.append(turn)
                    continue
                run.final_answer = content
                run.terminated_reason = "done"
                run.turns.append(turn)
                terminated = True
                break

            for tc in tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError as e:
                    tcr = ToolCallRecord(
                        name=name,
                        args={},
                        result=f"Error: invalid JSON in tool call arguments: {e}",
                        result_chars=0,
                        error="json_decode_error",
                    )
                    tcr.result_chars = len(tcr.result)
                    tcr.result_text_preview = tcr.result[:200]
                    turn.tool_calls.append(tcr)
                    run.tool_call_count += 1
                    run.tool_call_breakdown[name] = run.tool_call_breakdown.get(name, 0) + 1
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": tcr.result})
                    continue

                tool_fn = self.tools.get(name)
                if tool_fn is None:
                    result = f"Error: unknown tool {name!r}"
                    err = "unknown_tool"
                    duration = 0.0
                else:
                    tts = time.time()
                    try:
                        result = tool_fn(args)
                        err = ""
                    except Exception as e:
                        result = f"Error: tool {name!r} raised {type(e).__name__}: {str(e)[:300]}"
                        err = f"{type(e).__name__}"
                    duration = time.time() - tts

                truncated = "...[truncated" in result or "[truncated" in result
                tcr = ToolCallRecord(
                    name=name,
                    args=args,
                    result=result,
                    result_chars=len(result),
                    result_text_preview=result[:200],
                    truncated=truncated,
                    duration_seconds=duration,
                    error=err,
                )
                turn.tool_calls.append(tcr)
                run.tool_call_count += 1
                run.tool_call_breakdown[name] = run.tool_call_breakdown.get(name, 0) + 1
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

            run.turns.append(turn)

        if not terminated:
            # If we broke out for wall-clock, keep that reason; otherwise it's max_turns.
            if run.terminated_reason != "wall_clock_timeout":
                run.terminated_reason = "max_turns"
            if self.coerce_final_on_max_turns:
                self._coerce_final_answer(run, messages)

        run.elapsed_seconds = time.time() - t0

        return run

    def _coerce_final_answer(self, run: AgentRun, messages: list[dict]) -> None:
        """Inject a 'budget exhausted, finalize now' user message and run one
        more LLM call WITHOUT tools, so the model is forced to emit a text
        answer based on the evidence it has already gathered.

        Records the coerce turn in run.turns so it appears in the trace, and
        sets terminated_reason to 'coerced_max_turns' on success (or
        'coerce_failed' on API error).
        """
        messages.append({"role": "user", "content": self.coerce_message})
        try:
            response = self.retry(
                self.client,
                model=self.model,
                messages=messages,
                max_tokens=self.per_call_max_tokens,
                temperature=self.temperature,
                max_retries=self.max_retries,
            )
        except Exception as e:
            run.terminated_reason = "coerce_failed"
            run.error = f"coerce: {type(e).__name__}: {str(e)[:300]}"
            return

        choice = response.choices[0]
        msg = choice.message
        content = msg.content or ""
        reasoning_content = (getattr(msg, "reasoning_content", "") or "")
        usage = response.usage
        prompt_t = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
        cache_t = extract_cached_tokens(usage)
        comp_t = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
        reason_t = extract_reasoning_tokens(usage)
        non_cached_in = max(0, prompt_t - cache_t)

        turn = TurnRecord(
            turn=len(run.turns),
            content=content,
            reasoning_content=reasoning_content,
            finish_reason=f"coerced/{choice.finish_reason or ''}",
            prompt_tokens=non_cached_in,
            cached_prompt_tokens=cache_t,
            completion_tokens=comp_t,
            reasoning_tokens=reason_t,
        )
        run.turns.append(turn)
        run.total_prompt_tokens += turn.prompt_tokens
        run.total_cached_prompt_tokens += turn.cached_prompt_tokens
        run.total_completion_tokens += turn.completion_tokens
        run.total_reasoning_tokens += turn.reasoning_tokens

        run.final_answer = content
        run.terminated_reason = "coerced_max_turns"
