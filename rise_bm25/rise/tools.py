"""RISE shell-output and line-reading behavior."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
from typing import Callable

def make_bash_tool(
    mini_corpus_dir: Path,
    *,
    truncate_chars: int = 4000,
    popen: Callable,
    hard_timeout_seconds: float = 60.0,
) -> Callable[[dict], str]:
    """Execute through the provided sandbox launcher with RISE output limits."""
    mc_resolved = mini_corpus_dir.resolve()

    # Server-side safety cap. Agents (esp. small models on hard queries)
    # write expensive PCRE2 multi-lookahead regexes that backtrack for
    # hours. Cap each subprocess; agent's wall_clock then gates total.
    HARD_TIMEOUT_S = float(hard_timeout_seconds)
    if not 0 < HARD_TIMEOUT_S < float('inf'):
        raise ValueError('hard_timeout_seconds must be finite and positive')

    def _bash(args: dict) -> str:
        command = (args.get("command") or "").strip()
        if not command:
            return "Error: bash called with empty command."

        raw_to = args.get("timeout")
        try:
            timeout_s = float(raw_to) if raw_to is not None else HARD_TIMEOUT_S
        except (TypeError, ValueError):
            timeout_s = HARD_TIMEOUT_S
        timeout_s = max(1.0, min(timeout_s, HARD_TIMEOUT_S))

        cmd = ["/bin/bash", "-c", command]

        import signal as _signal
        proc = None
        try:
            proc = popen(
                cmd,
                cwd=str(mc_resolved),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                stdout_b, stderr_b = proc.communicate(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, _signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                try:
                    proc.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
                return (
                    f"Error: bash subprocess timed out after {timeout_s:.0f}s "
                    f"(SIGKILL'd). Likely catastrophic regex backtracking or an "
                    f"infinite loop. Try a simpler search: avoid PCRE2 multi-"
                    f"lookahead `(?=...)` and `rg --pcre2`; prefer plain regex "
                    f"or multiple narrower searches."
                )
        except FileNotFoundError as e:
            return f"Error: failed to spawn bash: {e}"
        except Exception as e:
            return f"Error: bash subprocess exception: {type(e).__name__}: {e}"
        finally:
            if proc is not None:
                try:
                    os.killpg(proc.pid, _signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass

        stdout = (stdout_b or "").rstrip("\n")
        stderr = (stderr_b or "").rstrip("\n")
        parts: list[str] = []
        if stdout:
            parts.append(stdout)
        if stderr:
            parts.append("[stderr]\n" + stderr)

        if parts:
            out = "\n".join(parts)
        else:
            # Both empty — annotate by exit code so the agent can tell
            # "command ran, found nothing" (search-style success) from
            # "command crashed".
            if proc.returncode == 0:
                out = "(command succeeded, no output)"
            elif proc.returncode == 1:
                # grep/rg/find convention: exit 1 + empty = no matches.
                out = "(no matches found)"
            else:
                out = f"(no output; exit={proc.returncode})"

        # Non-zero exit WITH output: prefix exit so the agent sees the
        # command's pipeline produced something but also failed.
        if proc.returncode != 0 and parts:
            out = f"[exit={proc.returncode}]\n" + out

        output_limit = truncate_chars
        if len(out) > output_limit:
            cut = len(out) - output_limit
            out = out[:output_limit] + f"\n...[truncated; {cut} chars cut from output]"
        return out

    return _bash


def make_read_tool(
    root_dir: Path,
    *,
    default_limit: int = 2000,
    max_line_chars: int = 2000,
) -> Callable[[dict], str]:
    """Return a callable(args)->str that reads files relative to root_dir.

    `root_dir` is the boundary the agent may not escape — pass the
    mini-corpus dir for a corpus-restricted view, or the full corpus root
    to let the agent read any doc by path.

    args = {"file_path": "...", "offset"?: int, "limit"?: int}
    Output is numbered lines (`<line_no>\\t<content>`), like Claude Code's
    read tool.
    """
    root_resolved = root_dir.resolve()

    def _read(args: dict) -> str:
        rel = (args.get("file_path") or "").strip()
        if not rel:
            return "Error: read called with empty file_path."
        offset = int(args.get("offset") or 0)
        limit = int(args.get("limit") or default_limit)
        offset = max(0, offset)
        limit = max(1, limit)

        candidate = Path(rel)
        target = (
            candidate.resolve()
            if candidate.is_absolute()
            else (root_resolved / candidate).resolve()
        )
        if not target.is_relative_to(root_resolved):
            return f"Error: path {rel!r} escapes the corpus root."
        if not target.exists():
            return (
                f"Error: file not found: {rel!r}. If you expected this file "
                f"to exist, run `search` first with a query that should "
                f"retrieve it — the exact path will appear in the snippet "
                f"preview, then you can read it."
            )
        if not target.is_file():
            return f"Error: not a regular file: {rel!r}"

        try:
            text = target.read_text(encoding="utf-8", errors="replace")
        except Exception as e:
            return f"Error: read failed: {type(e).__name__}: {e}"

        lines = text.splitlines()
        n_total = len(lines)
        selected = lines[offset:offset + limit]
        if not selected:
            return f"(no lines at offset={offset}; total={n_total})"
        formatted: list[str] = []
        for i, line in enumerate(selected, start=offset + 1):
            if len(line) > max_line_chars:
                cut = len(line) - max_line_chars
                line = line[:max_line_chars] + f"...[line truncated; {cut} chars]"
            formatted.append(f"{i:6d}\t{line}")
        out = "\n".join(formatted)
        end = offset + len(selected)
        if end < n_total:
            out += f"\n...[{n_total - end} more lines remain; total {n_total}]"
        return out

    return _read


def _read_snippet(path: Path, max_chars: int = 100) -> str:
    """First ~max_chars of a doc with whitespace collapsed (Google-style snippet)."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read(max_chars * 4)  # read extra in case of much whitespace
    except Exception:
        return "(unreadable)"
    text = " ".join(text.split())
    if len(text) > max_chars:
        text = text[:max_chars] + "…"
    return text
