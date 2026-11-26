"""Question-local query directories and scoped evidence tools."""
from __future__ import annotations

import errno
import json
import os
from pathlib import Path
import shutil
import threading

from .storage import append, atomic_json, now
from .rise.tools import _read_snippet, make_read_tool


def coerce_queries(args):
    q = args.get("queries", args.get("query"))
    if isinstance(q, str):
        q = q.strip()
        if q.startswith("["):
            try:
                parsed = json.loads(q)
                if isinstance(parsed, list):
                    q = parsed
            except json.JSONDecodeError:
                pass
        if isinstance(q, str):
            q = [q]
    if not isinstance(q, (list, tuple)):
        return []
    return [str(x).strip() for x in q if str(x).strip()]


class QueryWorkspaces:
    def __init__(self, *, workspace, corpus, retrieve, k=1000,
                 preview=10, snippet_chars=100, chunk_index, chunk_top_k=5):
        self.workspace = Path(workspace).resolve()
        self.corpus = Path(corpus).resolve()
        self.retrieve = retrieve
        self.k, self.preview, self.snippet_chars = k, preview, snippet_chars
        self.attempt = self.workspace.parent
        self.rank_file = self.attempt / "rank_state.json"
        self.registry = {}
        self.best_rank = {}
        self.all_docs = set()
        self.search_calls = 0
        self.chunk_index, self.chunk_top_k = chunk_index, chunk_top_k
        self.seen_chunks = set()
        self._chunk_lock = threading.Lock()
        (self.workspace / "all").mkdir(parents=True, exist_ok=True)
        self._save_ranks()

    def _save_ranks(self):
        atomic_json(self.rank_file, {"best_rank": self.best_rank})

    def _link(self, rel, view):
        relpath = Path(rel)
        if relpath.is_absolute() or ".." in relpath.parts:
            raise ValueError("Invalid corpus-relative document path")
        src = self.corpus / relpath
        if not src.resolve().is_relative_to(self.corpus) or not src.is_file():
            raise ValueError("Missing or invalid retrieved document: " + str(rel))
        dst = self.workspace / view / relpath
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            try:
                os.link(src, dst)
            except OSError as exc:
                if exc.errno not in (errno.EXDEV, errno.EPERM):
                    raise
                shutil.copyfile(src, dst)

    def search(self, args):
        queries = coerce_queries(args)
        if not queries:
            return "Error: search requires one or more non-empty queries."
        self.search_calls += 1
        before = len(self.all_docs)
        sections = []
        for query in queries:
            reused = query in self.registry
            if reused:
                record = self.registry[query]
            else:
                query_id = f"q{len(self.registry) + 1:03d}"
                directory = query_id
                hits = [(str(doc), float(score)) for doc, score in self.retrieve(query, self.k)]
                if len({d for d, _ in hits}) != len(hits):
                    raise ValueError("Duplicate document ID in query results")
                (self.workspace / directory).mkdir()
                for rank, (doc, _) in enumerate(hits, 1):
                    # Indexed document IDs are corpus-relative paths.
                    self._link(doc, directory)
                    self._link(doc, "all")
                    local = directory + "/" + doc
                    global_path = "all/" + doc
                    self.best_rank[local] = rank
                    self.best_rank[global_path] = min(self.best_rank.get(global_path, rank), rank)
                    self.all_docs.add(doc)
                record = dict(query_id=query_id, query=query, directory=directory,
                              k=self.k, ranked_hits=hits)
                self.registry[query] = record
            append(self.attempt / "retrieval.jsonl", {
                "query": query, "k": self.k, "ranked_hits": record["ranked_hits"],
                "timestamp": now(), "search_call": self.search_calls,
                "query_id": record["query_id"], "directory": record["directory"],
                "reused": reused,
            })
            directory = record["directory"]
            sections.append(
                f'Query {record["query_id"]}: {json.dumps(query, ensure_ascii=False)}\n'
                f'Directory (search_chunks directories; bash/read cwd): {directory}\n'
                f'{len(record["ranked_hits"])} matched; '
                f'{"reused fixed view" if reused else "new fixed view"}; '
                f'showing top {min(self.preview, len(record["ranked_hits"]))} '
                f'(file paths relative to cwd={directory}):'
            )
            for rank, (doc, score) in enumerate(record["ranked_hits"][:self.preview], 1):
                snippet = _read_snippet(self.corpus / doc, self.snippet_chars)
                sections.append(f"  {rank:>2}. [{score:.2f}] {doc}\n"
                                f'       "{snippet}"')
            if not record["ranked_hits"]:
                sections.append("  (no matches)")
            sections.append("")
        self._save_ranks()
        return (
            f"search ({len(queries)} queries): {len(self.all_docs) - before} new unique docs; "
            "query directories below are the starting scopes for focused checks.\n\n"
            + "\n".join(sections).rstrip()
            + f"\n\nCross-query fallback: cwd=all ({len(self.all_docs)} unique docs; "
              "retrieved union only, not the full corpus)."
        )

    def search_chunks(self, args):
        """One query, explicitly selected views, shared exclusion across calls."""
        query, directories = args.get("query"), args.get("directories")
        if not isinstance(query, str) or not query.strip():
            return "Error: search_chunks requires one non-empty query string."
        if (not isinstance(directories, list) or not directories
                or any(not isinstance(d, str) for d in directories)):
            return 'Error: directories must be a non-empty list of query directories, or ["all"].'
        directories = list(dict.fromkeys(directories))
        records = {r["directory"]: r for r in self.registry.values()}
        if any(d not in records and d != "all" for d in directories) or (
                "all" in directories and len(directories) != 1):
            return 'Error: select existing query directories from search, or ["all"] alone.'
        sources = {}
        for directory in directories:
            docs = sorted(self.all_docs) if directory == "all" else [d for d, _ in records[directory]["ranked_hits"]]
            for doc in docs:
                sources.setdefault(doc, directory)
        with self._chunk_lock:
            hits = self.chunk_index.search(query.strip(), sources, seen=self.seen_chunks, k=self.chunk_top_k)
            chunks = [dict(cwd=sources[h["docid"]], file_path=h["docid"],
                           start_line=h["start_line"], end_line=h["end_line"],
                           start_char=h["start_char"], end_char=h["end_char"], text=h["text"])
                      for h in hits]
            result = {"chunks": chunks}
            if not chunks:
                result["message"] = "No new matching chunks in the selected directories."
            output = json.dumps(result, ensure_ascii=False)
            # Only returned hits enter the exclusion set; IDs/scores are private.
            new_seen = self.seen_chunks | {h["chunk_key"] for h in hits}
            append(self.attempt / "chunk_retrieval.jsonl", dict(query=query, directories=directories,
                   candidate_documents=len(sources), excluded_before=len(self.seen_chunks),
                   returned=[{k: v for k, v in h.items() if k != "text"} for h in hits], timestamp=now()))
            self.seen_chunks = new_seen
            return output

    def _cwd_help(self):
        available = [r["directory"] for r in self.registry.values()]
        return (
            "Use cwd from search, or all for cross-query checks; "
            "'.' is not a valid cwd. Available: "
            + ", ".join(available[-10:] + ["all"])
            + (f" (last 10 of {len(available)} queries shown)." if len(available) > 10 else ".")
        )

    def resolve_cwd(self, cwd):
        if not isinstance(cwd, str) or not cwd.strip():
            raise ValueError("cwd is required for both bash and read. " + self._cwd_help())
        relative = Path(cwd.strip())
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError("Invalid cwd. " + self._cwd_help())
        directory = relative.parts[0]
        known = {"all"} | {r["directory"] for r in self.registry.values()}
        if directory not in known:
            raise ValueError(f"Unknown cwd {cwd!r}. " + self._cwd_help())
        root = self.workspace / directory
        target = (self.workspace / relative).resolve()
        if not target.is_relative_to(root) or not target.is_dir():
            raise ValueError(
                f"Directory {cwd!r} does not exist inside its selected view. "
                f"Inspect it with bash(cwd={directory!r}, command='ls')."
            )
        return root, target

    def read(self, args):
        """Use the same explicit cwd as bash; keep native read limits/format."""
        try:
            root, cwd = self.resolve_cwd(args.get("cwd"))
            rel = args.get("file_path")
            if not isinstance(rel, str) or not rel.strip():
                raise ValueError("read requires a non-empty file_path relative to cwd.")
            path = Path(rel.strip())
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("file_path must be relative to cwd without '..'.")
            known = {"all"} | {r["directory"] for r in self.registry.values()}
            if path.parts and path.parts[0] in known | {"queries"}:
                raise ValueError(
                    "file_path repeats a workspace directory. Select that directory "
                    "with cwd, and use file_path='<source>/<file>' (without its cwd prefix)."
                )
            target = (cwd / path).resolve()
            if not target.is_relative_to(root):
                raise ValueError("file_path escapes the selected view.")
            if not target.is_file():
                raise ValueError(
                    f"File {rel!r} not found under cwd={args['cwd']!r}. "
                    "Copy a relative path from this query's preview or bash output; "
                    "do not prepend cwd."
                )
            # Resolve from the view root to retain its boundary even when cwd
            # selects a source subdirectory. No changes to offset/line limits.
            forwarded = {**args, "file_path": str(target.relative_to(root))}
            return make_read_tool(root, default_limit=2000)(forwarded)
        except (ValueError, TypeError) as exc:
            return "Error: " + str(exc)

    def bash(self, execute):
        def call(args):
            output = execute(args)
            # Explain filesystem-coordinate mistakes without guessing or silently
            # changing the scope, rankings, shell command, or output budget.
            if "[stderr]" in output and "No such file or directory" in output:
                hint = (
                    f"\nPath hint: command paths are relative to cwd={args.get('cwd')!r}. "
                    "Use '.' or '<source>/<file>' without a qNNN/ or all/ prefix. "
                    "To switch views, change cwd on the next call."
                )
                if len(output) + len(hint) <= 4000:
                    output += hint
            return output
        return call
