"""Strict input validation and portable index builds."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
from importlib.metadata import version
import json
from pathlib import Path
import re
import shutil
from tempfile import mkdtemp
import time

from .rise import chunks, retrieval
from .storage import atomic_json, digest, read_json, sha

INDEX_VERSION = 1


@contextmanager
def exclusive_lock(path):
    with path.open("a", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Already in use: {path.parent}") from exc
        yield


def check_separate(paths):
    for i, first in enumerate(paths):
        for second in paths[i + 1:]:
            if first.is_relative_to(second) or second.is_relative_to(first):
                raise ValueError(f"Paths must be separate: {first} and {second}")


def inventory(corpus):
    if not corpus.is_dir():
        raise ValueError(f"Expected a corpus directory: {corpus}")
    documents = {}
    for path in sorted(corpus.rglob("*.txt")):
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(corpus):
            raise ValueError(f"Corpus must contain regular text files: {path}")
        relative = path.relative_to(corpus).as_posix()
        if re.fullmatch(r"all|queries|q\d+", relative.split("/", 1)[0]):
            raise ValueError(f"Reserved leading path component: {relative}")
        documents[relative] = sha(path)
    if not documents:
        raise ValueError("The corpus contains no .txt documents")
    return documents


def text_rows(corpus, documents):
    for relative in documents:
        raw = (corpus / relative).read_bytes()
        yield relative, raw.decode("utf-8")


def index_settings():
    return {
        "schema": INDEX_VERSION,
        "bm25": {"k1": 1.5, "b": 0.75, "language": "english"},
        "chunks": {"tokens": chunks.DEFAULT_TOKENS, "overlap": chunks.DEFAULT_OVERLAP,
                   "tokenizer": chunks.TOKENIZER},
        "code": {Path(m.__file__).name: sha(m.__file__) for m in (chunks, retrieval)},
        "packages": {p: version(p) for p in ("bm25s", "PyStemmer", "numpy", "scipy", "tiktoken")},
    }


def verify_index(index, documents):
    manifest_file = index / "manifest.json"
    if not manifest_file.is_file():
        raise ValueError("Index is missing or incomplete. Run the index command first")
    manifest = read_json(manifest_file)
    if manifest["corpus_sha256"] != digest(documents) or manifest["settings"] != index_settings():
        raise ValueError("Corpus or index settings changed. Build an index in a new directory")
    files = {p.relative_to(index).as_posix(): sha(p) for p in index.rglob("*")
             if p.is_file() and p != manifest_file}
    if files != manifest["files"]:
        raise ValueError("Index file integrity check failed")
    return manifest


def build_index(corpus, index):
    check_separate((corpus, index))
    index.parent.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(index.with_name(f".{index.name}.lock")):
        documents = inventory(corpus)
        if index.exists():
            return verify_index(index, documents)
        build = Path(mkdtemp(prefix=f".{index.name}-", dir=index.parent))
        start = time.monotonic()
        try:
            retrieval.build_index(text_rows(corpus, documents), build / "documents")
            meta = chunks.build_chunk_index(text_rows(corpus, documents), build / "chunks")
            build_seconds = time.monotonic() - start
            if inventory(corpus) != documents:
                raise ValueError("Corpus changed during indexing")
            manifest = {
                "corpus_sha256": digest(documents), "documents": len(documents),
                "chunk_count": meta["n_chunks"], "settings": index_settings(),
                "files": {p.relative_to(build).as_posix(): sha(p) for p in build.rglob("*") if p.is_file()},
                "build_seconds": build_seconds,
            }
            atomic_json(build / "manifest.json", manifest)
            build.rename(index)
            return manifest
        finally:
            if build.exists():
                shutil.rmtree(build)


def read_questions(path, require_gold):
    questions = []
    ids = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        q = json.loads(line)
        if not isinstance(q, dict):
            raise ValueError(f"Question at line {line_number} must be a JSON object")
        identifier, prompt = q.get("id"), q.get("question")
        if not isinstance(identifier, str) or not identifier.strip() or identifier in ids:
            raise ValueError(f"Missing or duplicate string id at line {line_number}")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Missing question at line {line_number}")
        gold = q.get("gold_answers", [])
        if not isinstance(gold, list) or not all(isinstance(x, str) and x.strip() for x in gold):
            raise ValueError(f"gold_answers must be a list of nonempty strings at line {line_number}")
        if require_gold and not gold:
            raise ValueError(f"--judge requires gold_answers at line {line_number}")
        questions.append({"id": identifier, "question": prompt, "gold_answers": gold})
        ids.add(identifier)
    if not questions:
        raise ValueError("No questions in the provided JSONL")
    return questions
