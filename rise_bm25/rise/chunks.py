"""Lossless token chunks and a scoped BM25 index with corpus-wide statistics.

SQLite stores bodies and postings centrally, rather than creating one file per
chunk. Ingestion streams documents; retrieval touches only selected parents.
The tokenizer, stopwords, stemmer and Lucene BM25 formula match the document
retriever. Token budgets use cl100k_base; BM25 lengths use filtered word tokens.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
import codecs
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3

import bm25s
import Stemmer
import tiktoken


FORMAT = "scoped_chunks_sqlite_v1"
TOKENIZER = "cl100k_base"
DEFAULT_TOKENS = 300
DEFAULT_OVERLAP = 40
DEFAULT_TOP_K = 5


def chunk_text(text, *, max_tokens=DEFAULT_TOKENS, overlap_tokens=DEFAULT_OVERLAP):
    """Yield exact source slices; offsets are Unicode characters, end exclusive.

    Prefer a sentence/line boundary in the latter half of a window. Fall back
    to token boundaries for long lines. Never reinterpret literal backslashes
    or split a UTF-8 code point, even when it spans several BPE tokens.
    """
    if not 0 <= overlap_tokens < max_tokens:
        raise ValueError("Invalid chunk size/overlap")
    if not text.strip():
        return
    enc = tiktoken.get_encoding(TOKENIZER)
    tokens = enc.encode_ordinary(text)
    decoder = codecs.getincrementaldecoder("utf-8")()
    positions, token_positions = [0], [0]
    chars = 0
    for i, token in enumerate(tokens, 1):
        chars += len(decoder.decode(enc.decode_single_token_bytes(token)))
        if not decoder.getstate()[0]:
            positions.append(chars)
            token_positions.append(i)
    assert positions[-1] == len(text)
    preferred = [m.end() for m in re.finditer(r"\r?\n|[.!?。！？](?:\s+|$)", text)]
    line_starts = [0]
    for line in text.splitlines(keepends=True):
        line_starts.append(line_starts[-1] + len(line))
    start = 0
    while start < len(positions) - 1:
        end = bisect_right(token_positions, token_positions[start] + max_tokens) - 1
        if end <= start:
            raise ValueError("chunk_tokens is too small for a Unicode character")
        if end < len(positions) - 1:
            p = bisect_right(preferred, positions[end]) - 1
            if p >= 0:
                candidate = bisect_right(positions, preferred[p]) - 1
                minimum = max(overlap_tokens + 1, max_tokens // 2)
                if token_positions[candidate] - token_positions[start] >= minimum:
                    end = candidate
        # Retokenization at a new substring boundary can change its token count.
        while end > start:
            body = text[positions[start]:positions[end]]
            count = len(enc.encode_ordinary(body))
            if count <= max_tokens:
                break
            end -= 1
        if end <= start:
            raise ValueError("chunk_tokens is too small for a Unicode character")
        a, b = positions[start], positions[end]
        yield dict(text=body, start_char=a, end_char=b, token_count=count,
                   start_line=bisect_right(line_starts, a),
                   end_line=bisect_right(line_starts, b - 1))
        if b == len(text):
            break
        start = max(start + 1, bisect_left(token_positions, token_positions[end] - overlap_tokens))


def _words(texts, stemmer):
    return bm25s.tokenize(texts, stopwords="en", stemmer=stemmer,
                          return_ids=False, show_progress=False)


def build_chunk_index(documents, save_dir, *, max_tokens=DEFAULT_TOKENS,
                      overlap_tokens=DEFAULT_OVERLAP, k1=1.5, b=0.75):
    """Build once from all (docid, text) pairs, never a query-local subset."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=False)
    stemmer = Stemmer.Stemmer("english")
    vocab, dfs = {}, []
    n_docs = n_chunks = total_terms = 0
    identity = hashlib.sha256()
    with closing(sqlite3.connect(save_dir / "chunks.sqlite")) as db:
        db.executescript("""
            CREATE TABLE documents(docid TEXT PRIMARY KEY, sha256 TEXT NOT NULL);
            CREATE TABLE chunks(
                id INTEGER PRIMARY KEY, chunk_key TEXT NOT NULL UNIQUE,
                docid TEXT NOT NULL, start_char INTEGER NOT NULL, end_char INTEGER NOT NULL,
                start_line INTEGER NOT NULL, end_line INTEGER NOT NULL,
                token_count INTEGER NOT NULL, term_count INTEGER NOT NULL, text TEXT NOT NULL);
            CREATE INDEX chunks_by_doc ON chunks(docid, id);
            CREATE TABLE postings(chunk_id INTEGER, term_id INTEGER, tf INTEGER NOT NULL,
                                  PRIMARY KEY(chunk_id, term_id)) WITHOUT ROWID;
            CREATE TABLE terms(id INTEGER PRIMARY KEY, token TEXT UNIQUE NOT NULL,
                               df INTEGER NOT NULL, idf REAL NOT NULL);
        """)
        for docid, text in documents:
            docid = str(docid)
            checksum = hashlib.sha256(text.encode("utf-8")).hexdigest()
            identity.update(json.dumps([docid, checksum], ensure_ascii=False).encode() + b"\n")
            db.execute("INSERT INTO documents VALUES (?, ?)", (docid, checksum))
            n_docs += 1
            chunks = list(chunk_text(text, max_tokens=max_tokens, overlap_tokens=overlap_tokens))
            words = _words([c["text"] for c in chunks], stemmer) if chunks else []
            for chunk, terms in zip(chunks, words):
                n_chunks += 1
                total_terms += len(terms)
                key = hashlib.sha256(json.dumps([docid, checksum, chunk["start_char"],
                                                chunk["end_char"]]).encode()).hexdigest()
                db.execute("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                           (n_chunks, key, docid, chunk["start_char"], chunk["end_char"],
                            chunk["start_line"], chunk["end_line"], chunk["token_count"],
                            len(terms), chunk["text"]))
                postings = []
                for term, tf in Counter(terms).items():
                    if term not in vocab:
                        vocab[term] = len(vocab)
                        dfs.append(0)
                    term_id = vocab[term]
                    dfs[term_id] += 1
                    postings.append((n_chunks, term_id, tf))
                db.executemany("INSERT INTO postings VALUES (?, ?, ?)", postings)
            if n_docs % 500 == 0:
                db.commit()
        db.executemany("INSERT INTO terms VALUES (?, ?, ?, ?)",
                       ((i, term, dfs[i], math.log(1 + (n_chunks - dfs[i] + .5) / (dfs[i] + .5)))
                        for term, i in vocab.items()))
        db.commit()
        db.execute("ANALYZE")
        db.commit()
    meta = dict(format=FORMAT, tokenizer=TOKENIZER, max_tokens=max_tokens,
                overlap_tokens=overlap_tokens, k1=k1, b=b, n_docs=n_docs,
                n_chunks=n_chunks, total_terms=total_terms,
                avgdl=total_terms / n_chunks if n_chunks else 0,
                corpus_sha256=identity.hexdigest(), stopwords="en", stemmer="english",
                bm25_method="lucene", statistics="all_corpus_chunks_at_ingestion")
    (save_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


class ChunkIndex:
    """Immutable shared index; every call has its own connection/temp scope."""
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.meta = json.loads((self.directory / "meta.json").read_text(encoding="utf-8"))
        if self.meta["format"] != FORMAT or self.meta["tokenizer"] != TOKENIZER:
            raise ValueError("Unsupported chunk index")
        self.identity = hashlib.sha256(json.dumps(self.meta, sort_keys=True).encode()).hexdigest()

    def search(self, query, document_ids, *, seen=(), k=DEFAULT_TOP_K):
        # There is intentionally no optional/global document scope.
        document_ids = sorted(set(document_ids))
        if not document_ids or not self.meta["avgdl"]:
            return []
        terms = Counter(_words([query], Stemmer.Stemmer("english"))[0])
        if not terms:
            return []
        uri = (self.directory / "chunks.sqlite").as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.executescript("""
                CREATE TEMP TABLE scope(docid TEXT PRIMARY KEY);
                CREATE TEMP TABLE query_terms(term_id INTEGER PRIMARY KEY, weight REAL);
                CREATE TEMP TABLE seen(chunk_key TEXT PRIMARY KEY);
            """)
            db.executemany("INSERT INTO scope VALUES (?)", ((d,) for d in document_ids))
            db.executemany("INSERT INTO seen VALUES (?)", ((key,) for key in set(seen)))
            for term, count in terms.items():
                db.execute("INSERT INTO query_terms SELECT id, idf * ? FROM terms WHERE token = ?",
                           (count, term))
            # CROSS JOIN fixes the candidate-first loop order. Global postings
            # are never ranked then filtered; seen items are excluded before LIMIT.
            hits = db.execute("""
                SELECT c.id, SUM(q.weight * p.tf /
                    (p.tf + :k1 * (1 - :b + :b * c.term_count / :avgdl))) AS score
                FROM scope AS s
                CROSS JOIN chunks AS c INDEXED BY chunks_by_doc ON c.docid = s.docid
                CROSS JOIN query_terms AS q
                JOIN postings AS p ON p.chunk_id = c.id AND p.term_id = q.term_id
                LEFT JOIN seen AS x ON x.chunk_key = c.chunk_key
                WHERE x.chunk_key IS NULL
                GROUP BY c.id ORDER BY score DESC, c.id ASC LIMIT :k
            """, dict(k1=self.meta["k1"], b=self.meta["b"], avgdl=self.meta["avgdl"], k=k)).fetchall()
            return [dict(db.execute("SELECT * FROM chunks WHERE id = ?", (h["id"],)).fetchone(),
                         score=h["score"]) for h in hits]
