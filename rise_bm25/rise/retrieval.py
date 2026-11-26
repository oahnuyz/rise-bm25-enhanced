"""Document-level BM25, using RISE tokenization and ranking."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

import bm25s
import Stemmer

def _stemmer() -> Stemmer.Stemmer:
    return Stemmer.Stemmer("english")


def build_index(
    documents: Iterable[tuple[str, str]],
    save_dir: Path,
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> dict:
    """Tokenize the corpus, build a BM25 index, save it + doc_ids to disk.

    Returns a small metadata dict (counts, params, paths).
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    doc_ids, texts = zip(*documents)
    print(f"  {len(doc_ids):,} docs, {sum(len(t) for t in texts)/1e9:.2f}GB raw text")

    print("tokenizing (stemmed, english stopwords) ...")
    tokens = bm25s.tokenize(texts, stopwords="en", stemmer=_stemmer(), show_progress=True)

    print(f"building BM25 (k1={k1}, b={b}) ...")
    retriever = bm25s.BM25(k1=k1, b=b)
    retriever.index(tokens, show_progress=True)

    index_dir = save_dir / "bm25_index"
    print(f"saving index to {index_dir} ...")
    retriever.save(str(index_dir))

    docids_path = save_dir / "doc_ids.json"
    docids_path.write_text(json.dumps(doc_ids), encoding="utf-8")

    meta = {
        "n_docs": len(doc_ids),
        "k1": k1,
        "b": b,
        "index_dir": index_dir.name,
        "doc_ids_path": docids_path.name,
    }
    (save_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("done.")
    return meta


def load_index(save_dir: Path) -> tuple[bm25s.BM25, list[str]]:
    save_dir = Path(save_dir)
    retriever = bm25s.BM25.load(str(save_dir / "bm25_index"), load_corpus=False)
    doc_ids: list[str] = json.loads((save_dir / "doc_ids.json").read_text(encoding="utf-8"))
    return retriever, doc_ids


def retrieve(
    retriever: bm25s.BM25,
    doc_ids: Sequence[str],
    query: str,
    k: int = 1000,
) -> list[tuple[str, float]]:
    """Return [(docid, score)] sorted by score desc, top-k."""
    tokens = bm25s.tokenize([query], stopwords="en", stemmer=_stemmer(), show_progress=False)
    results, scores = retriever.retrieve(tokens, k=min(k, len(doc_ids)), show_progress=False)
    # results shape: (n_queries=1, k) with internal doc indices
    out: list[tuple[str, float]] = []
    for idx, score in zip(results[0], scores[0]):
        out.append((doc_ids[int(idx)], float(score)))
    return out
