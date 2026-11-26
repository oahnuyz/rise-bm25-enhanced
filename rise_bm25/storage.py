"""Atomic output, fingerprints and API usage accounting."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import threading
from datetime import datetime, timezone

_append_lock = threading.RLock()


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


@contextmanager
def atomic_output(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as file:
            yield file
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_json(path, value):
    with atomic_output(path) as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')


def append(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with _append_lock, path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(value, ensure_ascii=False) + '\n')
        f.flush()


def usage_totals(events):
    result = dict(input_tokens=0, output_tokens=0, total_tokens=0,
                  successful_requests=0, missing_usage_requests=0, usage_complete=True)
    seen = set()
    for event in events:
        if event.get('event') != 'response' or not 200 <= event.get('http_status', 0) < 300:
            continue
        key = event['http_id']
        if key in seen:
            raise ValueError('Duplicate response in usage ledger: ' + str(key))
        seen.add(key); result['successful_requests'] += 1
        u = event.get('usage') or {}
        fields = [u.get(k) for k in ['prompt_tokens', 'completion_tokens', 'total_tokens']]
        valid = all(type(v) is int and v >= 0 for v in fields)
        valid = valid and fields[0] + fields[1] == fields[2]
        if valid:
            for key, value in zip(['input_tokens', 'output_tokens', 'total_tokens'], fields):
                result[key] += value
        else:
            result['missing_usage_requests'] += 1
            result['usage_complete'] = False
    return result


def new_attempt(root):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    numbers = [int(p.name.split('_')[1]) for p in root.glob('attempt_*') if p.is_dir()]
    attempt = root / f'attempt_{max(numbers, default=0)+1}'
    attempt.mkdir()
    return attempt


def safe_id(value):
    # Exact source ID is retained in records; filenames cannot introduce paths.
    return hashlib.sha256(str(value).encode()).hexdigest()[:24]


def atomic_text(path, value):
    with atomic_output(path) as file:
        file.write(value)
