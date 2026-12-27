"""
Incremental cache and fingerprint helpers for Part B.
Separates document-corpus state from query-set state so adding docs or
swapping queries can be tracked deterministically without stale reports.
"""

import hashlib
import json


def _sha256_obj(obj) -> str:
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_corpus_fingerprint(doc_ids, doc_tokens, vocab, prep_version="part_b_v1") -> str:
    items = [
        {"id": str(did), "hash": _sha256_obj(toks)}
        for did, toks in zip(doc_ids, doc_tokens)
    ]
    return _sha256_obj({
        "prep_version": prep_version,
        "vocab_hash": _sha256_obj(list(vocab)),
        "docs": items,
    })


def compute_queries_fingerprint(query_ids, query_tokens, prep_version="part_b_v1") -> str:
    items = [
        {"id": str(qid), "hash": _sha256_obj(toks)}
        for qid, toks in zip(query_ids, query_tokens)
    ]
    return _sha256_obj({
        "prep_version": prep_version,
        "queries": items,
    })


def compute_grid_key(corpus_fp: str, queries_fp: str, qrels_path, k: int, k1_values, b_values) -> str:
    return _sha256_obj({
        "corpus_fp": corpus_fp,
        "queries_fp": queries_fp,
        "qrels": str(qrels_path) if qrels_path else None,
        "k": int(k),
        "k1_values": list(k1_values),
        "b_values": list(b_values),
    })


def diff_item_cache(ids, tokens_list, existing_cache: dict):
    """
    Returns (changed_ids, updated_cache) where existing_cache maps
    id -> {"hash": str, "tokens": list[str]}.
    """
    updated = dict(existing_cache or {})
    changed = []
    for item_id, toks in zip(ids, tokens_list):
        key = str(item_id)
        item_hash = _sha256_obj(toks)
        prev = updated.get(key)
        if not prev or prev.get("hash") != item_hash:
            changed.append(key)
            updated[key] = {"hash": item_hash, "tokens": list(toks)}
    return changed, updated