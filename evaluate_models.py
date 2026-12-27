"""
Compare retrieval rankings and evaluation metrics across Part B models:
- binary
- cooccurrence
- tfidf
- bm25 (plus optional k1/b sensitivity grid search)

Uses `part_b_outputs/tokenized_cache.json` for full-corpus matrices and
evaluates against qrels (including `qrel_6.jsonl` with `rel_docs`).
"""

import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix, diags

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "G06-20261027"
OUTPUT_DIR = BASE_DIR / "part_b_outputs"
CACHE_FILE = OUTPUT_DIR / "tokenized_cache.json"
MODELS = ("binary", "cooccurrence", "tfidf", "bm25")


def _build_raw_tf_matrix(tokens_list, vocab_to_idx):
    vocab_size = len(vocab_to_idx)
    n_docs = len(tokens_list)
    if vocab_size == 0 or n_docs == 0:
        return csr_matrix((n_docs, vocab_size), dtype=np.float64)

    rows, cols, data = [], [], []
    for r_idx, toks in enumerate(tokens_list):
        if not toks:
            continue
        counts = {}
        for t in toks:
            idx = vocab_to_idx.get(t)
            if idx is not None:
                counts[idx] = counts.get(idx, 0) + 1
        for c_idx in sorted(counts):
            rows.append(r_idx)
            cols.append(c_idx)
            data.append(float(counts[c_idx]))

    return csr_matrix(
        (np.array(data, dtype=np.float64), (rows, cols)),
        shape=(n_docs, vocab_size),
        dtype=np.float64,
    )


def _l2_normalize_rows(mat):
    mat = mat.tocsr().copy()
    norms = np.sqrt(np.asarray(mat.power(2).sum(axis=1)).ravel())
    inv = np.zeros_like(norms, dtype=np.float64)
    mask = norms > 0
    inv[mask] = 1.0 / norms[mask]
    return diags(inv).dot(mat).tocsr()


def _build_bm25_pair(doc_tf, query_tf, idf_bm25, doc_lengths, avgdl, k1=1.5, b=0.75):
    doc_bm25 = doc_tf.tocsr().copy()
    safe_avgdl = float(avgdl) if avgdl and avgdl > 0 else 1.0
    if doc_bm25.nnz > 0:
        rows, cols = doc_bm25.nonzero()
        dl_norm = k1 * (1.0 - b + b * (doc_lengths[rows] / safe_avgdl))
        doc_bm25.data = (
            idf_bm25[cols] * (doc_bm25.data * (k1 + 1.0)) / (doc_bm25.data + dl_norm)
        ).astype(np.float64)

    query_bm25 = query_tf.tocsr().copy()
    if query_bm25.nnz > 0:
        query_bm25.data = np.ones_like(query_bm25.data, dtype=np.float64)
    return doc_bm25, query_bm25


def build_base_structures(doc_tokens, query_tokens, vocab_to_idx):
    n_docs = len(doc_tokens)
    vocab_size = len(vocab_to_idx)

    doc_tf = _build_raw_tf_matrix(doc_tokens, vocab_to_idx)
    query_tf = _build_raw_tf_matrix(query_tokens, vocab_to_idx)

    df = np.bincount(doc_tf.nonzero()[1], minlength=vocab_size).astype(np.float64)
    doc_lengths = np.array([len(toks) for toks in doc_tokens], dtype=np.float64)
    avgdl = float(np.mean(doc_lengths)) if n_docs > 0 else 1.0
    if avgdl == 0.0:
        avgdl = 1.0
    idf_bm25 = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    # Binary
    doc_bin = doc_tf.copy()
    if doc_bin.nnz > 0:
        doc_bin.data = np.ones_like(doc_bin.data, dtype=np.float64)
    query_bin = query_tf.copy()
    if query_bin.nnz > 0:
        query_bin.data = np.ones_like(query_bin.data, dtype=np.float64)

    # Co-occurrence (raw term counts)
    doc_cooc = doc_tf.tocsr().copy()
    query_cooc = query_tf.tocsr().copy()

    # TF-IDF (sublinear TF + smooth IDF + L2 norm)
    idf_tfidf = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0
    doc_sub = doc_tf.copy()
    if doc_sub.nnz > 0:
        doc_sub.data = 1.0 + np.log(doc_sub.data)
    query_sub = query_tf.copy()
    if query_sub.nnz > 0:
        query_sub.data = 1.0 + np.log(query_sub.data)

    doc_tfidf = _l2_normalize_rows(doc_sub.multiply(idf_tfidf).tocsr())
    query_tfidf = _l2_normalize_rows(query_sub.multiply(idf_tfidf).tocsr())

    return {
        "doc_tf": doc_tf,
        "query_tf": query_tf,
        "idf_bm25": idf_bm25,
        "doc_lengths": doc_lengths,
        "avgdl": avgdl,
        "binary": (doc_bin, query_bin),
        "cooccurrence": (doc_cooc, query_cooc),
        "tfidf": (doc_tfidf, query_tfidf),
    }


def find_qrels_file(explicit_path=None):
    if explicit_path:
        p = Path(explicit_path)
        return p if p.exists() else None

    candidates = []
    for folder in (DATA_DIR, BASE_DIR, OUTPUT_DIR):
        if not folder.exists():
            continue
        for pat in ("*qrel*.tsv", "*qrel*.txt", "*qrel*.csv", "*qrel*.jsonl"):
            candidates.extend(folder.glob(pat))
    return sorted(set(candidates))[0] if candidates else None


def load_qrels(path):
    qrels = {}
    suffix = path.suffix.lower()

    if suffix == ".jsonl":
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            qid = str(obj.get("query_id", obj.get("qid", ""))).strip()
            if not qid:
                continue

            if isinstance(obj.get("rel_docs"), list):
                rel_map = qrels.setdefault(qid, {})
                for did in obj["rel_docs"]:
                    rel_map[str(did).strip()] = 1.0
                continue

            did = str(obj.get("doc_id", obj.get("did", ""))).strip()
            rel = float(obj.get("relevance", obj.get("rel", 0)))
            if did:
                qrels.setdefault(qid, {})[did] = rel
        return qrels

    if suffix == ".csv":
        with open(path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                qid = str(row.get("query_id") or row.get("qid") or "").strip()
                did = str(row.get("doc_id") or row.get("docno") or "").strip()
                rel = float(row.get("relevance") or row.get("rel") or 0)
                if qid and did:
                    qrels.setdefault(qid, {})[did] = rel
        return qrels

    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 4:
            qid, _, did, rel = parts[0], parts[1], parts[2], parts[3]
        elif len(parts) == 3:
            qid, did, rel = parts[0], parts[1], parts[2]
        else:
            continue
        qrels.setdefault(str(qid).strip(), {})[str(did).strip()] = float(rel)
    return qrels


def compute_query_metrics(ranked_doc_ids, rel_map, k):
    relevant_ids = {did for did, rel in rel_map.items() if rel > 0}
    if not relevant_ids:
        return None

    top_k = ranked_doc_ids[:k]
    hits_k = sum(1 for did in top_k if did in relevant_ids)
    p_at_k = hits_k / float(k)
    r_at_k = hits_k / float(len(relevant_ids))

    mrr = 0.0
    for rank, did in enumerate(ranked_doc_ids, start=1):
        if did in relevant_ids:
            mrr = 1.0 / rank
            break

    hits = 0
    prec_sum = 0.0
    for rank, did in enumerate(ranked_doc_ids, start=1):
        if did in relevant_ids:
            hits += 1
            prec_sum += hits / float(rank)
    ap = prec_sum / float(len(relevant_ids))

    dcg = 0.0
    for rank, did in enumerate(top_k, start=1):
        rel = rel_map.get(did, 0.0)
        if rel > 0:
            dcg += (2.0**rel - 1.0) / math.log2(rank + 1)

    ideal_rels = sorted((rel for rel in rel_map.values() if rel > 0), reverse=True)[:k]
    idcg = sum(
        (2.0**rel - 1.0) / math.log2(rank + 1)
        for rank, rel in enumerate(ideal_rels, start=1)
    )
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    return {
        f"P@{k}": p_at_k,
        f"R@{k}": r_at_k,
        "MRR": mrr,
        f"NDCG@{k}": ndcg,
        "MAP": ap,
    }


def rank_docs(doc_mat, query_mat, doc_ids, query_ids):
    scores = (query_mat @ doc_mat.T).toarray()
    model_ranks = {}
    for q_idx, qid in enumerate(query_ids):
        order = np.argsort(-scores[q_idx], kind="mergesort")
        model_ranks[qid] = [(doc_ids[i], float(scores[q_idx, i])) for i in order]
    return model_ranks


def evaluate_ranking(model_ranks, query_ids, qrels, k):
    per_q = []
    for qid in query_ids:
        if qid not in qrels:
            continue
        ranked_ids = [did for did, _ in model_ranks[qid]]
        m = compute_query_metrics(ranked_ids, qrels[qid], k)
        if m is not None:
            per_q.append(m)
    if not per_q:
        return {"evaluated_queries": 0}
    agg = {metric: float(np.mean([d[metric] for d in per_q])) for metric in per_q[0]}
    return {"evaluated_queries": len(per_q), **agg}


def collect_diagnostics(doc_ids, query_ids, doc_tokens, query_tokens, vocab_to_idx, qrels=None):
    empty_docs = [doc_ids[i] for i, toks in enumerate(doc_tokens) if not toks]
    query_oov = {}
    zero_vocab_queries = []

    for qid, toks in zip(query_ids, query_tokens):
        if not toks:
            zero_vocab_queries.append(qid)
            continue
        oov = [t for t in toks if t not in vocab_to_idx]
        if len(oov) == len(toks):
            zero_vocab_queries.append(qid)
        if oov:
            query_oov[qid] = {"oov_count": len(oov), "total_tokens": len(toks)}

    qrels_missing_queries = []
    if qrels is not None:
        q_set = {str(q) for q in query_ids}
        qrels_missing_queries = sorted(set(qrels.keys()) - q_set)

    return {
        "n_docs": len(doc_ids),
        "n_queries": len(query_ids),
        "vocab_size": len(vocab_to_idx),
        "empty_docs_count": len(empty_docs),
        "zero_vocab_queries": zero_vocab_queries,
        "query_oov": query_oov,
        "qrels_missing_queries": qrels_missing_queries,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compare Binary, Co-occurrence, TF-IDF, and BM25 rankings."
    )
    parser.add_argument("--k", type=int, default=10, help="Cutoff K for P@K, R@K, NDCG@K.")
    parser.add_argument("--top-print", type=int, default=5, help="Top docs to print per query.")
    parser.add_argument("--qrels", type=str, default=None, help="Optional path to qrels file.")
    parser.add_argument("--k1", type=float, default=1.5, help="Default BM25 k1 parameter.")
    parser.add_argument("--b", type=float, default=0.75, help="Default BM25 b parameter.")
    parser.add_argument(
        "--bm25-grid",
        action="store_true",
        help="Force recomputing the BM25 k1 x b sensitivity grid search.",
    )
    parser.add_argument(
        "--no-bm25-grid",
        action="store_true",
        help="Skip BM25 sensitivity grid search even if no matching cached grid exists.",
    )
    parser.add_argument(
        "--k1-values",
        type=float,
        nargs="+",
        default=[0.5, 0.9, 1.2, 1.5, 2.0],
        help="List of k1 values for --bm25-grid.",
    )
    parser.add_argument(
        "--b-values",
        type=float,
        nargs="+",
        default=[0.0, 0.25, 0.5, 0.75, 1.0],
        help="List of b values for --bm25-grid.",
    )
    args = parser.parse_args()

    if not CACHE_FILE.exists():
        raise FileNotFoundError(
            f"Missing cache file: {CACHE_FILE}. Run the vectorization/cache builder first."
        )

    cache = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    doc_ids = cache["doc_ids"]
    query_ids = cache["query_ids"]
    doc_tokens = cache["doc_tokens"]
    query_tokens = cache["query_tokens"]
    vocab = cache["vocab"]
    vocab_to_idx = {t: i for i, t in enumerate(vocab)}

    base = build_base_structures(doc_tokens, query_tokens, vocab_to_idx)
    bm25_default = _build_bm25_pair(
        base["doc_tf"],
        base["query_tf"],
        base["idf_bm25"],
        base["doc_lengths"],
        base["avgdl"],
        k1=args.k1,
        b=args.b,
    )

    models = {
        "binary": base["binary"],
        "cooccurrence": base["cooccurrence"],
        "tfidf": base["tfidf"],
        "bm25": bm25_default,
    }

    rankings = {
        name: rank_docs(doc_mat, query_mat, doc_ids, query_ids)
        for name, (doc_mat, query_mat) in models.items()
    }

    effective_k = min(args.k, len(doc_ids))
    if effective_k <= 0:
        raise ValueError("Corpus contains no documents to rank.")
    if effective_k != args.k:
        print(
            f"[warn] Requested k={args.k} > n_docs={len(doc_ids)}; using k={effective_k}.",
            flush=True,
        )

    qrels_path = find_qrels_file(args.qrels)
    qrels = load_qrels(qrels_path) if qrels_path is not None else None
    diagnostics = collect_diagnostics(
        doc_ids, query_ids, doc_tokens, query_tokens, vocab_to_idx, qrels
    )

    if diagnostics["empty_docs_count"]:
        print(f"[warn] Found {diagnostics['empty_docs_count']} empty documents.", flush=True)
    if diagnostics["zero_vocab_queries"]:
        print(
            f"[warn] Queries with 0 in-vocab tokens: {diagnostics['zero_vocab_queries']}",
            flush=True,
        )
    if diagnostics["qrels_missing_queries"]:
        print(
            f"[warn] Qrels query_ids not in corpus queries: {diagnostics['qrels_missing_queries']}",
            flush=True,
        )

    try:
        from cache_utils import (
            compute_corpus_fingerprint,
            compute_grid_key,
            compute_queries_fingerprint,
        )
        corpus_fp = compute_corpus_fingerprint(doc_ids, doc_tokens, vocab)
        queries_fp = compute_queries_fingerprint(query_ids, query_tokens)
        grid_key = compute_grid_key(
            corpus_fp, queries_fp, qrels_path, effective_k, args.k1_values, args.b_values
        )
    except ImportError:
        corpus_fp = queries_fp = grid_key = None

    diagnostics["fingerprints"] = {
        "corpus": corpus_fp,
        "queries": queries_fp,
        "bm25_grid_key": grid_key,
    }

    report_path = OUTPUT_DIR / "comparison_report.json"
    existing_report = {}
    if report_path.exists():
        try:
            existing_report = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            existing_report = {}

    summary = {}
    grid_results = []

    if qrels is not None:
        print(f"[eval] Using qrels: {qrels_path}\n", flush=True)

        for name in MODELS:
            summary[name] = evaluate_ranking(rankings[name], query_ids, qrels, effective_k)

        header = (
            f"{'Model':<13} {'Q':>3} {f'P@{effective_k}':>8} {f'R@{effective_k}':>8} "
            f"{'MRR':>8} {f'NDCG@{effective_k}':>9} {'MAP':>8}"
        )
        print(header)
        print("-" * len(header))
        for name in MODELS:
            s = summary[name]
            if s.get("evaluated_queries", 0) == 0:
                print(f"{name:<13} {'0':>3}  (no matching qrels)")
                continue
            print(
                f"{name:<13} {s['evaluated_queries']:>3} "
                f"{s[f'P@{effective_k}']:>8.4f} {s[f'R@{effective_k}']:>8.4f} "
                f"{s['MRR']:>8.4f} {s[f'NDCG@{effective_k}']:>9.4f} {s['MAP']:>8.4f}"
            )

        prev_key = (
            existing_report.get("diagnostics", {})
            .get("fingerprints", {})
            .get("bm25_grid_key")
        )
        prev_grid = existing_report.get("bm25_grid") or []
        has_matching_grid = bool(grid_key and prev_key == grid_key and prev_grid)
        run_grid = args.bm25_grid or (not args.no_bm25_grid and not has_matching_grid)

        if has_matching_grid and not args.bm25_grid:
            grid_results = prev_grid
            print(
                f"\n[eval] Reused cached BM25 grid ({len(grid_results)} entries) for matching key.",
                flush=True,
            )
        elif run_grid:
            print(f"\n[eval] BM25 sensitivity grid (k1 x b), sorted by MAP:")
            g_header = (
                f"{'k1':>5} {'b':>5} {f'P@{effective_k}':>8} {f'R@{effective_k}':>8} "
                f"{'MRR':>8} {f'NDCG@{effective_k}':>9} {'MAP':>8}"
            )
            print(g_header)
            print("-" * len(g_header))
            for k1 in args.k1_values:
                for b in args.b_values:
                    d_mat, q_mat = _build_bm25_pair(
                        base["doc_tf"],
                        base["query_tf"],
                        base["idf_bm25"],
                        base["doc_lengths"],
                        base["avgdl"],
                        k1=k1,
                        b=b,
                    )
                    r = rank_docs(d_mat, q_mat, doc_ids, query_ids)
                    m = evaluate_ranking(r, query_ids, qrels, effective_k)
                    if m.get("evaluated_queries", 0) > 0:
                        grid_results.append({"k1": k1, "b": b, **m})

            grid_results.sort(key=lambda x: (x["MAP"], x[f"NDCG@{effective_k}"]), reverse=True)
            for row in grid_results:
                print(
                    f"{row['k1']:>5.2f} {row['b']:>5.2f} "
                    f"{row[f'P@{effective_k}']:>8.4f} {row[f'R@{effective_k}']:>8.4f} "
                    f"{row['MRR']:>8.4f} {row[f'NDCG@{effective_k}']:>9.4f} {row['MAP']:>8.4f}"
                )
            if grid_results:
                best = grid_results[0]
                print(
                    f"\n[best bm25] k1={best['k1']}, b={best['b']} -> "
                    f"MAP={best['MAP']:.4f}, NDCG@{effective_k}={best[f'NDCG@{effective_k}']:.4f}, "
                    f"P@{effective_k}={best[f'P@{effective_k}']:.4f}, MRR={best['MRR']:.4f}"
                )
    else:
        print("[eval] No qrels file found -> printing Top-K rankings and pairwise Jaccard@K.\n", flush=True)
        for i, a in enumerate(MODELS):
            for b_name in MODELS[i + 1 :]:
                overlaps = []
                for qid in query_ids:
                    set_a = {did for did, _ in rankings[a][qid][:effective_k]}
                    set_b = {did for did, _ in rankings[b_name][qid][:effective_k]}
                    union = len(set_a | set_b)
                    overlaps.append(len(set_a & set_b) / union if union else 0.0)
                key = f"jaccard@{effective_k}_{a}_vs_{b_name}"
                summary[key] = float(np.mean(overlaps))
                print(f"{key}: {summary[key]:.4f}")

    print()
    for qid in query_ids:
        print(f"Query {qid}:")
        for name in MODELS:
            top_str = ", ".join(
                f"{did} ({sc:.3f})" for did, sc in rankings[name][qid][: args.top_print]
            )
            print(f"  {name:<12}: {top_str}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    compact_ranks = {
        name: {
            qid: [
                {"doc_id": did, "score": sc}
                for did, sc in rankings[name][qid][:effective_k]
            ]
            for qid in query_ids
        }
        for name in MODELS
    }
    report_path.write_text(
        json.dumps(
            {
                "k": effective_k,
                "requested_k": args.k,
                "qrels": str(qrels_path) if qrels_path else None,
                "diagnostics": diagnostics,
                "summary": summary,
                "bm25_grid": grid_results,
                "top_k": compact_ranks,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[eval] Saved report -> {report_path}", flush=True)


if __name__ == "__main__":
    main()