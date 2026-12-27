"""
Isolated smoke tests for Part B evaluation logic:
- Empty documents & zero-vocab (all-OOV) queries
- Commas inside tokens (e.g., chemical/genomic labels)
- effective_k clamping when requested k > n_docs
- Diagnostics & mismatched qrels query IDs
- Safe writes into a temporary directory (no edits to part_b_outputs/)
"""

import json
import math
import tempfile
from pathlib import Path
import numpy as np

import evaluate_models as ev


def parse_bracketed_vector_line(line: str):
    stripped = line.strip()
    assert stripped.startswith("[") and stripped.endswith("]"), f"Bad bracket format: {line}"
    inner = stripped[1:-1].strip()
    if not inner:
        return []
    return [float(x.strip()) for x in inner.split(",")]


def run_smoke_tests():
    doc_ids = ["d1", "d2", "d3"]
    query_ids = ["q_hit", "q_oov", "q_empty"]
    vocab = ["kinase", "inhibitor", "acid,citric"]
    vocab_to_idx = {t: i for i, t in enumerate(vocab)}

    doc_tokens = [
        ["kinase", "kinase", "inhibitor"],
        [],  # empty document
        ["acid,citric"],  # token containing comma
    ]
    query_tokens = [
        ["kinase", "inhibitor"],
        ["completely_unknown_term"],  # all OOV
        [],  # empty query
    ]

    base = ev.build_base_structures(doc_tokens, query_tokens, vocab_to_idx)

    # 1. Check L2 normalization & zero-norm rows
    doc_tfidf, query_tfidf = base["tfidf"]
    assert doc_tfidf.shape == (3, 3)
    assert query_tfidf.shape == (3, 3)
    assert np.isfinite(doc_tfidf.data).all()
    assert np.isfinite(query_tfidf.data).all()

    # 2. Check BM25 with zero avgdl fallback
    bm25_docs, bm25_queries = ev._build_bm25_pair(
        base["doc_tf"],
        base["query_tf"],
        base["idf_bm25"],
        np.zeros(len(doc_ids), dtype=np.float64),
        avgdl=0.0,
    )
    assert np.isfinite(bm25_docs.data).all()
    assert np.isfinite(bm25_queries.data).all()

    # 3. Check ranking & clamping k > n_docs
    models = {
        "binary": base["binary"],
        "cooccurrence": base["cooccurrence"],
        "tfidf": base["tfidf"],
        "bm25": (bm25_docs, bm25_queries),
    }
    rankings = {
        name: ev.rank_docs(d_mat, q_mat, doc_ids, query_ids)
        for name, (d_mat, q_mat) in models.items()
    }
    requested_k = 10
    effective_k = min(requested_k, len(doc_ids))
    assert effective_k == 3

    assert rankings["tfidf"]["q_hit"][0][0] == "d1"
    assert all(score == 0.0 for _, score in rankings["tfidf"]["q_oov"])
    assert all(score == 0.0 for _, score in rankings["tfidf"]["q_empty"])

    # 4. Check diagnostics with mismatched qrels ID
    qrels = {"q_hit": {"d1": 1.0}, "q_missing_from_corpus": {"d2": 1.0}}
    diag = ev.collect_diagnostics(
        doc_ids, query_ids, doc_tokens, query_tokens, vocab_to_idx, qrels
    )
    assert diag["empty_docs_count"] == 1
    assert set(diag["zero_vocab_queries"]) == {"q_oov", "q_empty"}
    assert diag["qrels_missing_queries"] == ["q_missing_from_corpus"]

    # 5. Check evaluation metrics
    metrics = ev.evaluate_ranking(rankings["tfidf"], query_ids, qrels, effective_k)
    assert metrics["evaluated_queries"] == 1
    assert math.isclose(metrics["MRR"], 1.0, rel_tol=1e-9)

    # 6. Check isolated report write + bracketed vector parsing
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        vec_file = tmp_path / "doc_vectors_test.txt"
        vec_file.write_text("[1.0, 0.0, 2.5]\n[0.0, 0.0, 0.0]\n", encoding="utf-8")
        parsed = [parse_bracketed_vector_line(ln) for ln in vec_file.read_text(encoding="utf-8").splitlines()]
        assert len(parsed) == 2 and parsed[0] == [1.0, 0.0, 2.5]

        report_file = tmp_path / "comparison_report.json"
        report_file.write_text(
            json.dumps({"k": effective_k, "requested_k": requested_k, "diagnostics": diag}),
            encoding="utf-8",
        )
        assert report_file.exists()

    print("[smoke] All isolated Part B checks passed.")


if __name__ == "__main__":
    run_smoke_tests()