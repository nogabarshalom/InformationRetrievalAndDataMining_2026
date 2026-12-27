"""
Co-occurrence (raw term-frequency) vectorization for documents and queries (Part B).

Runs as a single self-contained entry point on top of `vector_prep_utils.py`
(which delegates tokenization/MeSH rules to `text_proccesing3.py` and reuses
`part_b_outputs/tokenized_cache.json` when available).

Outputs in `part_b_outputs/`:
- vocab_cooccurrence.txt
- vocab_cooccurrence.json
- doc_vectors_cooccurrence.txt
- query_vectors_cooccurrence.txt
"""

import argparse
import time
import numpy as np
from scipy.sparse import csr_matrix
from vector_prep_utils import export_artifacts, load_corpus_and_queries


def _build_cooccurrence_matrix(tokens_list, vocab_to_idx):
    """Builds a deterministic raw term-count CSR matrix (shape: N x |V|, dtype int64)."""
    vocab_size = len(vocab_to_idx)
    n_docs = len(tokens_list)
    if vocab_size == 0 or n_docs == 0:
        return csr_matrix((n_docs, vocab_size), dtype=np.int64)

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
            data.append(counts[c_idx])

    return csr_matrix(
        (np.array(data, dtype=np.int64), (rows, cols)),
        shape=(n_docs, vocab_size),
        dtype=np.int64,
    )


def _iter_rows(mat):
    for i in range(mat.shape[0]):
        yield mat.getrow(i).toarray().ravel()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export co-occurrence (raw TF) doc/query vectors."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for spaCy pipe when building cache.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable reading/writing tokenized_cache.json.",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Ignore existing tokenized_cache.json and rebuild from corpus.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=10,
        help="Number of document vectors to sample into doc_vectors_cooccurrence.txt.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed for document sampling.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    t0 = time.time()

    _, doc_tokens, _, query_tokens, vocab, vocab_to_idx = load_corpus_and_queries(
        batch_size=args.batch_size,
        use_cache=not args.no_cache,
        force_rebuild=args.force_rebuild,
    )

    doc_mat = _build_cooccurrence_matrix(doc_tokens, vocab_to_idx)
    query_mat = _build_cooccurrence_matrix(query_tokens, vocab_to_idx)

    export_artifacts(
        method_name="cooccurrence",
        vocab=vocab,
        doc_rows_iter=_iter_rows(doc_mat),
        query_rows_iter=_iter_rows(query_mat),
        n_docs=doc_mat.shape[0],
        sample_size=args.sample_size,
        seed=args.seed,
        expected_dim=doc_mat.shape[1],
    )

    print(
        f"[cooccurrence] docs={doc_mat.shape}, queries={query_mat.shape}, "
        f"nnz_docs={doc_mat.nnz}, max_tf={int(doc_mat.data.max()) if doc_mat.nnz else 0}, "
        f"elapsed={time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()