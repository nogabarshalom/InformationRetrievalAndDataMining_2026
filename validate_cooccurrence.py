import argparse
from pathlib import Path
from validate_base import load_jsonl, validate_part_b_base

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "G06-20261027"
QUERIES_FILE = DATA_DIR / "queries_6.jsonl"
OUTPUT_DIR = BASE_DIR / "part_b_outputs"


def _parse_nonneg_ints(rows, label):
    parsed = []
    errors = []
    for r_idx, row in enumerate(rows):
        vals = []
        for c_idx, raw in enumerate(row):
            try:
                v = int(raw)
            except ValueError:
                errors.append(f"{label}[{r_idx},{c_idx}] non-integer value: {raw!r}")
                continue
            if v < 0:
                errors.append(f"{label}[{r_idx},{c_idx}] negative count: {v}")
            vals.append(v)
        parsed.append(vals)
    return parsed, errors


def parse_args():
    parser = argparse.ArgumentParser(
        description="Validate Part B co-occurrence outputs."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory containing part_b_outputs artifacts.",
    )
    parser.add_argument(
        "--expected-doc-samples",
        type=int,
        default=10,
        help="Expected number of sampled document vectors.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    qrel_query_ids = None
    if QUERIES_FILE.exists():
        queries = load_jsonl(QUERIES_FILE)
        qrel_query_ids = {
            str(q.get("query_id", i)).strip() for i, q in enumerate(queries)
        }

    errors, cache, vocab, doc_rows, query_rows = validate_part_b_base(
        method_name="cooccurrence",
        qrel_query_ids=qrel_query_ids,
        expected_doc_samples=args.expected_doc_samples,
        out_dir=args.out_dir,
    )

    doc_vals, doc_err = _parse_nonneg_ints(doc_rows, "doc_vectors_cooccurrence")
    query_vals, q_err = _parse_nonneg_ints(query_rows, "query_vectors_cooccurrence")
    errors.extend(doc_err)
    errors.extend(q_err)

    doc_nnz = sum(1 for r in doc_vals for v in r if v > 0)
    query_nnz_per_row = [sum(1 for v in r if v > 0) for r in query_vals]
    if all(c == 0 for c in query_nnz_per_row):
        errors.append("[cooccurrence] all query vectors are all-zero")

    max_doc_tf = max((max(r) for r in doc_vals if r), default=0)
    max_q_tf = max((max(r) for r in query_vals if r), default=0)

    print(
        f"[cooccurrence] vocab={len(vocab)}, doc_samples={len(doc_rows)}, "
        f"queries={len(query_rows)}, nnz_docs={doc_nnz}, "
        f"query_nnz={query_nnz_per_row}, max_doc_tf={max_doc_tf}, max_q_tf={max_q_tf}",
        flush=True,
    )

    if errors:
        print("\nFAILED:")
        for err in errors:
            print(f"- {err}")
        raise SystemExit(1)

    print("\nPASS: Co-occurrence validation succeeded.")


if __name__ == "__main__":
    main()