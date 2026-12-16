"""
Course: Information Retrieval and Data Mining (42001) - HIT
Assignment: Final Project - Part A, Step 0 (Pre-Processing Data Integrity Audit)

Description:
    Performs an initial exploratory data quality audit across all three raw G06
    dataset files (`all_docs_6.jsonl`, `queries_6.jsonl`, `qrel_6.jsonl`) prior
    to NLP preprocessing. Checks schema consistency, missing/empty fields,
    duplicate IDs or text records, and cross-file referential integrity.
"""

from collections import Counter
import json
import os
import pandas as pd

# Resolve dataset paths relative to the current script directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "G06-20261027")

DOCS_FILE = os.path.join(DATA_DIR, "all_docs_6.jsonl")
QUERIES_FILE = os.path.join(DATA_DIR, "queries_6.jsonl")
QREL_FILE = os.path.join(DATA_DIR, "qrel_6.jsonl")

# Configure pandas display options so summary tables print without column truncation
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)


def load_jsonl(path):
    """
    Loads records from a JSON Lines (.jsonl) file while tracking blank lines.

    Args:
        path (str): File system path to the target `.jsonl` file.

    Returns:
        tuple[list[dict], int]: A tuple containing the list of parsed JSON
            dictionaries and the count of skipped whitespace-only lines.
    """
    records = []
    empty_lines = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            # Skip blank lines to prevent JSONDecodeError on trailing newlines
            if not line.strip():
                empty_lines += 1
                continue
            records.append(json.loads(line))
    return records, empty_lines


def audit_documents(docs):
    """
    Audits the raw document corpus (`all_docs_6.jsonl`) for schema uniformity,
    missing or whitespace-only fields, duplicate `doc_id` keys, and duplicate
    textual content across distinct IDs.

    Args:
        docs (list[dict]): List of raw document records loaded from the corpus.

    Returns:
        tuple[set[str], set[str]]: A tuple containing:
            - valid_doc_ids: Set of all normalized `doc_id` strings in the corpus.
            - empty_abstract_ids: Set of `doc_id` strings whose `abstract` field
              is missing or empty.
    """
    print("=" * 85)
    print("1. DOCUMENTS AUDIT (`all_docs_6.jsonl`)")
    print("=" * 85)
    print(f"Total records loaded: {len(docs)}")

    # Verify that every JSON object shares the exact same set of dictionary keys
    key_patterns = Counter(tuple(sorted(d.keys())) for d in docs)
    print(f"Schema key patterns: {dict(key_patterns)}")

    # Distinguish true null values (None) from empty or whitespace-only strings
    missing_stats = []
    for field in ["doc_id", "title", "abstract"]:
        none_cnt = sum(1 for d in docs if d.get(field) is None)
        empty_cnt = sum(
            1 for d in docs
            if d.get(field) is not None and str(d.get(field)).strip() == ""
        )
        missing_stats.append({
            "Field": field,
            "Null (None)": none_cnt,
            "Empty / Whitespace": empty_cnt,
            "Valid Non-Empty": len(docs) - none_cnt - empty_cnt,
            "Empty %": round((none_cnt + empty_cnt) / len(docs) * 100, 2),
        })
    print("\nMissing / Empty Field Summary:")
    print(pd.DataFrame(missing_stats).to_string(index=False))

    # Detect duplicate document IDs and verify whether duplicate records are identical
    id_counts = Counter(str(d.get("doc_id", "")).strip() for d in docs)
    dup_ids = {did: cnt for did, cnt in id_counts.items() if cnt > 1}
    print(f"\nUnique doc_ids: {len(id_counts)} | Duplicate doc_ids: {len(dup_ids)}")
    for did, cnt in dup_ids.items():
        matches = [d for d in docs if str(d.get("doc_id", "")).strip() == did]
        identical = all(m == matches[0] for m in matches[1:])
        print(f"  -> Duplicate doc_id='{did}' (appears {cnt} times) | Exact identical records: {identical}")
        for idx, m in enumerate(matches, 1):
            t_preview = str(m.get("title", ""))[:65]
            a_len = len(str(m.get("abstract", "")).strip())
            print(f"     Copy {idx}: title='{t_preview}...' | abstract_chars={a_len}")

    # Check for repeated non-empty titles or abstracts (case-insensitive) across the corpus
    title_counts = Counter(
        str(d.get("title", "")).strip().lower()
        for d in docs
        if str(d.get("title", "")).strip()
    )
    abstract_counts = Counter(
        str(d.get("abstract", "")).strip().lower()
        for d in docs
        if str(d.get("abstract", "")).strip()
    )
    dup_titles = sum(1 for c in title_counts.values() if c > 1)
    dup_abstracts = sum(1 for c in abstract_counts.values() if c > 1)
    print(f"Duplicate non-empty titles (case-insensitive): {dup_titles}")
    print(f"Duplicate non-empty abstracts (case-insensitive): {dup_abstracts}\n")

    # Collect ID sets for downstream cross-file referential checks with qrel_6.jsonl
    valid_doc_ids = set(id_counts.keys())
    empty_abstract_ids = {
        str(d.get("doc_id", "")).strip()
        for d in docs
        if not str(d.get("abstract", "") or "").strip()
    }
    return valid_doc_ids, empty_abstract_ids


def audit_queries(queries):
    """
    Audits the biomedical query definitions (`queries_6.jsonl`) for schema
    consistency, unique query identifiers, field completeness, and word counts.

    Args:
        queries (list[dict]): List of query records loaded from `queries_6.jsonl`.

    Returns:
        set[str]: Set of normalized `query_id` strings present in the query file.
    """
    print("=" * 85)
    print("2. QUERIES AUDIT (`queries_6.jsonl`)")
    print("=" * 85)
    print(f"Total queries loaded: {len(queries)}")

    # Verify uniform keys across all query records
    key_patterns = Counter(tuple(sorted(q.keys())) for q in queries)
    print(f"Schema key patterns: {dict(key_patterns)}")

    qids = [str(q.get("query_id", "")).strip() for q in queries]
    print(f"Unique query_ids: {len(set(qids))} -> {qids}")

    # Measure token length per PICO-relevant field (title, need, context) and flag blanks
    rows = []
    for q in queries:
        rows.append({
            "query_id": str(q.get("query_id", "")).strip(),
            "title_words": len(str(q.get("title", "")).split()),
            "need_words": len(str(q.get("need", "")).split()),
            "context_words": len(str(q.get("context", "")).split()),
            "any_empty_field": any(
                not str(q.get(k, "") or "").strip()
                for k in ["query_id", "title", "need", "context"]
            ),
        })
    print("\nQuery Completeness & Length Breakdown:")
    print(pd.DataFrame(rows).to_string(index=False))
    print()
    return set(qids)


def audit_qrels(qrels_raw, valid_doc_ids, empty_abstract_ids, valid_query_ids):
    """
    Audits the GOLD ground-truth relevance file (`qrel_6.jsonl`) and verifies
    cross-file referential integrity against both `queries_6.jsonl` and
    `all_docs_6.jsonl`.

    Args:
        qrels_raw (list[dict]): Raw relevance records containing `query_id` and `rel_docs`.
        valid_doc_ids (set[str]): Set of all valid `doc_id`s in `all_docs_6.jsonl`.
        empty_abstract_ids (set[str]): Set of corpus `doc_id`s lacking an abstract.
        valid_query_ids (set[str]): Set of valid `query_id`s in `queries_6.jsonl`.

    Returns:
        None: Prints per-query relevance statistics and cross-query overlap counts.
    """
    print("=" * 85)
    print("3. GROUND-TRUTH RELEVANCE AUDIT (`qrel_6.jsonl`)")
    print("=" * 85)
    print(f"Total qrel entries loaded: {len(qrels_raw)}")

    # Check 1-to-1 alignment between query IDs in qrel_6.jsonl and queries_6.jsonl
    qrel_qids = [str(r.get("query_id", "")).strip() for r in qrels_raw]
    missing_in_queries = set(qrel_qids) - valid_query_ids
    missing_in_qrels = valid_query_ids - set(qrel_qids)
    print(f"Unique query_ids in qrels: {len(set(qrel_qids))} | Duplicate query entries: {len(qrel_qids) - len(set(qrel_qids))}")
    print(f"Orphan query_ids (in qrel but not queries): {missing_in_queries or 'None'}")
    print(f"Queries without qrel entry: {missing_in_qrels or 'None'}")

    # Inspect each query's relevant document list for internal duplicates,
    # missing corpus references, and title-only documents (empty abstracts)
    rows = []
    all_rel_docs = []
    for r in sorted(qrels_raw, key=lambda x: int(str(x["query_id"]))):
        qid = str(r["query_id"]).strip()
        rel_list = [str(d).strip() for d in r.get("rel_docs", [])]
        rel_set = set(rel_list)
        orphan_docs = rel_set - valid_doc_ids
        no_abstract_rels = rel_set & empty_abstract_ids
        all_rel_docs.extend(rel_list)

        rows.append({
            "Query ID": qid,
            "Raw Rel Count": len(rel_list),
            "Unique Rel Docs": len(rel_set),
            "Internal Dups": len(rel_list) - len(rel_set),
            "Missing in Corpus": len(orphan_docs),
            "Rel Docs w/o Abstract": len(no_abstract_rels),
        })

    print("\nPer-Query Relevance Integrity:")
    print(pd.DataFrame(rows).to_string(index=False))

    # Identify documents judged relevant across more than one query
    rel_doc_counts = Counter(all_rel_docs)
    multi_query_docs = sum(1 for c in rel_doc_counts.values() if c > 1)
    print(f"\nTotal relevant pairs: {len(all_rel_docs)} | Distinct relevant doc_ids across queries: {len(rel_doc_counts)}")
    print(f"Documents relevant to more than 1 query: {multi_query_docs}")


if __name__ == "__main__":
    # Load all three raw G06 dataset files
    docs, _ = load_jsonl(DOCS_FILE)
    queries, _ = load_jsonl(QUERIES_FILE)
    qrels_raw, _ = load_jsonl(QREL_FILE)

    # Run sequential integrity checks across documents, queries, and relevance judgments
    valid_doc_ids, empty_abstract_ids = audit_documents(docs)
    valid_query_ids = audit_queries(queries)
    audit_qrels(qrels_raw, valid_doc_ids, empty_abstract_ids, valid_query_ids)