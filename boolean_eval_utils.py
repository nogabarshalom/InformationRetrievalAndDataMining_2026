"""
Course: Information Retrieval and Data Mining (42001) - HIT
Assignment: Final Project - Part A (Shared Boolean Evaluation Module)

Description:
    Provides shared data-loading, confusion-matrix calculation (TP, FP, FN, TN),
    and Boolean OR / Boolean AND retrieval evaluation routines used across
    Iterations 1, 2, and 3 (`eval_step1.py`, `eval_step2.py`, `eval_step3.py`).
"""

import json
import os
import re
import warnings
import pandas as pd

# Suppress non-critical FutureWarnings from downstream NLP/data dependencies
warnings.filterwarnings("ignore", category=FutureWarning)

# Resolve dataset and intermediate artifact paths relative to the project root
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "G06-20261027")

DOCS_FILE = os.path.join(DATA_DIR, "all_docs_6.jsonl")
QUERIES_FILE = os.path.join(DATA_DIR, "queries_6.jsonl")
QREL_FILE = os.path.join(DATA_DIR, "qrel_6.jsonl")
MESH_CACHE_FILE = os.path.join(BASE_DIR, "mesh_cache.json")
STEP3_OUTPUT_FILE = os.path.join(BASE_DIR, "step3_results.json")

# Configure pandas display options so benchmark tables print without truncation
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)


def load_jsonl(path):
    """
    Loads non-empty JSON objects from a JSON Lines (.jsonl) file.

    Args:
        path (str): File system path to the `.jsonl` file.

    Returns:
        list[dict]: Parsed JSON dictionaries from all non-blank lines.
    """
    with open(path, "r", encoding="utf-8") as f:
        # Skip whitespace-only lines to avoid JSONDecodeError
        return [json.loads(line) for line in f if line.strip()]


def load_evaluation_data():
    """
    Loads the raw G06 corpus documents, queries, and GOLD ground-truth
    relevance judgments for standardized retrieval evaluation.

    Returns:
        tuple[list[dict], list[dict], dict[str, set[str]]]: A tuple containing:
            - documents: Raw document records from `all_docs_6.jsonl`.
            - queries: Query definitions from `queries_6.jsonl`.
            - qrels: Dictionary mapping each normalized `query_id` string to a
              set of relevant `doc_id` strings from `qrel_6.jsonl`.
    """
    documents = load_jsonl(DOCS_FILE)
    queries = load_jsonl(QUERIES_FILE)

    # Normalize query_id and doc_id keys as stripped strings inside sets for O(1) lookup
    qrels = {
        str(row["query_id"]).strip(): {str(d).strip() for d in row.get("rel_docs", [])}
        for row in load_jsonl(QREL_FILE)
    }
    return documents, queries, qrels


def clean_html_urls(text):
    """
    Strips HTML/XML markup tags and HTTP/WWW URLs from raw text prior to tokenization.

    Args:
        text (str): Raw input text string.

    Returns:
        str: Cleaned text with markup tags and URLs replaced by spaces.
    """
    # Remove HTML tags (e.g., <p>, <i>, <br/>)
    text = re.sub(r"<[^>]+>", " ", text)
    # Remove web URLs starting with http(s):// or www.
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    return text


def run_boolean_benchmark(stage_label, doc_index, queries, qrels, query_processor):
    """
    Evaluates a single preprocessing stage under both Boolean OR and Boolean AND
    retrieval models against GOLD relevance judgments (`qrel_6.jsonl`).

    Args:
        stage_label (str): Descriptive label for the evaluated pipeline stage
            (e.g., "Iteration 1: Step 1 (Raw)").
        doc_index (dict[str, set[str]]): Inverted/document index mapping each
            unique `doc_id` to its processed set of vocabulary tokens.
        queries (list[dict]): List of query records containing `query_id` and `title`.
        qrels (dict[str, set[str]]): Ground-truth mapping from `query_id` to
            relevant `doc_id` sets.
        query_processor (callable): Function taking a raw query title string and
            returning `(q_terms, q_groups)`, where `q_terms` is a flat set of
            terms (for Boolean OR) and `q_groups` is a list of concept sets
            (for conjunctive Boolean AND).

    Returns:
        None: Prints per-query confusion matrices, Precision/Recall/F1 metrics,
            and unweighted Macro-averages across all queries for both Boolean modes.
    """
    # Total unique documents in the indexed corpus (2,999 after doc_id deduplication)
    total_docs = len(doc_index)
    summary_rows = []

    for mode in ["OR", "AND"]:
        rows = []
        for q in queries:
            qid = str(q["query_id"]).strip()
            q_text = str(q["title"]).strip()
            relevant = qrels.get(qid, set())

            # Process the query title using the exact same rules as the target stage
            q_terms, q_groups = query_processor(q_text)

            if mode == "OR":
                # Disjunctive retrieval: match documents containing at least one query term
                retrieved = {
                    did for did, d_tokens in doc_index.items()
                    if q_terms and (q_terms & d_tokens)
                }
            else:
                # Conjunctive retrieval: require every query concept group to match >= 1 token
                retrieved = {
                    did for did, d_tokens in doc_index.items()
                    if q_groups and all(group & d_tokens for group in q_groups)
                }

            # Compute set-theoretic confusion matrix counts against GOLD relevance
            tp = len(retrieved & relevant)
            fp = len(retrieved - relevant)
            fn = len(relevant - retrieved)
            tn = total_docs - tp - fp - fn

            # Compute Precision, Recall, and F1-score with zero-division guards
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

            rows.append({
                "Query ID": qid,
                "Query Title": q_text,
                "Terms": len(q_terms),
                "Relevant": len(relevant),
                "Retrieved": len(retrieved),
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "TN": tn,
                "Precision": round(precision, 4),
                "Recall": round(recall, 4),
                "F1": round(f1, 4),
            })

        # Display per-query evaluation table for the current Boolean mode
        df = pd.DataFrame(rows)
        print(f"\n=== {stage_label} | Boolean {mode} ===")
        print(df.to_string(index=False))

        # Compute unweighted Macro-averages across all queries so large queries do not dominate
        summary_rows.append({
            "Stage": stage_label,
            "Mode": f"Boolean {mode}",
            "Avg Retrieved": round(df["Retrieved"].mean(), 1),
            "Macro Precision": round(df["Precision"].mean(), 4),
            "Macro Recall": round(df["Recall"].mean(), 4),
            "Macro F1": round(df["F1"].mean(), 4),
        })

    # Print consolidated Macro summary comparing Boolean OR vs. Boolean AND
    print(f"\n--- {stage_label} Macro Summary ---")
    print(pd.DataFrame(summary_rows).to_string(index=False))