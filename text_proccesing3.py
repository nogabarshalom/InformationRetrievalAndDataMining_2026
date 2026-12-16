"""
Course: Information Retrieval and Data Mining (42001) - HIT
Assignment: Final Project - Part A, Task 2, Section 3
(Linguistic Normalization, Biomedical NER & MeSH Synonym Expansion)

Description:
    Loads the corpus, applies scispaCy lemmatization and biomedical NER,
    expands biomedical entities with MeSH synonyms using a persistent local
    cache (`mesh_cache.json`) for speed and determinism, prints Step 3
    corpus-level statistics, and saves per-document results to
    `step3_results.json` for immediate reuse in Section 4 (`histegem.py`).
"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import threading
import time
import pandas as pd
import requests
import spacy

DOCS_FILE = "G06-20261027/all_docs_6.jsonl"
MESH_CACHE_FILE = "mesh_cache.json"
STEP3_OUTPUT_FILE = "step3_results.json"

# Load scispaCy model with Lemmatizer and NER enabled for biomedical entities
nlp = spacy.load("en_core_sci_sm", disable=["parser"])

# Load documents from .jsonl file
with open(DOCS_FILE, "r", encoding="utf-8") as f:
    documents = [json.loads(line) for line in f if line.strip()]

_thread_local = threading.local()


def load_mesh_cache():
    """Loads cached MeSH synonyms from disk to ensure speed and determinism."""
    if os.path.exists(MESH_CACHE_FILE):
        with open(MESH_CACHE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {k: set(v) for k, v in data.items()}
    return {}


def save_mesh_cache(cache):
    """Saves MeSH synonym cache to disk in a deterministic sorted format."""
    with open(MESH_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(
            {k: sorted(v) for k, v in sorted(cache.items())},
            f,
            ensure_ascii=False,
        )


def get_session():
    """Returns a persistent per-thread HTTP session (Keep-Alive)."""
    if not hasattr(_thread_local, "session"):
        _thread_local.session = requests.Session()
    return _thread_local.session


def fetch_mesh_term(term):
    """
    Queries the NLM MeSH RDF API to retrieve standardized medical synonyms
    for a given biomedical entity.
    """
    synonyms = set()
    session = get_session()
    try:
        res = session.get(
            "https://id.nlm.nih.gov/mesh/lookup/descriptor",
            params={"label": term, "match": "exact"},
            timeout=2,
        ).json()
        if res:
            details = session.get(
                "https://id.nlm.nih.gov/mesh/lookup/details",
                params={"descriptor": res[0]["resource"]},
                timeout=2,
            ).json()
            for item in details.get("terms", []):
                syn = item["label"].lower().strip()
                if syn != term and len(syn.split()) == 1:
                    synonyms.add(syn)
    except Exception:
        pass
    return term, synonyms


def step3_linguistic_and_mesh(docs, field_name, mesh_cache, max_workers=25):
    """
    Performs text cleaning, lemmatization, biomedical NER, and MeSH synonym
    expansion on a specified document field, prints Step 3 lexical metrics,
    and returns per-document records to save for Step 4.
    """
    t0 = time.time()
    print(f"[{field_name}] Running scispaCy NLP...", flush=True)

    raw_texts = [str(doc.get(field_name, "")) for doc in docs]
    cleaned_texts = [
        re.sub(r"<[^>]+>|http\S+|www\.\S+", " ", text)
        for text in raw_texts
    ]

    # Step A: Process NLP locally first and collect all unique entities to query
    processed_docs = list(nlp.pipe(cleaned_texts, batch_size=128))
    unique_ents_to_query = set()

    for doc_obj in processed_docs:
        for ent in doc_obj.ents:
            ent_lemma = ent.lemma_.lower().strip()
            # Query only pure-alpha entities >2 chars not yet cached to avoid multi-word/symbol noise
            if (
                len(ent_lemma) > 2
                and ent_lemma.isalpha()
                and ent_lemma not in mesh_cache
            ):
                unique_ents_to_query.add(ent_lemma)

    total_new = len(unique_ents_to_query)
    print(
        f"[{field_name}] NLP done ({time.time() - t0:.1f}s). "
        f"New MeSH terms to fetch: {total_new} (cached: {len(mesh_cache)})",
        flush=True,
    )

    # Step B: Fetch missing MeSH synonyms in parallel and update cache on disk
    if total_new > 0:
        completed = 0
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(fetch_mesh_term, term)
                for term in sorted(unique_ents_to_query)
            ]
            for future in as_completed(futures):
                term, syns = future.result()
                mesh_cache[term] = syns
                completed += 1
                if completed % 250 == 0 or completed == total_new:
                    print(
                        f"[{field_name}] MeSH fetched: {completed}/{total_new}",
                        flush=True,
                    )
                # Checkpoint cache periodically to preserve progress if interrupted
                if completed % 500 == 0:
                    save_mesh_cache(mesh_cache)
        save_mesh_cache(mesh_cache)

    # Step C: Combine lemmatized tokens with cached MeSH synonyms
    total_corpus_counts = Counter()
    unique_counts_per_doc = []
    doc_records = []

    for idx, (doc, doc_obj, raw_text) in enumerate(
        zip(docs, processed_docs, raw_texts)
    ):
        base_tokens = []
        for token in doc_obj:
            if (
                not token.is_stop
                and not token.is_punct
                and not token.is_space
                and not token.like_url
                and not token.is_digit
            ):
                lemma = token.lemma_.lower().strip()
                if len(lemma) > 1 and any(c.isalpha() for c in lemma):
                    base_tokens.append(lemma)

        base_unique = set(base_tokens)
        tokens = list(base_tokens)
        mesh_added_map = {}

        for ent in doc_obj.ents:
            ent_lemma = ent.lemma_.lower().strip()
            if ent_lemma in mesh_cache and mesh_cache[ent_lemma]:
                syns = sorted(mesh_cache[ent_lemma])
                tokens.extend(syns)
                mesh_added_map[ent_lemma] = syns

        unique_tokens = sorted(set(tokens))
        total_corpus_counts.update(tokens)
        unique_counts_per_doc.append(len(unique_tokens))

        # Store pre/post-MeSH counts and raw text for histogram & tail analysis in Step 4
        doc_records.append({
            "doc_id": doc.get("doc_id", idx),
            "unique_before_mesh": len(base_unique),
            "unique_count": len(unique_tokens),
            "added_unique_by_mesh": len(unique_tokens) - len(base_unique),
            "total_tokens": len(tokens),
            "mesh_synonyms_added": mesh_added_map,
            "unique_tokens": unique_tokens,
            "raw_text": raw_text.strip(),
        })

    # Step D: Print Step 3 metrics
    total_unique = len(total_corpus_counts)
    avg_unique = (
        sum(unique_counts_per_doc) / len(unique_counts_per_doc)
        if unique_counts_per_doc
        else 0
    )
    most_common_20 = total_corpus_counts.most_common(20)
    # Reverse-slice the 20 rarest entries from the ascending tail of most_common()
    least_common_20 = total_corpus_counts.most_common()[:-21:-1]

    print(f"\n=== Step 3 (Linguistic + MeSH) Results for field: {field_name} ===")
    print(f"(a) Total unique words in corpus: {total_unique}")
    print(f"(b) Average unique words per document: {avg_unique:.2f}")

    print("\nTop 20 Most Common Words:")
    print(
        pd.DataFrame(most_common_20, columns=["Word", "Count"]).to_string(
            index=False
        )
    )

    print("\nTop 20 Least Common Words:")
    print(
        pd.DataFrame(least_common_20, columns=["Word", "Count"]).to_string(
            index=False
        )
    )
    print("-" * 50 + "\n")

    return doc_records


if __name__ == "__main__":
    mesh_cache = load_mesh_cache()

    results_to_save = {}
    for field in ["title", "abstract"]:
        results_to_save[field] = step3_linguistic_and_mesh(
            documents, field, mesh_cache, max_workers=25
        )

    with open(STEP3_OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results_to_save, f, ensure_ascii=False)

    print(f"Saved Step 3 processed results to {STEP3_OUTPUT_FILE}")