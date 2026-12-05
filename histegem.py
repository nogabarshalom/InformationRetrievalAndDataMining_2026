"""
Course: Information Retrieval and Data Mining (42001) - HIT
Assignment: Final Project - Part A, Task 2, Section 4 (Histograms & Tail Analysis)

Description:
    Imports the corpus and scispaCy model from Step 3 (`text_proccesing3`),
    runs the Step 3 normalization + MeSH synonym expansion pipeline using fast
    Keep-Alive sessions and a persistent disk cache (`mesh_cache.json`),
    plots exact per-n histograms (number of documents with exactly n unique words),
    and inspects the lower and upper tails including MeSH synonyms added.
"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import threading
import time
import matplotlib.pyplot as plt
import pandas as pd
import requests

# Import corpus and scispaCy model from Step 3
from text_proccesing3 import documents, nlp

MESH_CACHE_FILE = "mesh_cache.json"
_thread_local = threading.local()


def load_mesh_cache():
    if os.path.exists(MESH_CACHE_FILE):
        with open(MESH_CACHE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {k: set(v) for k, v in data.items()}
    return {}


def save_mesh_cache(cache):
    with open(MESH_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(
            {k: sorted(v) for k, v in cache.items()},
            f,
            ensure_ascii=False,
        )


def get_session():
    if not hasattr(_thread_local, "session"):
        _thread_local.session = requests.Session()
    return _thread_local.session


def fetch_mesh_term_fast(term):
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


def extract_doc_tokens_from_step3(docs, field_name, mesh_cache, max_workers=25):
    t0 = time.time()
    print(f"[{field_name}] Running scispaCy NLP...", flush=True)
    raw_texts = [str(doc.get(field_name, "")) for doc in docs]
    cleaned_texts = [
        re.sub(r"<[^>]+>|http\S+|www\.\S+", " ", text)
        for text in raw_texts
    ]

    # Step A: Local scispaCy processing
    processed_docs = list(nlp.pipe(cleaned_texts, batch_size=128))
    unique_ents_to_query = set()

    for doc_obj in processed_docs:
        for ent in doc_obj.ents:
            ent_lemma = ent.lemma_.lower().strip()
            if (
                len(ent_lemma) > 2
                and ent_lemma.isalpha()
                and ent_lemma not in mesh_cache
            ):
                unique_ents_to_query.add(ent_lemma)

    total_new = len(unique_ents_to_query)
    print(
        f"[{field_name}] NLP done ({time.time() - t0:.1f}s). "
        f"New MeSH terms to fetch: {total_new} (already cached: {len(mesh_cache)})",
        flush=True,
    )

    # Step B: Fast parallel MeSH lookup with Keep-Alive sessions + incremental save
    if total_new > 0:
        t_mesh = time.time()
        completed = 0
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(fetch_mesh_term_fast, term)
                for term in sorted(unique_ents_to_query)
            ]
            for future in as_completed(futures):
                term, syns = future.result()
                mesh_cache[term] = syns
                completed += 1
                if completed % 250 == 0 or completed == total_new:
                    elapsed = time.time() - t_mesh
                    rate = completed / elapsed if elapsed > 0 else 0
                    print(
                        f"[{field_name}] MeSH: {completed}/{total_new} "
                        f"({elapsed:.1f}s | {rate:.1f} terms/s)",
                        flush=True,
                    )
                if completed % 500 == 0:
                    save_mesh_cache(mesh_cache)
        save_mesh_cache(mesh_cache)
        print(f"[{field_name}] Saved cache to {MESH_CACHE_FILE}", flush=True)

    # Step C: Per-document tokens, MeSH synonym tracking & unique counts
    rows = []
    corpus_counts = Counter()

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
        corpus_counts.update(tokens)

        rows.append({
            "doc_id": doc.get("doc_id", idx),
            "unique_before_mesh": len(base_unique),
            "unique_count": len(unique_tokens),
            "added_unique_by_mesh": len(unique_tokens) - len(base_unique),
            "total_tokens": len(tokens),
            "mesh_synonyms_added": mesh_added_map,
            "unique_tokens": unique_tokens,
            "raw_text": raw_text.strip(),
        })

    print(f"[{field_name}] Finished in {time.time() - t0:.1f}s\n", flush=True)
    return pd.DataFrame(rows), corpus_counts


def _print_tail_rows(sub_df, field_name, section_title):
    print(f"=== [{field_name}] {section_title} ===")
    text_limit = 600 if field_name == "abstract" else 300
    for _, row in sub_df.iterrows():
        print(
            f"doc_id={row['doc_id']} | unique={row['unique_count']} "
            f"(before MeSH={row['unique_before_mesh']}, +{row['added_unique_by_mesh']} from MeSH) | "
            f"total={row['total_tokens']}"
        )
        mesh_items = list(row["mesh_synonyms_added"].items())[:12]
        if mesh_items:
            mesh_str = "; ".join(f"{k} -> {v}" for k, v in mesh_items)
            extra = len(row["mesh_synonyms_added"]) - len(mesh_items)
            suffix = f" (+{extra} more terms)" if extra > 0 else ""
            print(f"  MeSH synonyms added: {mesh_str}{suffix}")
        else:
            print("  MeSH synonyms added: None")

        text_preview = row["raw_text"][:text_limit]
        if len(row["raw_text"]) > text_limit:
            text_preview += "..."
        print(f"  tokens (first 30): {row['unique_tokens'][:30]}")
        print(f"  text: {text_preview}\n")


def plot_histogram_and_tails(df, field_name, tail_n=5):
    output_img = f"histogram_{field_name}_step3.png"
    max_val = int(df["unique_count"].max()) if not df.empty else 0

    plt.figure(figsize=(11, 5))
    plt.hist(
        df["unique_count"],
        bins=range(0, max_val + 2),
        align="left",
        edgecolor="black" if field_name == "title" else "none",
    )
    plt.title(f"Histogram of Unique Words per Document ({field_name} - Step 3)")
    plt.xlabel("Number of Unique Words in Document (n)")
    plt.ylabel("Number of Documents")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_img, dpi=300)
    plt.close()

    zero_docs = int((df["unique_count"] == 0).sum())
    print(
        f"[{field_name}] Saved {output_img} | "
        f"min={df['unique_count'].min()}, median={df['unique_count'].median():.1f}, "
        f"mean={df['unique_count'].mean():.2f}, max={max_val}, zero_docs={zero_docs}\n",
        flush=True,
    )

    sorted_df = df.sort_values(by="unique_count", ascending=True)

    # 1. Absolute lowest documents (including empty ones if present)
    _print_tail_rows(
        sorted_df.head(tail_n),
        field_name,
        f"Lowest {tail_n} documents (Fewest unique words)",
    )

    # 2. If there are empty documents, also inspect the shortest non-empty documents
    if zero_docs > 0:
        non_empty_sorted = sorted_df[sorted_df["unique_count"] > 0]
        _print_tail_rows(
            non_empty_sorted.head(tail_n),
            field_name,
            f"Lowest {tail_n} NON-EMPTY documents (n > 0)",
        )

    # 3. Highest documents (most unique words)
    _print_tail_rows(
        sorted_df.tail(tail_n).iloc[::-1],
        field_name,
        f"Highest {tail_n} documents (Most unique words)",
    )


if __name__ == "__main__":
    mesh_cache = load_mesh_cache()
    for field in ["title", "abstract"]:
        df_field, _ = extract_doc_tokens_from_step3(
            documents, field, mesh_cache, max_workers=25
        )
        plot_histogram_and_tails(df_field, field, tail_n=5)

        if field == "abstract":
            low_abstract = df_field[df_field["unique_count"] <= 10]
            print(f"Abstract docs with <= 10 unique words: {len(low_abstract)}")
            print(low_abstract["unique_count"].value_counts().sort_index())
            print()