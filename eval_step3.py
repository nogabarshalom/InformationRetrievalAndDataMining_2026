"""
Course: Information Retrieval and Data Mining (42001) - HIT
Assignment: Final Project - Part A, Iteration 3 Evaluation (`eval_step3.py`)

Description:
    Evaluates lemmatized and MeSH-enriched representations (Step 3) against GOLD
    (`qrel_6.jsonl`), reusing `step3_results.json` and `mesh_cache.json`.
"""

import json
import os
import spacy
from boolean_eval_utils import (
    MESH_CACHE_FILE,
    STEP3_OUTPUT_FILE,
    clean_html_urls,
    load_evaluation_data,
    run_boolean_benchmark,
)

# Load scispaCy model with lemmatizer and NER enabled (parser disabled for speed)
nlp_full = spacy.load("en_core_sci_sm", disable=["parser"])

# Load cached MeSH synonyms from disk so evaluation is fast and deterministic
mesh_cache = {}
if os.path.exists(MESH_CACHE_FILE):
    with open(MESH_CACHE_FILE, "r", encoding="utf-8") as f:
        mesh_cache = {k: set(v) for k, v in json.load(f).items()}


def step3_query(q_text):
    """
    Normalizes a query title into base lemmas and builds both a flat synonym-expanded
    term set (for Boolean OR) and concept-level disjunctive groups (for Boolean AND).

    Args:
        q_text (str): Raw query title string.

    Returns:
        tuple[set[str], list[set[str]]]: A tuple containing:
            - flat_terms: Combined set of base lemmas and MeSH synonyms for OR matching.
            - concept_groups: List of `{lemma} | syns` sets so each query concept
              can match either its base lemma or a synonym under conjunctive AND.
    """
    doc_obj = nlp_full(clean_html_urls(q_text))
    base_lemmas = []
    for token in doc_obj:
        # Filter out syntactic noise and pure numbers, matching Step 2/3 token rules
        if (
            not token.is_stop
            and not token.is_punct
            and not token.is_space
            and not token.like_url
            and not token.is_digit
        ):
            lemma = token.lemma_.lower().strip()
            if len(lemma) > 1 and any(c.isalpha() for c in lemma):
                if lemma not in base_lemmas:
                    base_lemmas.append(lemma)

    # Build concept groups ({lemma} | syns) and collect flat expansion terms
    concept_groups = []
    flat_terms = set(base_lemmas)
    for lemma in base_lemmas:
        syns = set(mesh_cache.get(lemma, []))
        concept_groups.append({lemma} | syns)
        flat_terms.update(syns)

    # Also include MeSH synonyms for NER-detected entities in the query
    for ent in doc_obj.ents:
        ent_lemma = ent.lemma_.lower().strip()
        if ent_lemma in mesh_cache and mesh_cache[ent_lemma]:
            flat_terms.update(mesh_cache[ent_lemma])

    return flat_terms, concept_groups


if __name__ == "__main__":
    # Load raw corpus documents, queries, and GOLD relevance judgments
    documents, queries, qrels = load_evaluation_data()

    # Initialize a per-doc_id set (deduplicating repeated doc_ids such as 7705100)
    doc_index = {str(doc.get("doc_id", i)).strip(): set() for i, doc in enumerate(documents)}

    # Reuse precomputed Step 3 token sets from `step3_results.json` across title and abstract
    with open(STEP3_OUTPUT_FILE, "r", encoding="utf-8") as f:
        saved = json.load(f)
    for field in ["title", "abstract"]:
        for rec in saved[field]:
            did = str(rec["doc_id"]).strip()
            if did in doc_index:
                doc_index[did].update(rec["unique_tokens"])

    # Run Iteration 3 Boolean OR and Boolean AND evaluation against GOLD
    run_boolean_benchmark(
        "Iteration 3: Step 3 (Linguistic + MeSH)", doc_index, queries, qrels, step3_query
    )