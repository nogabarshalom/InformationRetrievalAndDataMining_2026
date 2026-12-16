"""
Course: Information Retrieval and Data Mining (42001) - HIT
Assignment: Final Project - Part A, Iteration 1 Evaluation (`eval_step1.py`)

Description:
    Evaluates raw baseline tokenization (Step 1) against GOLD (`qrel_6.jsonl`)
    to diagnose initial syntactic noise prior to designing Step 2 cleaning.
"""

import spacy
from boolean_eval_utils import load_evaluation_data, run_boolean_benchmark

# Initialize scispaCy tokenizer only (disable NER, parser, and lemmatizer) to match Step 1 rules
nlp_basic = spacy.load("en_core_sci_sm", disable=["ner", "parser", "lemmatizer"])


def step1_query(q_text):
    """
    Tokenizes a raw query title using baseline Step 1 rules (lowercasing only,
    retaining punctuation and stop-words) for Boolean OR and AND evaluation.

    Args:
        q_text (str): Raw query title string.

    Returns:
        tuple[set[str], list[set[str]]]: A tuple containing:
            - terms: Flat set of lowercased tokens (for Boolean OR).
            - concept_groups: List of singleton token sets (for strict Boolean AND).
    """
    terms = {token.text.lower() for token in nlp_basic(q_text) if not token.is_space}
    return terms, [{t} for t in terms]


if __name__ == "__main__":
    # Load raw corpus documents, queries, and GOLD relevance judgments
    documents, queries, qrels = load_evaluation_data()

    # Combine 'title' and 'abstract' per document and normalize doc_id keys (deduplicating 7705100)
    doc_ids = [str(doc.get("doc_id", i)).strip() for i, doc in enumerate(documents)]
    raw_texts = [f"{doc.get('title', '')} {doc.get('abstract', '')}" for doc in documents]

    # Build the Step 1 baseline document index via batch tokenization
    doc_index = {
        did: {tok.text.lower() for tok in doc_obj if not tok.is_space}
        for did, doc_obj in zip(doc_ids, nlp_basic.pipe(raw_texts, batch_size=128))
    }

    # Execute Boolean OR and Boolean AND benchmarking against GOLD
    run_boolean_benchmark("Iteration 1: Step 1 (Raw)", doc_index, queries, qrels, step1_query)