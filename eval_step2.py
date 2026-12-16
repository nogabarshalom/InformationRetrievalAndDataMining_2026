"""
Course: Information Retrieval and Data Mining (42001) - HIT
Assignment: Final Project - Part A, Iteration 2 Evaluation (`eval_step2.py`)

Description:
    Evaluates cleaned tokens (Step 2: HTML/URL, stop-word, punctuation, and
    pure-digit removal) against GOLD (`qrel_6.jsonl`) to verify noise reduction
    and identify remaining morphological/synonym gaps leading to Step 3.
"""

import spacy
from boolean_eval_utils import clean_html_urls, load_evaluation_data, run_boolean_benchmark

# Initialize scispaCy tokenizer only (disable NER, parser, and lemmatizer) to match Step 2 rules
nlp_basic = spacy.load("en_core_sci_sm", disable=["ner", "parser", "lemmatizer"])


def extract_clean_tokens(doc_obj):
    """
    Extracts cleaned, lowercased unlemmatized tokens from a tokenized spaCy Doc
    using the Step 2 lexical filtering criteria.

    Args:
        doc_obj (spacy.tokens.Doc): Tokenized document or query produced by `nlp_basic`.

    Returns:
        set[str]: Set of valid tokens longer than one character containing at
            least one alphabetic character.
    """
    tokens = set()
    for token in doc_obj:
        # Exclude stop-words, punctuation, whitespace, URLs, and purely numeric tokens
        if (
            not token.is_stop
            and not token.is_punct
            and not token.is_space
            and not token.like_url
            and not token.is_digit
        ):
            word = token.text.lower().strip()
            # Keep alphanumeric domain terms (e.g., p21, 1q25.3) while dropping pure numbers/single chars
            if len(word) > 1 and any(c.isalpha() for c in word):
                tokens.add(word)
    return tokens


def step2_query(q_text):
    """
    Applies Step 2 cleaning and tokenization to a query title for Boolean
    OR and Boolean AND benchmarking.

    Args:
        q_text (str): Raw query title string.

    Returns:
        tuple[set[str], list[set[str]]]: A tuple containing:
            - terms: Set of cleaned query tokens (for Boolean OR).
            - concept_groups: List of singleton token sets (for strict Boolean AND).
    """
    terms = extract_clean_tokens(nlp_basic(clean_html_urls(q_text)))
    return terms, [{t} for t in terms]


if __name__ == "__main__":
    # Load corpus documents, queries, and GOLD relevance judgments
    documents, queries, qrels = load_evaluation_data()

    # Normalize doc_id keys and concatenate title + abstract after HTML/URL removal
    doc_ids = [str(doc.get("doc_id", i)).strip() for i, doc in enumerate(documents)]
    cleaned_texts = [
        clean_html_urls(f"{doc.get('title', '')} {doc.get('abstract', '')}")
        for doc in documents
    ]

    # Build the Step 2 cleaned document index via batch processing
    doc_index = {
        did: extract_clean_tokens(doc_obj)
        for did, doc_obj in zip(doc_ids, nlp_basic.pipe(cleaned_texts, batch_size=128))
    }

    # Run Iteration 2 Boolean evaluation against GOLD
    run_boolean_benchmark("Iteration 2: Step 2 (Cleaned)", doc_index, queries, qrels, step2_query)