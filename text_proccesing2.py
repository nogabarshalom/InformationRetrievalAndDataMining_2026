from collections import Counter
import json
import re
import warnings
import pandas as pd
import spacy

warnings.filterwarnings("ignore", category=FutureWarning)

# Load scispaCy model (disable linguistic/heavy modules for step 2 cleaning only)
nlp = spacy.load("en_core_sci_sm", disable=["ner", "parser", "lemmatizer"])

# Load documents from .jsonl file
with open("G06-20261027/all_docs_6.jsonl", "r", encoding="utf-8") as f:
    documents = [json.loads(line) for line in f if line.strip()]


def clean_text_basic(text):
    # Remove HTML tags and URLs as shown in the lecture preprocessing pipeline
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    return text


def step2_clean_and_analyze(docs, field_name):
    total_corpus_counts = Counter()
    unique_counts_per_doc = []

    # Pre-clean URLs and HTML tags, then run batch tokenization
    cleaned_texts = [
        clean_text_basic(str(doc.get(field_name, ""))) for doc in docs
    ]

    for doc_obj in nlp.pipe(cleaned_texts):
        tokens = []
        for token in doc_obj:
            # Remove stop-words, punctuation, whitespace, URLs, and pure numbers
            if (
                not token.is_stop
                and not token.is_punct
                and not token.is_space
                and not token.like_url
                and not token.is_digit
            ):
                # Lowercasing (no stemming/lemmatization yet - reserved for step 3)
                word = token.text.lower().strip()

                # Keep valid words containing at least one alphabetic character
                if len(word) > 1 and any(c.isalpha() for c in word):
                    tokens.append(word)

        total_corpus_counts.update(tokens)
        unique_counts_per_doc.append(len(set(tokens)))

    # Calculate required metrics (a, b, c)
    total_unique_words = len(total_corpus_counts)
    avg_unique_per_doc = (
        sum(unique_counts_per_doc) / len(unique_counts_per_doc)
        if unique_counts_per_doc
        else 0
    )
    most_common_20 = total_corpus_counts.most_common(20)
    least_common_20 = total_corpus_counts.most_common()[:-21:-1]

    print(f"=== Step 2 (Cleaned) Results for field: {field_name} ===")
    print(f"(a) Total unique words in corpus: {total_unique_words}")
    print(f"(b) Average unique words per document: {avg_unique_per_doc:.2f}")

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


# Run step 2 analysis separately for 'title' and 'abstract'
step2_clean_and_analyze(documents, "title")
step2_clean_and_analyze(documents, "abstract")
