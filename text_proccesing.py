"""
Course: Information Retrieval and Data Mining (42001) - HIT
Assignment: Final Project - Part A, Task 2, Section 1 (Raw Text Tokenization)

Description:
    This script performs initial, uncleaned word tokenization and statistical
    corpus analysis on biomedical research documents (separately for 'title'
    and 'abstract' fields). Using the biomedical scispaCy NLP pipeline
    ('en_core_sci_sm'), it extracts raw tokens with case-folding (lowercasing)
    while retaining punctuation and stop-words to establish a baseline metric.

Metrics Computed:
    (a) Total number of unique tokens across the entire corpus.
    (b) Average number of unique tokens per document.
    (c) Top 20 most frequent and top 20 least frequent (rarest) tokens.
"""

from collections import Counter
import json
import spacy
import pandas as pd
from tabulate import tabulate


# Initialize the biomedical scispaCy model; disable heavy linguistic components
# (NER, parser, lemmatizer) to optimize execution speed for raw tokenization.
nlp = spacy.load("en_core_sci_sm", disable=["ner", "parser", "lemmatizer"])

# Load documents from file (adjust path and format according to your dataset, e.g., JSON or CSV)
with open("G06-20261027/all_docs_6.jsonl", "r", encoding="utf-8") as f:
    documents = [json.loads(line) for line in f if line.strip()]


def analyze_field(docs, field_name):
    """
        Tokenizes a specified text field across all documents in the corpus and computes
        baseline lexical statistics prior to text preprocessing.

        Args:
            docs (list[dict]): A collection of document records, where each dictionary
                contains textual fields such as 'title' and 'abstract'.
            field_name (str): The dictionary key identifying the target text field
                to extract and analyze.

        Returns:
            None: Outputs the computed corpus statistics (total unique tokens, mean
                unique tokens per document, top 20 most frequent tokens, and top 20
                rarest tokens) directly to standard output.
        """
    # Track corpus-wide token frequencies and per-document vocabulary sizes
    total_corpus_counts = Counter()
    unique_counts_per_doc = []

    # Extract raw text strings for the target field across all documents
    texts = [str(doc.get(field_name, "")) for doc in docs]

    # Process texts in batches via nlp.pipe for efficient multi-document tokenization
    for doc_obj in nlp.pipe(texts):
        # Basic tokenization without cleaning (lowercase applied for uniform counting)
        tokens = [token.text.lower() for token in doc_obj if not token.is_space]

        # Update global term frequency distribution and record document-level unique count
        total_corpus_counts.update(tokens)
        unique_counts_per_doc.append(len(set(tokens)))

    # Compute corpus-level lexical metrics:
    # (a) Total vocabulary size |V|
    total_unique_words = len(total_corpus_counts)
    # (b) Mean unique tokens per document
    avg_unique_per_doc = (
        sum(unique_counts_per_doc) / len(unique_counts_per_doc)
        if unique_counts_per_doc
        else 0
    )
    # (c) Head (top 20) and tail (bottom 20) of the frequency distribution
    most_common_20 = total_corpus_counts.most_common(20)
    least_common_20 = total_corpus_counts.most_common()[:-21:-1]

    print(f"=== Results for field: {field_name} ===")
    print(f"(a) Total unique words in corpus: {total_unique_words}")
    print(f"(b) Average unique words per document: {avg_unique_per_doc:.2f}\n")

    print("Top 20 Most Common Words:")
    df_most = pd.DataFrame(most_common_20, columns=["Word", "Count"])
    print(tabulate(df_most, headers="keys", tablefmt="github", showindex=False))

    print("\nTop 20 Least Common Words:")
    df_least = pd.DataFrame(least_common_20, columns=["Word", "Count"])
    print(tabulate(df_least, headers="keys", tablefmt="github", showindex=False))
    print("\n" + "=" * 45 + "\n")



analyze_field(documents, "title")
analyze_field(documents, "abstract")