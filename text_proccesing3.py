from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import re
import pandas as pd
import requests
import spacy

# Load scispaCy model with Lemmatizer and NER enabled for biomedical entities
nlp = spacy.load("en_core_sci_sm", disable=["parser"])

# Load documents from .jsonl file
with open("G06-20261027/all_docs_6.jsonl", "r", encoding="utf-8") as f:
    documents = [json.loads(line) for line in f if line.strip()]

# Cache for MeSH API queries to keep execution fast and avoid duplicate requests
mesh_cache = {}


def fetch_mesh_term(term):

    """
        Queries the NLM MeSH RDF API to retrieve standardized medical synonyms
        for a given biomedical entity.
        """
    synonyms = set()
    try:
        # Query NLM MeSH RDF API for exact descriptor matches
        url = f"https://id.nlm.nih.gov/mesh/lookup/descriptor?label={term}&match=exact"
        res = requests.get(url, timeout=3).json()
        if res:
            # Fetch alternate terms/synonyms for the matched MeSH descriptor
            details_url = f"https://id.nlm.nih.gov/mesh/lookup/details?descriptor={res[0]['resource']}"
            details = requests.get(details_url, timeout=3).json()
            for item in details.get("terms", []):
                syn = item["label"].lower().strip()
                if syn != term and len(syn.split()) == 1:
                    synonyms.add(syn)
    except Exception:
        pass

    return term, synonyms


def step3_linguistic_and_mesh(docs, field_name):
    """
        Performs text cleaning, lemmatization, biomedical NER, and MeSH synonym expansion
        on a specified document field, then prints lexical frequency metrics.
        """
    total_corpus_counts = Counter()
    unique_counts_per_doc = []

    # Strip HTML tags and URLs prior to NLP pipeline processing
    cleaned_texts = [
        re.sub(r"<[^>]+>|http\S+|www\.\S+", " ", str(doc.get(field_name, "")))
        for doc in docs
    ]

    # Step A: Process NLP locally first and collect all unique entities to query
    processed_docs = list(nlp.pipe(cleaned_texts, batch_size=64))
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

    # Step B: Fetch MeSH synonyms in parallel (20 concurrent workers)
    if unique_ents_to_query:
        with ThreadPoolExecutor(max_workers=20) as executor:
            for term, syns in executor.map(
                    fetch_mesh_term, unique_ents_to_query
            ):
                mesh_cache[term] = syns

    # Step C: Combine lemmatized tokens with cached MeSH synonyms
    for doc_obj in processed_docs:
        tokens = []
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
                    tokens.append(lemma)

        for ent in doc_obj.ents:
            ent_lemma = ent.lemma_.lower().strip()
            if ent_lemma in mesh_cache:
                tokens.extend(mesh_cache[ent_lemma])

        total_corpus_counts.update(tokens)
        unique_counts_per_doc.append(len(set(tokens)))

    total_unique = len(total_corpus_counts)
    avg_unique = (
        sum(unique_counts_per_doc) / len(unique_counts_per_doc)
        if unique_counts_per_doc
        else 0
    )
    most_common_20 = total_corpus_counts.most_common(20)
    least_common_20 = total_corpus_counts.most_common()[:-21:-1]

    print(f"=== Step 3 (Linguistic + MeSH) Results for field: {field_name} ===")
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


# Execute Step 3 analysis independently for 'title' and 'abstract'
step3_linguistic_and_mesh(documents, "title")
step3_linguistic_and_mesh(documents, "abstract")
