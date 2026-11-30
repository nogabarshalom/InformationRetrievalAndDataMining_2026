from collections import Counter
import json
import re
import requests
import spacy

# Load scispaCy model with Lemmatizer and NER enabled for biomedical entities
nlp = spacy.load("en_core_sci_sm", disable=["parser"])

# Load documents from .jsonl file
with open("G06-20261027/all_docs_6.jsonl", "r", encoding="utf-8") as f:
    documents = [json.loads(line) for line in f if line.strip()]

# Cache for MeSH API queries to keep execution fast and avoid duplicate requests
mesh_cache = {}


def get_mesh_synonyms(term):
    if term in mesh_cache:
        return mesh_cache[term]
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
    mesh_cache[term] = synonyms
    return synonyms


def step3_linguistic_and_mesh(docs, field_name):
    total_corpus_counts = Counter()
    unique_counts_per_doc = []

    texts = [
        re.sub(r"<[^>]+>|http\S+|www\.\S+", " ", str(doc.get(field_name, "")))
        for doc in docs
    ]

    for doc_obj in nlp.pipe(texts):
        tokens = []
        # 1. Linguistic Normalization: Lemmatization on cleaned tokens
        for token in doc_obj:
            if (
                not token.is_stop
                and not token.is_punct
                and not token.is_space
                and not token.is_digit
            ):
                lemma = token.lemma_.lower().strip()
                if len(lemma) > 1 and any(c.isalpha() for c in lemma):
                    tokens.append(lemma)

        # 2. Semantic Expansion (Synonymization): Expand biomedical entities via MeSH API
        for ent in doc_obj.ents:
            ent_text = ent.text.lower().strip()
            if len(ent_text) > 2:
                tokens.extend(get_mesh_synonyms(ent_text))

        total_corpus_counts.update(tokens)
        unique_counts_per_doc.append(len(set(tokens)))

    # Calculate required metrics (a, b, c)
    total_unique = len(total_corpus_counts)
    avg_unique = (
        sum(unique_counts_per_doc) / len(unique_counts_per_doc)
        if unique_counts_per_doc
        else 0
    )

    print(f"=== Step 3 (Linguistic + MeSH) Results for field: {field_name} ===")
    print(f"(a) Total unique words in corpus: {total_unique}")
    print(f"(b) Average unique words per document: {avg_unique:.2f}")
    print(f"(c) Top 20 most frequent words: {total_corpus_counts.most_common(20)}")
    print(
        f"(c) Top 20 rarest words: {total_corpus_counts.most_common()[:-21:-1]}\n"
    )


# Run step 3 analysis separately for 'title' and 'abstract'
step3_linguistic_and_mesh(documents, "title")
step3_linguistic_and_mesh(documents, "abstract")