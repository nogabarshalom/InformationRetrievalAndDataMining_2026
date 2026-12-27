import json
import os
import re
import numpy as np
import spacy

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "G06-20261027")

DOCS_FILE = os.path.join(DATA_DIR, "all_docs_6.jsonl")
QUERIES_FILE = os.path.join(DATA_DIR, "queries_6.jsonl")
MESH_CACHE_FILE = os.path.join(BASE_DIR, "mesh_cache.json")
OUTPUT_DIR = os.path.join(BASE_DIR, "part_b_outputs")

nlp = spacy.load("en_core_sci_sm", disable=["parser"])


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_mesh_cache():
    if not os.path.exists(MESH_CACHE_FILE):
        return {}
    with open(MESH_CACHE_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {k.lower().strip(): [s.lower().strip() for s in v] for k, v in data.items()}


def clean_html_urls(text):
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    return text


def tokenize_with_mesh(texts, mesh_cache, batch_size=128):
    """
    מחזיר רשימת רשימות טוקנים (שומר כפילויות עבור TF/BM25) לכל טקסט,
    כולל למטיזציה והרחבת MeSH חד-מילית מהמטמון.
    """
    cleaned = [clean_html_urls(t) for t in texts]
    tokenized_docs = []

    for doc_obj in nlp.pipe(cleaned, batch_size=batch_size):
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
            syns = mesh_cache.get(ent_lemma, [])
            for syn in syns:
                if syn != ent_lemma and len(syn.split()) == 1:
                    tokens.append(syn)

        tokenized_docs.append(tokens)

    return tokenized_docs


def load_corpus_and_queries():
    """
    טוען את המסמכים (מאוחדים title + abstract, מנוקים מכפילות doc_id)
    ואת השאילתות (מאוחדות title + need + context לצמצום פער לקסיקלי).
    """
    raw_docs = load_jsonl(DOCS_FILE)
    raw_queries = load_jsonl(QUERIES_FILE)
    mesh_cache = load_mesh_cache()

    dedup_docs = []
    seen_ids = set()
    for i, d in enumerate(raw_docs):
        doc_id = str(d.get("doc_id", i)).strip()
        if doc_id in seen_ids:
            continue
        seen_ids.add(doc_id)
        combined_text = f"{d.get('title', '')} {d.get('abstract', '')}".strip()
        dedup_docs.append({"doc_id": doc_id, "text": combined_text})

    query_records = []
    for i, q in enumerate(raw_queries):
        qid = str(q.get("query_id", i)).strip()
        q_text = f"{q.get('title', '')} {q.get('need', '')} {q.get('context', '')}".strip()
        query_records.append({"query_id": qid, "text": q_text})

    doc_tokens = tokenize_with_mesh([d["text"] for d in dedup_docs], mesh_cache)
    query_tokens = tokenize_with_mesh([q["text"] for q in query_records], mesh_cache)

    # מילון אחיד V מכלל המסמכים בקורפוס (ממוין לדטרמיניסטיות)
    vocab = sorted({tok for doc in doc_tokens for tok in doc})
    vocab_to_idx = {term: idx for idx, term in enumerate(vocab)}

    return dedup_docs, doc_tokens, query_records, query_tokens, vocab, vocab_to_idx


def format_vec_line(vec, decimals=4):
    vals = []
    for x in vec:
        if isinstance(x, (int, np.integer)) or (isinstance(x, float) and float(x).is_integer()):
            vals.append(str(int(round(float(x)))))
        else:
            vals.append(f"{float(x):.{decimals}f}".rstrip("0").rstrip("."))
    return "[" + ",".join(vals) + "]"


def export_vector_artifacts(method_name, vocab, doc_matrix, query_matrix, sample_doc_indices=None):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. קובץ מילון בשורה אחת: [v1,v2,v3,...,vn]
    vocab_path = os.path.join(OUTPUT_DIR, f"vocab_{method_name}.txt")
    with open(vocab_path, "w", encoding="utf-8") as f:
        f.write("[" + ",".join(vocab) + "]\n")

    # 2. 10 וקטורי מסמכים שנבחרו שרירותית (דטרמיניסטי עם seed)
    rng = np.random.default_rng(42)
    if sample_doc_indices is None:
        sample_doc_indices = sorted(rng.choice(len(doc_matrix), size=min(10, len(doc_matrix)), replace=False).tolist())

    doc_vec_path = os.path.join(OUTPUT_DIR, f"doc_vectors_{method_name}.txt")
    with open(doc_vec_path, "w", encoding="utf-8") as f:
        for idx in sample_doc_indices:
            f.write(format_vec_line(doc_matrix[idx]) + "\n")

    # 3. וקטורי השאילתות
    query_vec_path = os.path.join(OUTPUT_DIR, f"query_vectors_{method_name}.txt")
    with open(query_vec_path, "w", encoding="utf-8") as f:
        for row in query_matrix:
            f.write(format_vec_line(row) + "\n")

    print(f"[{method_name}] Saved: {vocab_path}, {doc_vec_path}, {query_vec_path}")