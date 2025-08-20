from __future__ import annotations

import hashlib
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

from embeddings import TextEmbedder
from pubmed_fetcher import PubMedArticle, fetch_pubmed_articles
from vector_store import build_faiss_ip_index, search_index


st.set_page_config(page_title="PubMed Semantic Search", layout="wide")

# Basic styles for card-like UI
st.markdown(
    """
    <style>
    .result-card {
        border: 1px solid #e6e6e6;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
        background: #ffffff;
        box-shadow: 0 1px 2px rgba(0,0,0,0.04);
    }
    .result-title { font-size: 1.05rem; font-weight: 600; margin-bottom: 6px; }
    .result-meta { color: #6b7280; font-size: 0.85rem; margin-bottom: 8px; }
    .result-score { color: #2563eb; font-weight: 600; }
    .result-abstract { color: #111827; font-size: 0.95rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


DEFAULT_MODELS: Dict[str, str] = {
    "PubMedBERT (microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract)": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract",
    "BioBERT (dmis-lab/biobert-base-cased-v1.1)": "dmis-lab/biobert-base-cased-v1.1",
}

SYNONYMS: Dict[str, List[str]] = {
    "heart": ["cardiac", "cardio"],
    "attack": ["infarction"],
    "myocardial": ["heart"],
    "stroke": ["cerebrovascular accident"],
    "diabetes": ["hyperglycemia", "type 2 diabetes", "t2d"],
    "cancer": ["malignancy", "neoplasm"],
    "hypertension": ["high blood pressure"],
}


def expand_query_simple(query: str, synonyms: Dict[str, List[str]]) -> str:
    tokens = query.split()
    expanded_terms: List[str] = []
    for t in tokens:
        key = t.lower().strip('.,;:')
        syns = synonyms.get(key, [])
        if syns:
            parts = [t] + syns
            expanded_terms.append("(" + " OR ".join(parts) + ")")
        else:
            expanded_terms.append(t)
    return " ".join(expanded_terms)


@st.cache_resource(show_spinner=False)
def get_embedder(model_name: str, backend: str) -> TextEmbedder:
    use_st = backend.lower().startswith("sentence")
    return TextEmbedder(model_name=model_name, use_sentence_transformers=use_st)


@st.cache_data(show_spinner=False)
def cached_fetch_pubmed(query: str, retmax: int, email: Optional[str], api_key: Optional[str]) -> List[PubMedArticle]:
    return fetch_pubmed_articles(query=query, retmax=retmax, email=email, api_key=api_key)


@st.cache_data(show_spinner=False)
def cached_embeddings(key: str, texts: List[str], model_name: str, backend: str) -> np.ndarray:
    embedder = get_embedder(model_name, backend)
    embs = embedder.encode(texts, batch_size=16, normalize=True)
    return embs


@st.cache_data(show_spinner=False)
def _hash_key(*parts: str) -> str:
    m = hashlib.sha256()
    for p in parts:
        m.update(p.encode("utf-8"))
    return m.hexdigest()


def main() -> None:
    st.title("PubMed Semantic Search")
    st.caption("Query PubMed and retrieve semantically relevant results using biomedical transformer embeddings and FAISS.")

    with st.sidebar:
        st.subheader("Settings")
        email = st.text_input("Entrez Email (recommended)")
        api_key = st.text_input("Entrez API Key (optional)", type="password")

        model_label = st.selectbox("Embedding model", list(DEFAULT_MODELS.keys()))
        model_name = DEFAULT_MODELS[model_label]
        backend = st.selectbox("Embedding backend", ["Transformers (mean pooling)", "Sentence-Transformers (if compatible)"])

        retmax = st.slider("Number of PubMed articles to fetch", 10, 200, 50, step=10)
        top_k = st.slider("Top-N results to show", 5, 50, 10)

        expand = st.checkbox("Expand query with synonyms", value=False)
        clear_cache = st.button("Clear cache")
        if clear_cache:
            st.cache_data.clear()
            st.cache_resource.clear()
            st.success("Cache cleared.")

    query = st.text_input("Enter your medical query", placeholder="e.g., heart attack symptoms")
    do_search = st.button("Search")

    if do_search and query.strip():
        run_query = expand_query_simple(query, SYNONYMS) if expand else query
        if expand:
            st.write(f"Expanded query: {run_query}")

        # Ensure Entrez has an email to avoid HTTP 400 from NCBI
        email_effective = (email or "").strip() or "pubmed-semantic@example.com"

        with st.spinner("Fetching PubMed articles..."):
            try:
                articles = cached_fetch_pubmed(run_query, retmax, email_effective, api_key or None)
            except Exception as e:
                st.error(f"PubMed request failed: {e}")
                return

        if not articles:
            st.warning("No results from PubMed. Try a different query.")
            return

        # Prepare texts and mapping
        texts: List[str] = []
        keep_indices: List[int] = []
        for idx, art in enumerate(articles):
            if isinstance(art.abstract, str) and art.abstract.strip():
                texts.append(art.abstract.strip())
                keep_indices.append(idx)
        if not texts:
            st.warning("Fetched articles have no abstracts to embed.")
            return

        emb_key = _hash_key("embeddings", run_query, model_name, backend, str(retmax))
        with st.spinner("Generating embeddings..."):
            doc_embeddings = cached_embeddings(emb_key, texts, model_name, backend)

        # Build FAISS index (cosine via inner product on normalized embeddings)
        index = build_faiss_ip_index(doc_embeddings)

        # Encode query
        embedder = get_embedder(model_name, backend)
        query_embedding = embedder.encode([query], batch_size=1, normalize=True)

        scores, indices = search_index(index, query_embedding, top_k=top_k)
        scores_row = scores[0]
        idx_row = indices[0]

        # Display results
        st.write(f"Showing top {min(top_k, len(idx_row))} results of {len(texts)} embedded abstracts.")

        for rank, (score, local_idx) in enumerate(zip(scores_row, idx_row), start=1):
            if local_idx < 0 or local_idx >= len(keep_indices):
                continue
            global_idx = keep_indices[local_idx]
            art = articles[global_idx]

            title = art.title or "Untitled"
            abstract = art.abstract or ""
            abstract_snippet = abstract[:600] + ("…" if len(abstract) > 600 else "")
            url = art.url
            meta_parts: List[str] = []
            if art.journal:
                meta_parts.append(art.journal)
            if art.year:
                meta_parts.append(str(art.year))
            if art.authors and len(art.authors) > 0:
                meta_parts.append(f"Authors: {', '.join(art.authors[:3])}{' et al.' if len(art.authors) > 3 else ''}")
            meta = " • ".join(meta_parts)

            st.markdown(
                f"""
                <div class=\"result-card\">
                    <div class=\"result-title\"><a href=\"{url}\" target=\"_blank\">{title}</a></div>
                    <div class=\"result-meta\">{meta}</div>
                    <div class=\"result-abstract\">{abstract_snippet}</div>
                    <div class=\"result-meta\">Similarity: <span class=\"result-score\">{float(score):.4f}</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Offer CSV download
        selected: List[Dict[str, str]] = []
        for score, local_idx in zip(scores_row, idx_row):
            if local_idx < 0 or local_idx >= len(keep_indices):
                continue
            global_idx = keep_indices[local_idx]
            art = articles[global_idx]
            selected.append(
                {
                    "pmid": art.pmid,
                    "title": art.title,
                    "journal": art.journal or "",
                    "year": art.year or "",
                    "url": art.url,
                    "score": float(score),
                    "abstract": art.abstract,
                }
            )
        if selected:
            df = pd.DataFrame(selected)
            st.download_button(
                label="Download results (CSV)",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="pubmed_semantic_results.csv",
                mime="text/csv",
            )

    else:
        st.info("Enter a query and press Search to begin.")


if __name__ == "__main__":
    main()
