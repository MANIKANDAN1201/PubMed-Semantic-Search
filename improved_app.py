from __future__ import annotations

import hashlib
from typing import Dict, List, Optional
import streamlit as st

import numpy as np
import pandas as pd

from embeddings import TextEmbedder
from pubmed_fetcher import PubMedArticle, fetch_pubmed_articles
from improved_vector_store import ImprovedVectorStore

st.set_page_config(page_title="PubMed Semantic Search (Improved)", layout="wide")

# Enhanced styles for better UI
st.markdown(
    """
    <style>
    .result-card {
        border: 1px solid #e6e6e6;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 16px;
        background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
        box-shadow: 0 4px 6px rgba(0,0,0,0.05), 0 1px 3px rgba(0,0,0,0.1);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .result-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(0,0,0,0.1);
    }
    .result-title { 
        font-size: 1.1rem; 
        font-weight: 700; 
        margin-bottom: 8px; 
        color: #1f2937;
    }
    .result-meta { 
        color: #6b7280; 
        font-size: 0.9rem; 
        margin-bottom: 10px; 
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .result-score { 
        color: #2563eb; 
        font-weight: 700; 
        font-size: 1.1rem;
    }
    .result-abstract { 
        color: #374151; 
        font-size: 0.95rem; 
        line-height: 1.6;
        margin-bottom: 12px;
    }
    .score-breakdown {
        background: #f3f4f6;
        padding: 8px 12px;
        border-radius: 6px;
        font-size: 0.85rem;
        color: #4b5563;
    }
    .metric-badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 6px;
    }
    .semantic-badge { background: #dbeafe; color: #1e40af; }
    .keyword-badge { background: #fef3c7; color: #92400e; }
    .rerank-badge { background: #dcfce7; color: #166534; }
    </style>
    """,
    unsafe_allow_html=True,
)

DEFAULT_MODELS: Dict[str, str] = {
    "PubMedBERT (microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract)": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract",
    "BioBERT (dmis-lab/biobert-base-cased-v1.1)": "dmis-lab/biobert-base-cased-v1.1",
}

SYNONYMS: Dict[str, List[str]] = {
    "heart": ["cardiac", "cardio", "myocardial"],
    "attack": ["infarction", "acute coronary syndrome"],
    "stroke": ["cerebrovascular accident", "brain attack"],
    "diabetes": ["hyperglycemia", "type 2 diabetes", "t2d", "diabetic"],
    "cancer": ["malignancy", "neoplasm", "tumor", "carcinoma"],
    "hypertension": ["high blood pressure", "htn"],
    "depression": ["major depressive disorder", "mdd", "clinical depression"],
    "alzheimer": ["dementia", "cognitive decline", "memory loss"],
}

def expand_query_simple(query: str, synonyms: Dict[str, List[str]]) -> str:
    """Enhanced query expansion with better synonym handling"""
    tokens = query.lower().split()
    expanded_terms: List[str] = []
    
    for t in tokens:
        key = t.strip('.,;:?!')
        syns = synonyms.get(key, [])
        if syns:
            # Use OR operator for synonyms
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
    st.title("🔬 PubMed Semantic Search (Enhanced)")
    st.caption("Advanced biomedical literature search with hybrid semantic + keyword search, persistence, and intelligent reranking.")

    with st.sidebar:
        st.subheader("⚙️ Advanced Settings")
        email = st.text_input("Entrez Email (recommended)", placeholder="your.email@domain.com")
        api_key = st.text_input("Entrez API Key (optional)", type="password")
        
        st.divider()
        
        st.subheader("🧠 AI Model Settings")
        model_label = st.selectbox("Embedding model", list(DEFAULT_MODELS.keys()))
        model_name = DEFAULT_MODELS[model_label]
        backend = st.selectbox("Embedding backend", ["Transformers (mean pooling)", "Sentence-Transformers (if compatible)"])
        
        st.divider()
        
        st.subheader("📊 Search Configuration")
        retmax = st.slider("PubMed articles to fetch", 20, 500, 100, step=20)
        top_k = st.slider("Top-N results to show", 5, 50, 15)
        
        st.divider()
        
        st.subheader("🔍 Search Enhancement")
        expand = st.checkbox("Expand query with synonyms", value=True, help="Use medical synonyms for better coverage")
        use_reranking = st.checkbox("Enable intelligent reranking", value=True, help="Boost recent, high-impact papers")
        
        # Advanced search weights
        semantic_weight = st.slider("Semantic search weight", 0.1, 0.9, 0.7, 0.1, help="Weight for semantic similarity")
        keyword_weight = st.slider("Keyword search weight", 0.1, 0.9, 0.3, 0.1, help="Weight for keyword matching")
        
        # Index type selection
        index_type = st.selectbox("FAISS Index Type", 
                                 ["ivf", "hnsw", "flat"], 
                                 help="IVF: balanced speed/accuracy, HNSW: best accuracy, Flat: exact search")
        
        st.divider()
        
        st.subheader("💾 Persistence")
        save_index = st.checkbox("Save index for reuse", value=True, help="Save embeddings to avoid recomputation")
        index_name = st.text_input("Index name", value="pubmed_index", help="Name for saved index")
        
        clear_cache = st.button("🗑️ Clear all cache", type="primary")
        if clear_cache:
            st.cache_data.clear()
            st.cache_resource.clear()
            st.success("Cache cleared successfully!")

    # Main search interface
    col1, col2 = st.columns([3, 1])
    with col1:
        query = st.text_input("🔍 Enter your medical query", 
                             placeholder="e.g., heart attack symptoms, diabetes complications, cancer immunotherapy")
    with col2:
        do_search = st.button("🚀 Search", type="primary", use_container_width=True)

    if do_search and query.strip():
        # Query expansion
        run_query = expand_query_simple(query, SYNONYMS) if expand else query
        if expand:
            st.info(f"🔍 **Expanded query:** {run_query}")

        # Ensure email is set
        email_effective = (email or "").strip() or "pubmed-semantic@example.com"

        # Fetch articles
        with st.spinner("📚 Fetching PubMed articles..."):
            try:
                articles = cached_fetch_pubmed(run_query, retmax, email_effective, api_key or None)
            except Exception as e:
                st.error(f"❌ PubMed request failed: {e}")
                return

        if not articles:
            st.warning("⚠️ No results from PubMed. Try a different query.")
            return

        st.success(f"✅ Retrieved {len(articles)} articles from PubMed")

        # Prepare texts and metadata
        texts: List[str] = []
        keep_indices: List[int] = []
        metadata: List[Dict] = []
        
        for idx, art in enumerate(articles):
            if isinstance(art.abstract, str) and art.abstract.strip():
                texts.append(art.abstract.strip())
                keep_indices.append(idx)
                metadata.append({
                    'title': art.title,
                    'abstract': art.abstract,
                    'pmid': art.pmid,
                    'url': art.url,
                    'journal': art.journal,
                    'year': art.year,
                    'authors': art.authors
                })

        if not texts:
            st.warning("⚠️ Fetched articles have no abstracts to embed.")
            return

        # Generate embeddings
        emb_key = _hash_key("embeddings", run_query, model_name, backend, str(retmax))
        with st.spinner("🧠 Generating embeddings..."):
            doc_embeddings = cached_embeddings(emb_key, texts, model_name, backend)

        # Build enhanced vector store
        with st.spinner("🔧 Building hybrid search index..."):
            vector_store = ImprovedVectorStore()
            vector_store.semantic_weight = semantic_weight
            vector_store.keyword_weight = keyword_weight
            vector_store.build_hybrid_index(texts, doc_embeddings, metadata, index_type)

        # Save index if requested
        if save_index:
            try:
                vector_store.save_index(index_name)
                st.success(f"💾 Index saved as '{index_name}'")
            except Exception as e:
                st.warning(f"⚠️ Failed to save index: {e}")

        # Perform hybrid search
        with st.spinner("🔍 Performing hybrid search..."):
            embedder = get_embedder(model_name, backend)
            query_embedding = embedder.encode([query], batch_size=1, normalize=True)
            
            scores, indices, result_metadata = vector_store.hybrid_search(
                query, query_embedding, top_k=top_k, use_reranking=use_reranking
            )

        # Display results with enhanced UI
        st.subheader(f"🎯 Top {len(scores)} Results")
        st.info(f"📊 Showing results from {len(texts)} embedded abstracts | Index type: {index_type.upper()}")

        # Show index statistics
        stats = vector_store.get_index_stats()
        with st.expander("📈 Index Statistics"):
            st.json(stats)

        for rank, (score, idx, meta) in enumerate(zip(scores, indices, result_metadata), start=1):
            if idx < 0 or idx >= len(keep_indices):
                continue
                
            global_idx = keep_indices[idx]
            art = articles[global_idx]

            title = art.title or "Untitled"
            abstract = art.abstract or ""
            abstract_snippet = abstract[:500] + ("…" if len(abstract) > 500 else "")
            url = art.url
            
            # Enhanced metadata display
            meta_parts: List[str] = []
            if art.journal:
                meta_parts.append(f"📰 {art.journal}")
            if art.year:
                meta_parts.append(f"📅 {art.year}")
            if art.authors and len(art.authors) > 0:
                authors_str = ', '.join(art.authors[:3])
                if len(art.authors) > 3:
                    authors_str += ' et al.'
                meta_parts.append(f"👥 {authors_str}")

            # Score breakdown
            semantic_score = getattr(meta, 'semantic_score', 0)
            keyword_score = getattr(meta, 'keyword_score', 0)
            
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-title">
                        <a href="{url}" target="_blank">{title}</a>
                    </div>
                    <div class="result-meta">
                        {' • '.join(meta_parts)}
                    </div>
                    <div class="result-abstract">{abstract_snippet}</div>
                    <div class="score-breakdown">
                        <span class="result-score">Final Score: {float(score):.4f}</span>
                        <br>
                        <span class="metric-badge semantic-badge">Semantic: {semantic_score:.3f}</span>
                        <span class="metric-badge keyword-badge">Keyword: {keyword_score:.3f}</span>
                        <span class="metric-badge rerank-badge">Reranked: {'Yes' if use_reranking else 'No'}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Enhanced CSV download
        if len(scores) > 0:
            selected = []
            for score, idx, meta in zip(scores, indices, result_metadata):
                if idx < 0 or idx >= len(keep_indices):
                    continue
                global_idx = keep_indices[idx]
                art = articles[global_idx]
                selected.append({
                    "rank": len(selected) + 1,
                    "pmid": art.pmid,
                    "title": art.title,
                    "journal": art.journal or "",
                    "year": art.year or "",
                    "url": art.url,
                    "final_score": float(score),
                    "semantic_score": getattr(meta, 'semantic_score', 0),
                    "keyword_score": getattr(meta, 'keyword_score', 0),
                    "abstract": art.abstract,
                })
            
            if selected:
                df = pd.DataFrame(selected)
                st.download_button(
                    label="📥 Download Results (CSV)",
                    data=df.to_csv(index=False).encode("utf-8"),
                    file_name=f"pubmed_enhanced_results_{query.replace(' ', '_')[:30]}.csv",
                    mime="text/csv",
                )

    else:
        st.info("💡 Enter a medical query and press Search to begin your research journey!")

if __name__ == "__main__":
    main()
