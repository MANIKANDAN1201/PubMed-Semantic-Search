#!/usr/bin/env python3
"""
Test the app logic without Streamlit to verify everything works
"""

from pubmed_fetcher import fetch_pubmed_articles
from embeddings import TextEmbedder
from vector_store import build_faiss_ip_index, search_index
import numpy as np

def test_app_logic():
    """Test the main app logic without Streamlit"""
    print("=== Testing App Logic ===")
    
    # Test query
    query = "heart attack symptoms"
    print(f"Query: {query}")
    
    # Step 1: Fetch articles
    print("\n1. Fetching PubMed articles...")
    articles = fetch_pubmed_articles(query, retmax=20, email="test@example.com")
    
    if not articles:
        print("✗ No articles retrieved")
        return False
    
    print(f"✓ Retrieved {len(articles)} articles")
    
    # Step 2: Extract abstracts
    print("\n2. Extracting abstracts...")
    texts = [art.abstract for art in articles if art.abstract.strip()]
    
    if not texts:
        print("✗ No abstracts available")
        return False
    
    print(f"✓ Extracted {len(texts)} abstracts")
    print(f"Sample abstract: {texts[0][:100]}...")
    
    # Step 3: Generate embeddings
    print("\n3. Generating embeddings...")
    embedder = TextEmbedder(
        model_name="microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract",
        use_sentence_transformers=False,
        max_length=256  # Smaller for testing
    )
    
    doc_embeddings = embedder.encode(texts, batch_size=4, normalize=True)
    print(f"✓ Generated embeddings: {doc_embeddings.shape}")
    
    # Step 4: Build FAISS index
    print("\n4. Building FAISS index...")
    index = build_faiss_ip_index(doc_embeddings)
    print(f"✓ Index built with {index.ntotal} vectors")
    
    # Step 5: Search
    print("\n5. Performing semantic search...")
    query_embedding = embedder.encode([query], batch_size=1, normalize=True)
    scores, indices = search_index(index, query_embedding, top_k=5)
    
    print(f"✓ Search completed")
    print(f"Top 5 results:")
    
    for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
        if idx < len(articles):
            title = articles[idx].title[:80]
            print(f"  {i+1}. Score: {score:.4f} | {title}...")
    
    print("\n✓ All tests passed! The app logic is working correctly.")
    return True

if __name__ == "__main__":
    test_app_logic()
