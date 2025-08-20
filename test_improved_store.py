#!/usr/bin/env python3
"""
Test script for the improved vector store with hybrid search
"""

from pubmed_fetcher import fetch_pubmed_articles
from embeddings import TextEmbedder
from improved_vector_store import ImprovedVectorStore
import numpy as np

def test_improved_vector_store():
    """Test the improved vector store with real PubMed data"""
    print("=== Testing Improved Vector Store ===")
    
    # Fetch some articles
    print("1. Fetching PubMed articles...")
    articles = fetch_pubmed_articles("diabetes treatment", retmax=50, email="test@example.com")
    
    if not articles:
        print("No articles retrieved")
        return
    
    print(f"Retrieved {len(articles)} articles")
    
    # Prepare data
    texts = [art.abstract for art in articles if art.abstract.strip()]
    metadata = [{
        'title': art.title,
        'abstract': art.abstract,
        'pmid': art.pmid,
        'url': art.url,
        'journal': art.journal,
        'year': art.year,
        'authors': art.authors
    } for art in articles if art.abstract.strip()]
    
    print(f"Prepared {len(texts)} abstracts for embedding")
    
    # Generate embeddings
    print("2. Generating embeddings...")
    embedder = TextEmbedder(
        model_name="microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract",
        use_sentence_transformers=False,
        max_length=256
    )
    
    embeddings = embedder.encode(texts, batch_size=8, normalize=True)
    print(f"Generated embeddings: {embeddings.shape}")
    
    # Test different index types
    index_types = ["flat", "ivf", "hnsw"]
    
    for index_type in index_types:
        print(f"\n--- Testing {index_type.upper()} Index ---")
        
        # Build index
        vector_store = ImprovedVectorStore()
        vector_store.build_hybrid_index(texts, embeddings, metadata, index_type)
        
        # Test queries
        test_queries = [
            "diabetes medication",
            "insulin therapy",
            "blood glucose control",
            "diabetic complications"
        ]
        
        for query in test_queries:
            print(f"\nQuery: '{query}'")
            
            # Generate query embedding
            query_embedding = embedder.encode([query], batch_size=1, normalize=True)
            
            # Perform hybrid search
            scores, indices, result_meta = vector_store.hybrid_search(
                query, query_embedding, top_k=5, use_reranking=True
            )
            
            print(f"Top 3 results:")
            for i, (score, idx) in enumerate(zip(scores[:3], indices[:3])):
                if idx < len(metadata):
                    title = metadata[idx]['title'][:80]
                    year = metadata[idx].get('year', 'N/A')
                    journal = metadata[idx].get('journal', 'N/A')
                    print(f"  {i+1}. Score: {score:.4f} | {title}... ({year}, {journal})")
        
        # Show index statistics
        stats = vector_store.get_index_stats()
        print(f"\nIndex stats: {stats}")
        
        # Test persistence
        print(f"\nTesting persistence for {index_type} index...")
        try:
            vector_store.save_index(f"test_{index_type}_index")
            print(f"✓ Index saved successfully")
            
            # Test loading
            new_store = ImprovedVectorStore()
            if new_store.load_index(f"test_{index_type}_index"):
                print(f"✓ Index loaded successfully")
                loaded_stats = new_store.get_index_stats()
                print(f"  Loaded: {loaded_stats['total_documents']} documents")
            else:
                print(f"✗ Failed to load index")
        except Exception as e:
            print(f"✗ Persistence test failed: {e}")

def test_accuracy_improvements():
    """Test specific accuracy improvements"""
    print("\n=== Testing Accuracy Improvements ===")
    
    # Fetch articles
    articles = fetch_pubmed_articles("heart attack symptoms", retmax=30, email="test@example.com")
    texts = [art.abstract for art in articles if art.abstract.strip()]
    metadata = [{
        'title': art.title,
        'abstract': art.abstract,
        'pmid': art.pmid,
        'url': art.url,
        'journal': art.journal,
        'year': art.year,
        'authors': art.authors
    } for art in articles if art.abstract.strip()]
    
    # Generate embeddings
    embedder = TextEmbedder(
        model_name="microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract",
        use_sentence_transformers=False,
        max_length=256
    )
    embeddings = embedder.encode(texts, batch_size=8, normalize=True)
    
    # Build store
    vector_store = ImprovedVectorStore()
    vector_store.build_hybrid_index(texts, embeddings, metadata, "ivf")
    
    # Test query with different weights
    query = "chest pain and shortness of breath"
    query_embedding = embedder.encode([query], batch_size=1, normalize=True)
    
    print(f"Query: '{query}'")
    
    # Test different weight combinations
    weight_configs = [
        (0.9, 0.1, "High semantic, low keyword"),
        (0.7, 0.3, "Balanced semantic/keyword"),
        (0.3, 0.7, "High keyword, low semantic"),
        (0.5, 0.5, "Equal weights")
    ]
    
    for sem_weight, kw_weight, desc in weight_configs:
        print(f"\n--- {desc} ---")
        vector_store.semantic_weight = sem_weight
        vector_store.keyword_weight = kw_weight
        
        scores, indices, meta = vector_store.hybrid_search(
            query, query_embedding, top_k=3, use_reranking=True
        )
        
        print(f"Top result: {scores[0]:.4f}")
        if indices[0] < len(metadata):
            title = metadata[indices[0]]['title'][:60]
            year = metadata[indices[0]].get('year', 'N/A')
            print(f"  Title: {title}... ({year})")

if __name__ == "__main__":
    test_improved_vector_store()
    test_accuracy_improvements()
