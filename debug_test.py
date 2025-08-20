#!/usr/bin/env python3
"""
Comprehensive debug script for PubMed Semantic Search
Tests each component step by step to identify issues
"""

import sys
import traceback
from typing import List

# Test 1: Basic imports
print("=== TEST 1: Basic Imports ===")
try:
    from Bio import Entrez
    print("✓ Bio.Entrez imported successfully")
except ImportError as e:
    print(f"✗ Bio.Entrez import failed: {e}")
    sys.exit(1)

try:
    import numpy as np
    print("✓ NumPy imported successfully")
except ImportError as e:
    print(f"✗ NumPy import failed: {e}")
    sys.exit(1)

try:
    import torch
    print("✓ PyTorch imported successfully")
except ImportError as e:
    print(f"✗ PyTorch import failed: {e}")
    sys.exit(1)

try:
    import faiss
    print("✓ FAISS imported successfully")
except ImportError as e:
    print(f"✗ FAISS import failed: {e}")
    sys.exit(1)

# Test 2: PubMed Fetcher
print("\n=== TEST 2: PubMed Fetcher ===")
try:
    from pubmed_fetcher import fetch_pubmed_articles, PubMedArticle
    print("✓ PubMed fetcher imported successfully")
    
    # Test with a simple query
    print("Testing PubMed retrieval with 'heart attack'...")
    articles = fetch_pubmed_articles("heart attack", retmax=10, email="test@example.com")
    
    if articles:
        print(f"✓ Successfully retrieved {len(articles)} articles")
        print(f"First article: {articles[0].title[:100]}...")
        print(f"First abstract length: {len(articles[0].abstract)}")
        print(f"First PMID: {articles[0].pmid}")
    else:
        print("✗ No articles retrieved - this is the main issue!")
        
except Exception as e:
    print(f"✗ PubMed fetcher test failed: {e}")
    traceback.print_exc()

# Test 3: Embeddings
print("\n=== TEST 3: Embeddings ===")
try:
    from embeddings import TextEmbedder
    print("✓ TextEmbedder imported successfully")
    
    # Test with a small model first
    print("Testing embeddings with a simple text...")
    embedder = TextEmbedder(
        model_name="microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract",
        use_sentence_transformers=False,
        max_length=128
    )
    
    test_texts = ["heart attack symptoms", "myocardial infarction treatment"]
    embeddings = embedder.encode(test_texts, batch_size=2, normalize=True)
    
    print(f"✓ Successfully generated embeddings: {embeddings.shape}")
    print(f"Embedding dimension: {embeddings.shape[1]}")
    
except Exception as e:
    print(f"✗ Embeddings test failed: {e}")
    traceback.print_exc()

# Test 4: Vector Store
print("\n=== TEST 4: Vector Store ===")
try:
    from vector_store import build_faiss_ip_index, search_index
    print("✓ Vector store functions imported successfully")
    
    # Test with dummy embeddings
    dummy_embeddings = np.random.rand(10, 768).astype(np.float32)
    index = build_faiss_ip_index(dummy_embeddings)
    print(f"✓ FAISS index built successfully: {index.ntotal} vectors")
    
    # Test search
    query_emb = np.random.rand(1, 768).astype(np.float32)
    scores, indices = search_index(index, query_emb, top_k=3)
    print(f"✓ Search successful: scores={scores[0][:3]}, indices={indices[0][:3]}")
    
except Exception as e:
    print(f"✗ Vector store test failed: {e}")
    traceback.print_exc()

# Test 5: End-to-End Test
print("\n=== TEST 5: End-to-End Test ===")
try:
    # Get some articles
    articles = fetch_pubmed_articles("diabetes", retmax=5, email="test@example.com")
    
    if not articles:
        print("✗ Cannot proceed with end-to-end test - no articles retrieved")
    else:
        print(f"✓ Retrieved {len(articles)} articles for end-to-end test")
        
        # Extract abstracts
        texts = [art.abstract for art in articles if art.abstract.strip()]
        print(f"✓ Extracted {len(texts)} abstracts")
        
        if texts:
            # Generate embeddings
            embedder = TextEmbedder(
                model_name="microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract",
                use_sentence_transformers=False,
                max_length=256
            )
            doc_embeddings = embedder.encode(texts, batch_size=2, normalize=True)
            print(f"✓ Generated embeddings: {doc_embeddings.shape}")
            
            # Build index and search
            index = build_faiss_ip_index(doc_embeddings)
            query_emb = embedder.encode(["diabetes treatment"], batch_size=1, normalize=True)
            scores, indices = search_index(index, query_emb, top_k=3)
            
            print(f"✓ End-to-end test successful!")
            print(f"Top result score: {scores[0][0]:.4f}")
            print(f"Top result title: {articles[indices[0][0]].title[:100]}...")
        else:
            print("✗ No abstracts available for embedding")
            
except Exception as e:
    print(f"✗ End-to-end test failed: {e}")
    traceback.print_exc()

print("\n=== DEBUG SUMMARY ===")
print("Check the output above to identify which component is failing.")
print("Most likely issues:")
print("1. PubMed retrieval returning empty results")
print("2. Embedding model download/loading issues")
print("3. FAISS installation problems")
print("4. Memory/GPU issues with large models")
