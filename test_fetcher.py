#!/usr/bin/env python3
"""
Simple test for PubMed fetcher to debug "No results" issue
"""

from Bio import Entrez
from pubmed_fetcher import fetch_pubmed_articles, PubMedArticle

def test_direct_entrez():
    """Test direct Entrez calls like the working simple_test.py"""
    print("=== Testing Direct Entrez Calls ===")
    
    Entrez.email = "test@example.com"
    
    try:
        # Test esearch
        print("Testing esearch...")
        handle = Entrez.esearch(db="pubmed", term="heart attack", retmax=10)
        record = Entrez.read(handle)
        handle.close()
        
        id_list = record.get("IdList", [])
        print(f"Found {len(id_list)} IDs: {id_list[:5]}...")
        
        if not id_list:
            print("✗ No IDs found in esearch")
            return False
            
        # Test efetch
        print("Testing efetch...")
        handle = Entrez.efetch(db="pubmed", id=",".join(id_list), rettype="abstract", retmode="xml")
        papers = Entrez.read(handle)
        handle.close()
        
        articles = papers.get("PubmedArticle", [])
        print(f"Retrieved {len(articles)} articles from efetch")
        
        if articles:
            print("✓ Direct Entrez calls working")
            return True
        else:
            print("✗ No articles in efetch response")
            return False
            
    except Exception as e:
        print(f"✗ Direct Entrez test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_pubmed_fetcher():
    """Test our PubMed fetcher function"""
    print("\n=== Testing PubMed Fetcher Function ===")
    
    try:
        articles = fetch_pubmed_articles("heart attack", retmax=10, email="test@example.com")
        
        if articles:
            print(f"✓ Fetcher returned {len(articles)} articles")
            print(f"First article title: {articles[0].title[:100]}...")
            print(f"First article abstract length: {len(articles[0].abstract)}")
            print(f"First article PMID: {articles[0].pmid}")
            return True
        else:
            print("✗ Fetcher returned no articles")
            return False
            
    except Exception as e:
        print(f"✗ Fetcher test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_different_queries():
    """Test with different query types"""
    print("\n=== Testing Different Queries ===")
    
    queries = ["heart attack", "diabetes", "cancer", "COVID-19"]
    
    for query in queries:
        try:
            print(f"Testing query: '{query}'")
            articles = fetch_pubmed_articles(query, retmax=5, email="test@example.com")
            print(f"  Result: {len(articles)} articles")
            
            if articles:
                print(f"  First title: {articles[0].title[:80]}...")
            else:
                print("  No articles found")
                
        except Exception as e:
            print(f"  Error: {e}")

if __name__ == "__main__":
    print("PubMed Fetcher Debug Test")
    print("=" * 50)
    
    # Test 1: Direct Entrez
    direct_works = test_direct_entrez()
    
    # Test 2: Our fetcher
    fetcher_works = test_pubmed_fetcher()
    
    # Test 3: Different queries
    test_different_queries()
    
    print("\n" + "=" * 50)
    print("SUMMARY:")
    print(f"Direct Entrez: {'✓' if direct_works else '✗'}")
    print(f"Our Fetcher: {'✓' if fetcher_works else '✗'}")
    
    if not direct_works:
        print("Issue: Direct Entrez calls failing")
    elif not fetcher_works:
        print("Issue: Our fetcher function has a bug")
    else:
        print("Both working - check the app logic")
