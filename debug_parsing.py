#!/usr/bin/env python3
"""
Debug script to test the parsing logic step by step
"""

from Bio import Entrez
from pubmed_fetcher import _parse_article, PubMedArticle

def debug_parsing():
    """Debug the parsing logic step by step"""
    print("=== Debugging Parsing Logic ===")
    
    Entrez.email = "test@example.com"
    
    # Get some articles directly
    handle = Entrez.esearch(db="pubmed", term="heart attack", retmax=5)
    record = Entrez.read(handle)
    handle.close()
    
    id_list = record.get("IdList", [])
    print(f"Found {len(id_list)} IDs")
    
    if not id_list:
        print("No IDs found")
        return
    
    # Fetch articles
    handle = Entrez.efetch(db="pubmed", id=",".join(id_list), rettype="abstract", retmode="xml")
    papers = Entrez.read(handle)
    handle.close()
    
    articles = papers.get("PubmedArticle", [])
    print(f"Retrieved {len(articles)} articles from efetch")
    
    if not articles:
        print("No articles in efetch response")
        return
    
    # Test parsing each article
    for i, entry in enumerate(articles):
        print(f"\n--- Article {i+1} ---")
        
        # Check the raw structure
        medline = entry.get("MedlineCitation", {})
        pmid = medline.get("PMID", {})
        print(f"PMID raw: {pmid}")
        
        # Check if PMID is a dict or direct value
        if isinstance(pmid, dict):
            pmid_text = pmid.get("#text")
            print(f"PMID from #text: {pmid_text}")
        else:
            pmid_text = pmid
            print(f"PMID direct: {pmid_text}")
        
        # Check article structure
        article = medline.get("Article", {})
        title = article.get("ArticleTitle")
        print(f"Title raw: {title}")
        
        abstract = article.get("Abstract", {})
        abstract_text = abstract.get("AbstractText")
        print(f"Abstract raw: {abstract_text}")
        
        # Test our parser
        parsed = _parse_article(entry)
        if parsed:
            print(f"✓ Parsed successfully: {parsed.title[:50]}...")
            print(f"  PMID: {parsed.pmid}")
            print(f"  Abstract length: {len(parsed.abstract)}")
        else:
            print("✗ Parsing failed")
            
        print("-" * 40)

if __name__ == "__main__":
    debug_parsing()
