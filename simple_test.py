from Bio import Entrez

# Always tell NCBI who you are (policy requirement)
Entrez.email = "suryamanikandan12012005@gmail.com"

print("Testing PubMed retrieval...")

try:
    # Step 1: Search PubMed
    print("Step 1: Searching PubMed...")
    handle = Entrez.esearch(db="pubmed", term="heart attack", retmax=50)
    record = Entrez.read(handle)
    handle.close()
    
    # Extract IDs
    id_list = record["IdList"]
    print("Found IDs:", id_list)
    print(f"Number of IDs found: {len(id_list)}")
    
    if not id_list:
        print("No IDs found. Exiting.")
        exit()
    
    # Step 2: Fetch article details
    print("\nStep 2: Fetching article details...")
    handle = Entrez.efetch(db="pubmed", id=",".join(id_list), rettype="abstract", retmode="xml")
    papers = Entrez.read(handle)
    handle.close()
    
    # Step 3: Extract abstracts
    print("\nStep 3: Extracting abstracts...")
    for i, paper in enumerate(papers['PubmedArticle'][:3], 1):  # Show first 3
        title = paper['MedlineCitation']['Article']['ArticleTitle']
        abstract = paper['MedlineCitation']['Article'].get('Abstract', {}).get('AbstractText', ["No abstract"])[0]
        print(f"\n[{i}] Title: {title}")
        print(f"Abstract: {abstract[:200]}...")
    
    print(f"\nSuccess! Retrieved {len(papers['PubmedArticle'])} articles")
    
except Exception as e:
    print(f"Error occurred: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
