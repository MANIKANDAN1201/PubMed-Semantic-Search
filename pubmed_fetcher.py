from __future__ import annotations

from typing import Dict, List, Optional
from dataclasses import dataclass
from Bio import Entrez


@dataclass
class PubMedArticle:
    pmid: str
    title: str
    abstract: str
    url: str
    journal: Optional[str] = None
    year: Optional[str] = None
    authors: Optional[List[str]] = None


def _parse_article(entry: dict) -> Optional[PubMedArticle]:
    try:
        medline = entry.get("MedlineCitation", {})
        
        # Handle PMID - can be direct value or dict with #text
        pmid_raw = medline.get("PMID")
        if isinstance(pmid_raw, dict):
            pmid = pmid_raw.get("#text")
        else:
            pmid = pmid_raw
            
        if not pmid:
            return None
            
        article = medline.get("Article", {})
        title = article.get("ArticleTitle") or ""
        
        # Handle abstract - can be list of StringElements or direct string
        abstract_parts = article.get("Abstract", {}).get("AbstractText")
        abstract = ""
        
        if isinstance(abstract_parts, list):
            # Extract text from StringElements
            abstract_texts = []
            for part in abstract_parts:
                if hasattr(part, 'content'):  # StringElement
                    abstract_texts.append(str(part.content))
                else:
                    abstract_texts.append(str(part))
            abstract = " ".join(abstract_texts)
        elif isinstance(abstract_parts, str):
            abstract = abstract_parts
        elif abstract_parts:
            # Handle other cases
            abstract = str(abstract_parts)

        # Clean up abstract text
        if abstract:
            # Remove HTML-like tags and clean up
            import re
            abstract = re.sub(r'<[^>]+>', '', abstract)
            abstract = re.sub(r'\xa0', ' ', abstract)  # Replace non-breaking spaces
            abstract = re.sub(r'\s+', ' ', abstract).strip()

        journal_info = article.get("Journal", {}).get("Title")
        pub_date = article.get("Journal", {}).get("JournalIssue", {}).get("PubDate", {})
        year = pub_date.get("Year") or pub_date.get("MedlineDate")

        authors_list = article.get("AuthorList") or []
        authors: List[str] = []
        for a in authors_list:
            last = a.get("LastName")
            fore = a.get("ForeName") or a.get("Initials")
            if last and fore:
                authors.append(f"{fore} {last}")
            elif last:
                authors.append(last)

        url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
        return PubMedArticle(
            pmid=str(pmid),
            title=title if isinstance(title, str) else str(title),
            abstract=abstract,
            url=url,
            journal=journal_info if isinstance(journal_info, str) else None,
            year=str(year) if year else None,
            authors=authors if authors else None,
        )
    except Exception as e:
        print(f"Parsing error: {e}")  # Debug info
        return None


def fetch_pubmed_articles(
    query: str,
    retmax: int = 50,
    email: Optional[str] = None,
    api_key: Optional[str] = None,
    sort: str = "relevance",
) -> List[PubMedArticle]:
    """
    Fetch PubMed articles (title, abstract, url) for a query.
    Uses the exact working pattern from the successful test.
    """
    # Set Entrez parameters
    effective_email = (email or "").strip() or "pubmed-semantic@example.com"
    Entrez.email = effective_email
    Entrez.tool = "pubmed-semantic-app"
    if api_key:
        Entrez.api_key = api_key

    # Step 1: Search PubMed (exactly like the working test)
    handle = Entrez.esearch(db="pubmed", term=query, retmax=retmax)
    record = Entrez.read(handle)
    handle.close()

    id_list = record.get("IdList", [])
    if not id_list:
        return []

    # Step 2: Fetch article details (exactly like the working test)
    handle = Entrez.efetch(db="pubmed", id=",".join(id_list), rettype="abstract", retmode="xml")
    fetch_record = Entrez.read(handle)
    handle.close()

    # Step 3: Parse articles
    articles: List[PubMedArticle] = []
    for entry in fetch_record.get("PubmedArticle", []):
        parsed = _parse_article(entry)
        if parsed:
            articles.append(parsed)

    return articles
