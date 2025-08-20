from __future__ import annotations

import argparse
import sys
import time
from typing import List
from urllib.error import HTTPError

from Bio import Entrez


def esearch_ids(term: str, retmax: int) -> List[str]:
	"""Search PubMed and return a list of PMIDs, with a retry on HTTP 400."""
	try:
		handle = Entrez.esearch(db="pubmed", term=term, retmax=retmax, retmode="xml")
	except HTTPError as e:
		if getattr(e, "code", None) == 400:
			# Retry with a simpler term
			simple_term = term.replace('"', ' ').replace("'", " ")
			simple_term = " ".join(simple_term.split())
			handle = Entrez.esearch(db="pubmed", term=simple_term, retmax=retmax, retmode="xml")
		else:
			raise
	record = Entrez.read(handle)
	handle.close()
	return record.get("IdList", [])


def efetch_abstracts(id_list: List[str]) -> List[dict]:
	"""Fetch PubMed article details in chunks, falling back to smaller chunks on HTTP 400."""
	all_entries: List[dict] = []
	if not id_list:
		return all_entries

	chunk_sizes = [100, 20, 5]
	start = 0
	while start < len(id_list):
		for size in chunk_sizes:
			chunk = id_list[start:start+size]
			if not chunk:
				break
			try:
				h = Entrez.efetch(db="pubmed", id=",".join(chunk), rettype="abstract", retmode="xml")
				rec = Entrez.read(h)
				h.close()
				all_entries.extend(rec.get("PubmedArticle", []))
				start += size
				time.sleep(0.34)
				break
			except HTTPError as e:
				if getattr(e, "code", None) == 400 and size != chunk_sizes[-1]:
					# try smaller chunk
					continue
				else:
					raise
	return all_entries


def main() -> int:
	parser = argparse.ArgumentParser(description="Test PubMed retrieval via Entrez")
	parser.add_argument("--query", required=True, help="Search term for PubMed")
	parser.add_argument("--retmax", type=int, default=50, help="Max results to fetch (PMIDs)")
	parser.add_argument("--email", required=False, default="", help="Your email for NCBI Entrez policy")
	parser.add_argument("--api-key", required=False, default="", help="NCBI API key (optional)")
	args = parser.parse_args()

	email = (args.email or "").strip() or "pubmed-test@example.com"
	Entrez.email = email
	Entrez.tool = "pubmed-retrieval-check"
	if args.api_key:
		Entrez.api_key = args.api_key

	print(f"Using Entrez email: {email}")
	print(f"Query: {args.query!r} | retmax={args.retmax}")

	try:
		ids = esearch_ids(args.query, retmax=args.retmax)
	except Exception as e:
		print(f"esearch failed: {e}")
		return 2

	print(f"Found {len(ids)} PMIDs")
	if not ids:
		return 1

	try:
		entries = efetch_abstracts(ids)
	except Exception as e:
		print(f"efetch failed: {e}")
		return 3

	print(f"Fetched {len(entries)} records with abstracts/metadata")
	for i, paper in enumerate(entries[:5], start=1):
		art = paper.get("MedlineCitation", {}).get("Article", {})
		title = art.get("ArticleTitle", "")
		ab_parts = art.get("Abstract", {}).get("AbstractText", [])
		abstract = ab_parts[0] if ab_parts else "No abstract"
		pmid = paper.get("MedlineCitation", {}).get("PMID", {})
		pmid_val = pmid.get("#text") if isinstance(pmid, dict) else pmid
		url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid_val}/" if pmid_val else ""
		print(f"\n[{i}] {title}")
		print(abstract[:500] + ("…" if len(abstract) > 500 else ""))
		if url:
			print(url)

	return 0


if __name__ == "__main__":
	sys.exit(main())
