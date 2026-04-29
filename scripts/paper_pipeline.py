#!/usr/bin/env python3
"""Retrieve papers from OpenAlex/arXiv, fetch full text when possible, and generate a report."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Try to import PyMuPDF for better PDF text extraction
try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False

USER_AGENT = "paper-problem-solver/1.0 (research-assistant)"
OPENALEX_URL = "https://api.openalex.org/works"
ARXIV_URL = "https://export.arxiv.org/api/query"

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "i", "in",
    "is", "it", "of", "on", "or", "that", "the", "to", "was", "were", "what", "when",
    "where", "which", "who", "why", "will", "with", "can", "could", "should", "would",
    "do", "does", "did", "into", "about", "using", "use", "based", "than", "their",
    "through", "between", "across", "over", "under", "during", "without", "towards", "toward",
}


@dataclass
class Paper:
    source: str
    source_id: str
    title: str
    abstract: str
    published: str
    venue: str
    authors: List[str]
    url: str
    doi: str
    citation_count: int
    relevance: float = 0.0
    key_terms: List[str] = None
    full_text_urls: List[str] = None
    full_text: str = ""
    full_text_source: str = ""
    full_text_path: str = ""
    full_text_chars: int = 0
    full_text_available: bool = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", default="", help="User problem to solve")
    parser.add_argument("--openalex-top", type=int, default=20, help="OpenAlex max papers")
    parser.add_argument("--arxiv-top", type=int, default=20, help="arXiv max papers")
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Base output directory (defaults to current working directory)",
    )
    parser.add_argument(
        "--report-file",
        default="",
        help="Optional markdown report path in working directory; defaults to paper-report-<timestamp>.md",
    )
    parser.add_argument("--timeout", type=int, default=30, help="HTTP timeout seconds")
    parser.add_argument(
        "--fulltext-top",
        type=int,
        default=10,
        help="Attempt full-text retrieval for top-N ranked papers",
    )
    parser.add_argument(
        "--fulltext-max-bytes",
        type=int,
        default=20_000_000,
        help="Max bytes to download for a full-text candidate",
    )
    parser.add_argument(
        "--disable-fulltext",
        action="store_true",
        help="Disable full-text retrieval and analyze metadata/abstract only",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run parser and scoring smoke test without network",
    )
    return parser.parse_args()


def tokenize(text: str) -> List[str]:
    terms = re.findall(r"[a-zA-Z][a-zA-Z0-9\-]{2,}", text.lower())
    return [t for t in terms if t not in STOPWORDS]


def extract_query_terms(question: str, top_k: int = 10) -> List[str]:
    counts = Counter(tokenize(question))
    return [term for term, _ in counts.most_common(top_k)]


def http_get_json(url: str, timeout: int) -> Dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_get_text(url: str, timeout: int) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def http_get_bytes(url: str, timeout: int, max_bytes: int) -> Tuple[bytes, Dict[str, str], str]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise ValueError(f"Payload too large (> {max_bytes} bytes): {url}")
        headers = {k.lower(): v for k, v in resp.headers.items()}
        final_url = resp.geturl()
        return data, headers, final_url


def openalex_abstract(inverted_index: Optional[Dict[str, List[int]]]) -> str:
    if not inverted_index:
        return ""
    max_idx = -1
    for positions in inverted_index.values():
        if positions:
            max_idx = max(max_idx, max(positions))
    if max_idx < 0:
        return ""
    words = [""] * (max_idx + 1)
    for token, positions in inverted_index.items():
        for pos in positions:
            if 0 <= pos < len(words):
                words[pos] = token
    return " ".join(w for w in words if w).strip()


def fetch_openalex(query: str, max_results: int, timeout: int) -> List[Paper]:
    encoded = urllib.parse.quote(query)
    url = (
        f"{OPENALEX_URL}?search={encoded}&per-page={max_results}&"
        "sort=relevance_score:desc&select=id,display_name,publication_year,"
        "authorships,primary_location,best_oa_location,doi,open_access,cited_by_count,abstract_inverted_index"
    )
    payload = http_get_json(url, timeout=timeout)
    papers: List[Paper] = []

    for item in payload.get("results", []):
        primary = item.get("primary_location") or {}
        best_oa = item.get("best_oa_location") or {}
        oa = item.get("open_access") or {}
        source = ((primary.get("source") or {}).get("display_name")) or ""
        landing = primary.get("landing_page_url") or best_oa.get("landing_page_url") or oa.get("oa_url") or ""
        doi = item.get("doi") or ""
        candidates = [
            primary.get("pdf_url"),
            primary.get("landing_page_url"),
            best_oa.get("pdf_url"),
            best_oa.get("landing_page_url"),
            oa.get("oa_url"),
        ]
        if doi:
            candidates.append(doi)

        full_text_urls = []
        for c in candidates:
            if c and c not in full_text_urls:
                full_text_urls.append(c)

        authors = [a.get("author", {}).get("display_name", "") for a in item.get("authorships", [])]
        papers.append(
            Paper(
                source="openalex",
                source_id=item.get("id", ""),
                title=(item.get("display_name") or "").strip(),
                abstract=openalex_abstract(item.get("abstract_inverted_index")),
                published=str(item.get("publication_year") or ""),
                venue=source,
                authors=[a for a in authors if a][:6],
                url=landing,
                doi=doi,
                citation_count=int(item.get("cited_by_count") or 0),
                full_text_urls=full_text_urls,
            )
        )
    return papers


def fetch_arxiv(query: str, max_results: int, timeout: int) -> List[Paper]:
    encoded = urllib.parse.quote(query)
    url = (
        f"{ARXIV_URL}?search_query=all:{encoded}&start=0&max_results={max_results}"
        "&sortBy=relevance&sortOrder=descending"
    )
    xml_text = http_get_text(url, timeout=timeout)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(xml_text)

    papers: List[Paper] = []
    for entry in root.findall("atom:entry", ns):
        title = (entry.findtext("atom:title", default="", namespaces=ns) or "").strip()
        summary = (entry.findtext("atom:summary", default="", namespaces=ns) or "").strip()
        published = (entry.findtext("atom:published", default="", namespaces=ns) or "")[:10]
        abs_url = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
        pdf_url = ""
        for link in entry.findall("atom:link", ns):
            if (link.attrib.get("type") or "").lower() == "application/pdf":
                pdf_url = (link.attrib.get("href") or "").strip()
                break
        if not pdf_url and abs_url:
            pdf_url = abs_url.replace("/abs/", "/pdf/") + ".pdf"
        authors = [
            (node.findtext("atom:name", default="", namespaces=ns) or "").strip()
            for node in entry.findall("atom:author", ns)
        ]
        full_text_urls = [u for u in [pdf_url, abs_url] if u]
        papers.append(
            Paper(
                source="arxiv",
                source_id=abs_url,
                title=title,
                abstract=summary,
                published=published,
                venue="arXiv",
                authors=[a for a in authors if a][:6],
                url=abs_url,
                doi="",
                citation_count=0,
                full_text_urls=full_text_urls,
            )
        )
    return papers


def sanitize_filename(text: str, max_len: int = 96) -> str:
    text = re.sub(r"[^a-zA-Z0-9._-]+", "-", text.strip().lower())
    text = re.sub(r"-+", "-", text).strip("-")
    if not text:
        text = "paper"
    return text[:max_len]


def looks_like_binary_pdf(content: bytes) -> bool:
    return content.startswith(b"%PDF-")


def strip_html(text: str) -> str:
    text = re.sub(r"(?is)<script.*?>.*?</script>", " ", text)
    text = re.sub(r"(?is)<style.*?>.*?</style>", " ", text)
    text = re.sub(r"(?is)<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_pdf_text_with_pdftotext(pdf_path: Path, timeout: int = 40) -> str:
    if not shutil.which("pdftotext"):
        return ""
    txt_path = pdf_path.with_suffix(".txt")
    try:
        subprocess.run(
            ["pdftotext", "-enc", "UTF-8", str(pdf_path), str(txt_path)],
            check=True,
            timeout=timeout,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.SubprocessError, OSError):
        return ""
    if not txt_path.exists():
        return ""
    return txt_path.read_text(encoding="utf-8", errors="replace")


def extract_pdf_text_with_pymupdf(pdf_path: Path, max_pages: int = 50) -> str:
    """Extract text from PDF using PyMuPDF (fitz).

    Args:
        pdf_path: Path to the PDF file
        max_pages: Maximum number of pages to extract (for memory efficiency)

    Returns:
        Extracted text content
    """
    if not PYMUPDF_AVAILABLE:
        return ""
    try:
        doc = fitz.open(str(pdf_path))
        text_parts = []
        # Extract from first N pages to avoid memory issues
        num_pages = min(doc.page_count, max_pages)
        for page_num in range(num_pages):
            page = doc[page_num]
            text_parts.append(page.get_text("text"))
        doc.close()
        return "\n".join(text_parts).strip()
    except Exception:
        return ""


def extract_pdf_text(pdf_path: Path, timeout: int = 40) -> str:
    """Extract text from PDF using best available method.

    Tries PyMuPDF first (better quality), falls back to pdftotext,
    then to empty string if neither is available.
    """
    # Try PyMuPDF first
    if PYMUPDF_AVAILABLE:
        text = extract_pdf_text_with_pymupdf(pdf_path)
        if text and len(text) > 500:  # Reasonable minimum for a page
            return text

    # Fall back to pdftotext
    if shutil.which("pdftotext"):
        return extract_pdf_text_with_pdftotext(pdf_path, timeout)

    return ""


def ensure_unique_urls(urls: Optional[List[str]]) -> List[str]:
    deduped: List[str] = []
    for u in urls or []:
        if not u:
            continue
        if u.startswith("doi.org/"):
            u = f"https://{u}"
        if u.startswith("10."):
            u = f"https://doi.org/{u}"
        if u not in deduped:
            deduped.append(u)
    return deduped


def fetch_full_text_for_paper(
    paper: Paper,
    fulltext_dir: Path,
    timeout: int,
    max_bytes: int,
) -> None:
    candidates = ensure_unique_urls(paper.full_text_urls)
    if paper.url:
        candidates = ensure_unique_urls(candidates + [paper.url])
    if paper.doi:
        candidates = ensure_unique_urls(candidates + [paper.doi])
    if not candidates:
        return

    base_name = sanitize_filename(f"{paper.source}-{paper.published}-{paper.title}")

    for idx, url in enumerate(candidates, start=1):
        try:
            payload, headers, final_url = http_get_bytes(url, timeout=timeout, max_bytes=max_bytes)
        except Exception:
            continue

        content_type = (headers.get("content-type") or "").lower()
        is_pdf = "application/pdf" in content_type or looks_like_binary_pdf(payload)
        suffix = f"-{idx}"

        if is_pdf:
            pdf_path = fulltext_dir / f"{base_name}{suffix}.pdf"
            pdf_path.write_bytes(payload)
            paper.full_text_available = True
            paper.full_text_path = str(pdf_path)
            paper.full_text_source = final_url
            text = extract_pdf_text(pdf_path)
            if text:
                cleaned = re.sub(r"\s+", " ", text).strip()
                paper.full_text = cleaned
                paper.full_text_chars = len(cleaned)
            return

        text_payload = payload.decode("utf-8", errors="replace")
        cleaned = strip_html(text_payload)
        if len(cleaned) < 1200:
            # Usually title/landing pages or low-information stubs.
            continue

        txt_path = fulltext_dir / f"{base_name}{suffix}.txt"
        txt_path.write_text(cleaned, encoding="utf-8")
        paper.full_text_available = True
        paper.full_text_path = str(txt_path)
        paper.full_text_source = final_url
        paper.full_text = cleaned
        paper.full_text_chars = len(cleaned)
        return


def hydrate_full_text(
    papers: List[Paper],
    top_n: int,
    timeout: int,
    max_bytes: int,
    fulltext_dir: Path,
) -> None:
    if top_n <= 0:
        return
    fulltext_dir.mkdir(parents=True, exist_ok=True)
    for p in papers[:top_n]:
        fetch_full_text_for_paper(p, fulltext_dir=fulltext_dir, timeout=timeout, max_bytes=max_bytes)


def score_relevance(question_terms: List[str], paper: Paper) -> float:
    evidence = f"{paper.title} {paper.abstract}"
    # Use a capped amount of full text for stable runtime/memory.
    if paper.full_text:
        evidence += " " + paper.full_text[:30_000]
    pool = set(tokenize(evidence))
    if not question_terms:
        return 0.0
    overlap = sum(1 for t in question_terms if t in pool)
    return overlap / max(len(question_terms), 1)


def dedupe_papers(papers: List[Paper]) -> List[Paper]:
    seen = set()
    deduped: List[Paper] = []
    for paper in papers:
        key = re.sub(r"\s+", " ", paper.title.lower()).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(paper)
    return deduped


def enrich_papers(question_terms: List[str], papers: List[Paper]) -> List[Paper]:
    for p in papers:
        p.relevance = score_relevance(question_terms, p)
        term_source = f"{p.title} {p.abstract}"
        if p.full_text:
            term_source += " " + p.full_text[:30_000]
        p.key_terms = [t for t, _ in Counter(tokenize(term_source)).most_common(8)]
    return sorted(papers, key=lambda x: (x.relevance, x.citation_count), reverse=True)


def build_theme_summary(papers: List[Paper], top_n: int = 12) -> List[str]:
    bag = Counter()
    for p in papers[:20]:
        bag.update(tokenize(f"{p.title} {p.abstract}"))
    return [t for t, _ in bag.most_common(top_n)]


def short_text(text: str, max_chars: int = 280) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def fmt_authors(authors: List[str]) -> str:
    if not authors:
        return "N/A"
    return ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")


def build_evidence_excerpt(paper: Paper, query_terms: List[str], max_chars: int = 360) -> str:
    """Extract relevant evidence excerpt from paper full text or abstract.

    Uses query terms to find the most relevant sentence/paragraph from the full text.
    Falls back to abstract if no full text is available.
    """
    if paper.full_text:
        # Split into sentences
        snippets = re.split(r"(?<=[.!?])\s+", paper.full_text)
        # Score each snippet by query term overlap
        best_snippet = None
        best_score = 0
        for snippet in snippets:
            snippet_lower = snippet.lower()
            # Count how many query terms appear in this snippet
            score = sum(1 for t in query_terms if t in snippet_lower)
            # Prefer longer snippets that have matches (at least 50 chars)
            if score > 0 and len(snippet) >= 50:
                if score > best_score or (score == best_score and len(snippet) > len(best_snippet or "")):
                    best_score = score
                    best_snippet = snippet
        if best_snippet:
            return short_text(best_snippet, max_chars)
        # No query term match found, return beginning of full text
        return short_text(paper.full_text, max_chars)
    return short_text(paper.abstract, max_chars) or "No abstract available."


def build_markdown_report(
    question: str,
    query_terms: List[str],
    papers: List[Paper],
    openalex_count: int,
    arxiv_count: int,
    generated_at: str,
    fulltext_top: int = 12,
) -> str:
    """Build a comprehensive markdown report matching report-template.md structure.

    The report includes:
    1. Problem Definition
    2. Retrieval Setup
    3. Evidence Synthesis (direct answer)
    4. Paper-by-Paper Analysis
    5. Cross-Paper Comparison
    6. Practical Recommendation
    7. Risks and Gaps
    8. Follow-up Search Plan
    """
    # Separate papers with full text vs abstract-only
    fulltext_papers = [p for p in papers if p.full_text_chars > 0]
    abstract_only_papers = [p for p in papers if p.full_text_chars == 0]

    # Top papers for answer
    top_for_answer = papers[:8]
    # Papers for detailed analysis (prioritize fulltext papers)
    top_for_analysis = (fulltext_papers + abstract_only_papers)[:20]
    # Top themes
    themes = build_theme_summary(papers)

    fulltext_count = sum(1 for p in papers if p.full_text_available)
    text_extracted_count = sum(1 for p in papers if p.full_text_chars > 0)

    lines: List[str] = []

    # Header
    lines.append("# Paper Research and Problem-Solving Report")
    lines.append("")
    lines.append(f"**Generated:** {generated_at}  ")
    lines.append(f"**User Problem:** {question}")
    lines.append("")

    # Metadata box
    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")
    lines.append(f"| Retrieved Papers | {len(papers)} (OpenAlex: {openalex_count}, arXiv: {arxiv_count}) |")
    lines.append(f"| Full-text Downloaded | {fulltext_count} |")
    lines.append(f"| Full-text Parsed | {text_extracted_count} |")
    lines.append(f"| Query Terms | {', '.join(query_terms) if query_terms else 'N/A'} |")
    lines.append("")

    # ========== 1. Problem Definition ==========
    lines.append("## 1. Problem Definition")
    lines.append("")
    lines.append(f"**User Question:** {question}")
    lines.append("")
    lines.append("**Assumptions and Scope:**")
    lines.append("- This report synthesizes evidence from academic literature (OpenAlex) and preprints (arXiv).")
    lines.append("- Search terms were derived from the question using keyword extraction.")
    lines.append("- Papers are ranked by relevance score (keyword overlap with query) and citation count.")
    lines.append("")
    lines.append("**Success Criteria:**")
    lines.append("- Provide direct evidence-backed answer to the question.")
    lines.append("- Include paper-by-paper analysis with source verification.")
    lines.append("- Clearly distinguish full-text evidence from abstract-only evidence.")
    lines.append("")

    # ========== 2. Retrieval Setup ==========
    lines.append("## 2. Retrieval Setup")
    lines.append("")
    lines.append(f"- **Data Sources:** OpenAlex API (peer-reviewed), arXiv API (preprints)")
    lines.append(f"- **Query:** `{' '.join(query_terms[:8]) if query_terms else question}`")
    lines.append(f"- **Query Terms:** {', '.join(query_terms) if query_terms else 'N/A'}")
    lines.append(f"- **OpenAlex Results:** {openalex_count} papers (sorted by relevance)")
    lines.append(f"- **arXiv Results:** {arxiv_count} papers (sorted by relevance)")
    lines.append(f"- **Full-text Attempted:** top-{min(fulltext_top, len(papers))} ranked papers")
    lines.append(f"- **Deduplication:** normalized title matching")
    lines.append(f"- **Retrieval Timestamp:** {generated_at}")
    lines.append("")

    # ========== 3. Evidence Synthesis (Direct Answer) ==========
    lines.append("## 3. Evidence Synthesis (Direct Answer)")
    lines.append("")
    lines.append("### Direct Answer to Your Problem")
    lines.append("")
    lines.append("Based on the literature review, here is the evidence-backed answer:")
    lines.append("")

    if top_for_answer:
        for idx, p in enumerate(top_for_answer, start=1):
            confidence = "HIGH" if p.full_text_chars > 0 else "MEDIUM" if p.abstract else "LOW"
            lines.append(f"**{idx}. {p.title}**")
            lines.append(f"- **Year:** {p.published} | **Venue:** {p.venue}")
            lines.append(f"- **Confidence:** {confidence} (Evidence: " +
                        ("full text parsed" if p.full_text_chars > 0 else
                         "full text downloaded" if p.full_text_available else
                         "abstract/metadata only") + ")")
            lines.append(f"- **Relevance:** {p.relevance:.2f} | **Citations:** {p.citation_count}")
            lines.append(f"- **Key Terms:** {', '.join(p.key_terms[:6]) if p.key_terms else 'N/A'}")
            lines.append(f"- **Core Evidence:** {build_evidence_excerpt(p, query_terms, 400)}")
            lines.append(f"- **Source:** {p.url or p.source_id}")
            lines.append("")
    else:
        lines.append("*No high-quality evidence was retrieved. Consider refining query terms and rerunning.*")
        lines.append("")

    # ========== 4. Paper-by-Paper Analysis ==========
    lines.append("## 4. Paper-by-Paper Analysis")
    lines.append("")
    for idx, p in enumerate(top_for_analysis, start=1):
        evidence_level = "full text parsed" if p.full_text_chars > 0 else "full text file only" if p.full_text_available else "abstract/metadata only"
        lines.append(f"### Paper {idx}: {p.title}")
        lines.append(f"| Field | Value |")
        lines.append(f"|-------|-------|")
        lines.append(f"| Source | {p.source} |")
        lines.append(f"| ID | {p.source_id} |")
        lines.append(f"| Year/Date | {p.published or 'N/A'} |")
        lines.append(f"| Venue | {p.venue or 'N/A'} |")
        lines.append(f"| Authors | {fmt_authors(p.authors)} |")
        lines.append(f"| Citations | {p.citation_count} |")
        lines.append(f"| Relevance | {p.relevance:.2f} |")
        lines.append(f"| Key Terms | {', '.join(p.key_terms[:8]) if p.key_terms else 'N/A'} |")
        lines.append(f"| Evidence Level | {evidence_level} |")
        lines.append(f"| Full-text Chars | {p.full_text_chars} |")
        lines.append("")
        lines.append(f"**Core Evidence:** {build_evidence_excerpt(p, query_terms, 500)}")
        lines.append("")
        lines.append(f"**Abstract:** {short_text(p.abstract, 300) or 'No abstract available.'}")
        lines.append("")
        if p.full_text_path:
            lines.append(f"**Full-text File:** `{p.full_text_path}`")
            lines.append(f"**Full-text Source:** {p.full_text_source or 'N/A'}")
        lines.append(f"**URL:** {p.url or 'N/A'}")
        lines.append("---")
        lines.append("")

    # ========== 5. Cross-Paper Comparison ==========
    lines.append("## 5. Cross-Paper Comparison")
    lines.append("")

    # Consensus themes
    lines.append("### Consensus Themes")
    if themes:
        lines.append(f"The most frequent technical themes across retrieved papers: **{', '.join(themes[:10])}**")
    else:
        lines.append("*No clear dominant themes detected.*")
    lines.append("")

    # Papers with full text analysis
    lines.append("### Papers with Full-Text Analysis")
    if fulltext_papers:
        for p in fulltext_papers[:5]:
            lines.append(f"- **{p.title}** ({p.published}): {short_text(build_evidence_excerpt(p, query_terms, 200), 150)}")
    else:
        lines.append("*No papers with parsed full text available for deep analysis.*")
    lines.append("")

    # Abstract-only papers
    lines.append("### Abstract-Only Papers (Lower Confidence)")
    if abstract_only_papers:
        for p in abstract_only_papers[:5]:
            lines.append(f"- **{p.title}** ({p.published}): {short_text(p.abstract, 150) or 'No abstract'}")
    lines.append("")

    # Method trends
    methods = [t for t in themes if any(m in t.lower() for m in ["method", "model", "approach", "algorithm", "network", "learning"])]
    if methods:
        lines.append(f"### Method Trends")
        lines.append(f"Detected methodological themes: **{', '.join(methods[:8])}**")
    lines.append("")

    # ========== 6. Practical Recommendation ==========
    lines.append("## 6. Practical Recommendation")
    lines.append("")
    lines.append("### Recommended Next Steps")
    fulltext_available = len(fulltext_papers) > 0
    if fulltext_available:
        lines.append("1. **Read full texts** of the top-ranked papers with parsed full text for deeper understanding.")
        lines.append("2. **Validate claims** by cross-referencing multiple papers.")
        lines.append("3. **Check citations** of highly-cited papers for foundational work.")
    else:
        lines.append("1. **Prioritize PDF retrieval** - full text would provide stronger evidence.")
        lines.append("2. **Validate abstract claims** against original papers when available.")
    lines.append("4. **Refine search** with specific method names or dataset names if identified in initial results.")
    lines.append("")
    lines.append("### Priority Order")
    for idx, p in enumerate(papers[:5], start=1):
        level = "HIGH" if p.full_text_chars > 0 else "MEDIUM" if p.abstract else "LOW"
        lines.append(f"{idx}. **{p.title}** ({level} confidence)")
    lines.append("")

    # ========== 7. Risks and Gaps ==========
    lines.append("## 7. Risks and Gaps")
    lines.append("")
    lines.append("### Limitations")
    lines.append(f"- **arXiv preprints:** {sum(1 for p in papers if p.source == 'arxiv')} arXiv papers are unreviewed.")
    lines.append(f"- **Abstract-only evidence:** {len(abstract_only_papers)} papers lack full-text, limiting depth.")
    lines.append("- **Keyword search:** may miss papers with different terminology.")
    lines.append("- **Coverage bias:** OpenAlex coverage varies by academic field.")
    lines.append("")
    lines.append("### Missing Literature")
    if abstract_only_papers:
        lines.append("The following topics may need further investigation:")
        missing_themes = [t for t in themes if t not in [tk for p in papers[:10] for tk in (p.key_terms or [])]]
        if missing_themes:
            lines.append(f"- Related terms not well-covered: **{', '.join(missing_themes[:5])}**")
        else:
            lines.append("- Consider searching for specific method names or dataset references.")
    else:
        lines.append("- Full-text coverage is limited; deeper analysis may reveal additional insights.")
    lines.append("")

    # ========== 8. Follow-up Search Plan ==========
    lines.append("## 8. Follow-up Search Plan")
    lines.append("")
    lines.append("### Refined Keywords")
    suggested_terms = list(set(query_terms + themes[:5]))
    lines.append(f"Suggested search terms: **{', '.join(suggested_terms)}**")
    lines.append("")
    lines.append("### Additional Sources")
    lines.append("- Google Scholar for highly-cited papers on specific methods")
    lines.append("- Semantic Scholar for citation graph analysis")
    lines.append("- ACL Anthology for NLP-specific research")
    lines.append("- IEEE Xplore / ACM DL for engineering applications")
    lines.append("")
    lines.append("### Stopping Criteria")
    lines.append("- Evidence saturation: new papers show similar findings to existing ones")
    lines.append("- Key methods replicated: found multiple papers confirming core approaches")
    lines.append("- Confidence threshold: reached HIGH confidence for primary question")
    lines.append("")

    return "\n".join(lines)


def write_outputs(output_root: Path, report_md: str, papers: List[Paper], metadata: Dict) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "report.md").write_text(report_md, encoding="utf-8")
    (output_root / "papers.json").write_text(
        json.dumps([p.__dict__ for p in papers], ensure_ascii=False, indent=2), encoding="utf-8"
    )

def run_self_test() -> int:
    sample_q = "How can retrieval-augmented generation improve grounded question answering?"
    terms = extract_query_terms(sample_q)
    fake_papers = [
        Paper(
            source="openalex",
            source_id="W123",
            title="Retrieval-Augmented Generation for Knowledge-Intensive NLP",
            abstract="We study retrieval augmentation for open-domain question answering and generation.",
            published="2021",
            venue="NeurIPS",
            authors=["A", "B"],
            url="https://example.org/p1",
            doi="",
            citation_count=100,
        ),
        Paper(
            source="arxiv",
            source_id="http://arxiv.org/abs/1234.5678",
            title="A Survey on Grounded Question Answering",
            abstract="Grounding improves factual consistency in answer generation.",
            published="2024-01-10",
            venue="arXiv",
            authors=["C"],
            url="http://arxiv.org/abs/1234.5678",
            doi="",
            citation_count=0,
        ),
    ]
    ranked = enrich_papers(terms, fake_papers)
    report = build_markdown_report(
        question=sample_q,
        query_terms=terms,
        papers=ranked,
        openalex_count=1,
        arxiv_count=1,
        generated_at="2026-01-01T00:00:00Z",
        fulltext_top=10,
    )
    assert "Evidence Synthesis" in report
    assert ranked[0].relevance >= ranked[1].relevance
    print("Self-test passed: parser/scoring/report pipeline is healthy.")
    return 0


def main() -> int:
    args = parse_args()
    if args.self_test:
        return run_self_test()

    question = args.question.strip()
    if not question:
        raise ValueError("--question must not be empty")

    query_terms = extract_query_terms(question)
    search_query = " ".join(query_terms[:8]) if query_terms else question

    try:
        oa = fetch_openalex(search_query, max_results=args.openalex_top, timeout=args.timeout)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
        print(f"OpenAlex fetch failed: {exc}")
        oa = []

    try:
        ax = fetch_arxiv(search_query, max_results=args.arxiv_top, timeout=args.timeout)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ET.ParseError) as exc:
        print(f"arXiv fetch failed: {exc}")
        ax = []

    now_dt = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    now = now_dt.isoformat().replace("+00:00", "Z")
    timestamp = now_dt.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.output_dir) / f"paper-report-{timestamp}"

    papers = enrich_papers(query_terms, dedupe_papers(oa + ax))

    if not args.disable_fulltext and papers:
        hydrate_full_text(
            papers,
            top_n=min(args.fulltext_top, len(papers)),
            timeout=args.timeout,
            max_bytes=args.fulltext_max_bytes,
            fulltext_dir=out_dir / "fulltext",
        )
        papers = enrich_papers(query_terms, papers)

    report = build_markdown_report(
        question=question,
        query_terms=query_terms,
        papers=papers,
        openalex_count=len(oa),
        arxiv_count=len(ax),
        generated_at=now,
        fulltext_top=args.fulltext_top,
    )

    report_file = Path(args.report_file).expanduser() if args.report_file else Path.cwd() / f"paper-report-{timestamp}.md"
    if not report_file.is_absolute():
        report_file = Path.cwd() / report_file
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(report, encoding="utf-8")

    # Also save papers.json directly to working directory for easy access
    papers_file = Path.cwd() / f"papers-{timestamp}.json"
    papers_file.write_text(
        json.dumps([p.__dict__ for p in papers], ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    # Copy fulltext files to working directory if any exist
    fulltext_dir_cwd = Path.cwd() / "fulltext"
    if out_dir.exists():
        src_fulltext = out_dir / "fulltext"
        if src_fulltext.exists():
            fulltext_dir_cwd.mkdir(exist_ok=True)
            for f in src_fulltext.iterdir():
                if not (fulltext_dir_cwd / f.name).exists():
                    shutil.copy2(f, fulltext_dir_cwd / f.name)

    metadata = {
        "question": question,
        "query_terms": query_terms,
        "generated_at": now,
        "openalex_count": len(oa),
        "arxiv_count": len(ax),
        "final_count": len(papers),
        "output_dir": str(out_dir),
        "report_file": str(report_file),
        "papers_file": str(papers_file),
        "fulltext_dir": str(fulltext_dir_cwd) if fulltext_dir_cwd.exists() else None,
        "fulltext_attempted": not args.disable_fulltext,
        "fulltext_top": args.fulltext_top,
        "fulltext_downloaded": sum(1 for p in papers if p.full_text_available),
        "fulltext_parsed": sum(1 for p in papers if p.full_text_chars > 0),
        "pwd": os.getcwd(),
    }

    metadata_file = Path.cwd() / f"metadata-{timestamp}.json"
    metadata_file.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    write_outputs(out_dir, report, papers, metadata)

    print("Retrieval completed successfully!")
    print(f"Output directory: {out_dir}")
    print(f"Technical report: {report_file}")
    print(f"Papers data: {papers_file}")
    print(f"Metadata: {metadata_file}")
    print(f"Papers retrieved: {len(papers)}")
    print(f"Full-text downloaded: {sum(1 for p in papers if p.full_text_available)}")
    print(f"Full-text parsed: {sum(1 for p in papers if p.full_text_chars > 0)}")
    print("")
    print("Next step: Claude will analyze these papers and generate the final report.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
