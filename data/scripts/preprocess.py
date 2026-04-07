"""
Preprocess raw SEC filings into labeled training chunks.

Steps:
  1. Strip HTML/XBRL boilerplate from raw filing text.
  2. Extract semantically meaningful sections (Risk Factors, MD&A, etc.).
  3. Sliding-window chunk each section.
  4. Merge with FinancialPhraseBank sentiment labels.
  5. Auto-label risk chunks using keyword heuristics (silver labels).
  6. Serialize to Parquet for fast DataLoader access.
"""

import json
import logging
import re
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup
from datasets import load_dataset

logger = logging.getLogger(__name__)

# ── Section header patterns found in 10-K filings ──────────────────────────
SECTION_PATTERNS = {
    "risk_factors": re.compile(
        r"item\s+1a[\.\s].*?risk\s+factors", re.IGNORECASE
    ),
    "mda": re.compile(
        r"item\s+7[\.\s].*?management.{0,10}discussion", re.IGNORECASE
    ),
    "financial_statements": re.compile(
        r"item\s+8[\.\s].*?financial\s+statements", re.IGNORECASE
    ),
    "quantitative_disclosures": re.compile(
        r"item\s+7a[\.\s].*?quantitative", re.IGNORECASE
    ),
}

# ── Risk keyword taxonomy for silver-labelling ──────────────────────────────
RISK_KEYWORDS: dict[str, list[str]] = {
    "liquidity_risk": [
        "liquidity", "cash flow", "working capital", "credit facility",
        "revolving credit", "debt covenant", "insolvency",
    ],
    "credit_risk": [
        "credit risk", "counterparty", "default", "credit loss",
        "allowance for loan", "non-performing", "charge-off",
    ],
    "market_risk": [
        "market risk", "interest rate", "foreign exchange", "fx risk",
        "commodity price", "equity price", "volatility",
    ],
    "operational_risk": [
        "operational risk", "cyber", "data breach", "system failure",
        "supply chain", "key personnel", "fraud",
    ],
    "regulatory_risk": [
        "regulatory", "compliance", "sec investigation", "litigation",
        "legal proceedings", "antitrust", "gdpr", "basel",
    ],
}


def strip_html(text: str) -> str:
    """Remove HTML tags and normalise whitespace."""
    soup = BeautifulSoup(text, "lxml")
    for tag in soup(["script", "style", "table"]):
        tag.decompose()
    clean = soup.get_text(separator=" ")
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean


def extract_section(text: str, section_key: str) -> str:
    """
    Extract a named section from a filing.
    Returns the text between the matched header and the next Item header.
    """
    pattern = SECTION_PATTERNS.get(section_key)
    if pattern is None:
        raise ValueError(f"Unknown section: {section_key}")

    match = pattern.search(text)
    if not match:
        return ""

    start = match.end()
    # Find the next Item header
    next_item = re.search(r"\bitem\s+\d+[a-z]?\b", text[start:], re.IGNORECASE)
    end = start + next_item.start() if next_item else start + 8_000
    return text[start:end].strip()


def sliding_window_chunks(
    text: str,
    chunk_size: int = 256,
    overlap: int = 64,
    tokenizer=None,
) -> list[str]:
    """
    Split text into overlapping word-level chunks.
    If a tokenizer is provided, chunk by token count instead.
    """
    if tokenizer is not None:
        tokens = tokenizer.tokenize(text)
        chunks = []
        for i in range(0, len(tokens), chunk_size - overlap):
            chunk_tokens = tokens[i: i + chunk_size]
            chunks.append(tokenizer.convert_tokens_to_string(chunk_tokens))
            if i + chunk_size >= len(tokens):
                break
        return chunks

    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i: i + chunk_size])
        chunks.append(chunk)
        if i + chunk_size >= len(words):
            break
    return chunks


def silver_label_risks(text: str) -> dict[str, int]:
    """
    Assign binary risk labels based on keyword presence.
    Returns {risk_type: 0|1}.
    """
    text_lower = text.lower()
    return {
        risk: int(any(kw in text_lower for kw in keywords))
        for risk, keywords in RISK_KEYWORDS.items()
    }


def build_risk_dataset(raw_dir: Path, chunk_size: int = 256, overlap: int = 64) -> pd.DataFrame:
    """
    Build risk-labelled dataset from fetched SEC filings.
    Returns a DataFrame with columns: text, liquidity_risk, credit_risk, ...
    """
    index_path = raw_dir / "index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Filing index not found at {index_path}. Run fetch_edgar.py first.")

    index = json.loads(index_path.read_text())
    rows = []

    for meta in index:
        cik = meta["cik"]
        accession = meta["accession"]
        doc = meta["primary_doc"]
        text_path = raw_dir / f"{cik}_{accession}_{doc}.txt"

        if not text_path.exists():
            logger.warning("Missing text file: %s", text_path)
            continue

        raw = text_path.read_text(encoding="utf-8", errors="replace")
        clean = strip_html(raw)

        for section_key in ["risk_factors", "mda"]:
            section_text = extract_section(clean, section_key)
            if not section_text:
                continue

            chunks = sliding_window_chunks(section_text, chunk_size, overlap)
            for chunk in chunks:
                if len(chunk.split()) < 20:  # skip very short chunks
                    continue
                labels = silver_label_risks(chunk)
                rows.append({
                    "text": chunk,
                    "ticker": meta.get("ticker", ""),
                    "form": meta.get("form", ""),
                    "date": meta.get("date", ""),
                    "section": section_key,
                    **labels,
                })

    return pd.DataFrame(rows)


def build_sentiment_dataset() -> pd.DataFrame:
    """
    Load FinancialPhraseBank from HuggingFace and standardise columns.

    Labels: 0=negative, 1=neutral, 2=positive
    """
    ds = load_dataset("financial_phrasebank", "sentences_allagree", trust_remote_code=True)
    df = ds["train"].to_pandas()
    df = df.rename(columns={"sentence": "text", "label": "sentiment"})
    df["source"] = "financial_phrasebank"
    return df[["text", "sentiment", "source"]]


def preprocess_all(
    raw_dir: Path,
    processed_dir: Path,
    chunk_size: int = 256,
    overlap: int = 64,
) -> None:
    """Run full preprocessing pipeline and save Parquet files."""
    processed_dir.mkdir(parents=True, exist_ok=True)

    # ── Sentiment ──────────────────────────────────────────────────────────
    logger.info("Building sentiment dataset from FinancialPhraseBank...")
    sentiment_df = build_sentiment_dataset()
    out = processed_dir / "sentiment.parquet"
    sentiment_df.to_parquet(out, index=False)
    logger.info("Saved %d sentiment samples → %s", len(sentiment_df), out)

    # ── Risk ───────────────────────────────────────────────────────────────
    logger.info("Building risk dataset from SEC filings...")
    try:
        risk_df = build_risk_dataset(raw_dir, chunk_size, overlap)
        out = processed_dir / "risk.parquet"
        risk_df.to_parquet(out, index=False)
        logger.info("Saved %d risk chunks → %s", len(risk_df), out)
    except FileNotFoundError as e:
        logger.warning("Skipping risk dataset: %s", e)

    logger.info("Preprocessing complete.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    preprocess_all(
        raw_dir=Path("data/raw"),
        processed_dir=Path("data/processed"),
        chunk_size=256,
        overlap=64,
    )
