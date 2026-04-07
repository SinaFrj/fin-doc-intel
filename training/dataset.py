"""
PyTorch Dataset wrappers for multi-task fine-tuning.

Two datasets:
  - SentimentDataset  → single-label classification (3 classes)
  - RiskDataset       → multi-label classification (5 risk types)

A combined MultiTaskDataset samples from both, enabling joint training
on a shared DistilBERT backbone with two independent heads.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import DistilBertTokenizerFast

logger = logging.getLogger(__name__)

SENTIMENT_LABELS = {0: "negative", 1: "neutral", 2: "positive"}
RISK_LABEL_COLS = [
    "liquidity_risk",
    "credit_risk",
    "market_risk",
    "operational_risk",
    "regulatory_risk",
]


class SentimentDataset(Dataset):
    """FinancialPhraseBank sentiment dataset."""

    def __init__(
        self,
        parquet_path: Path,
        tokenizer: DistilBertTokenizerFast,
        max_length: int = 512,
        split: str = "train",
        val_size: float = 0.15,
        test_size: float = 0.15,
        random_seed: int = 42,
    ):
        df = pd.read_parquet(parquet_path)
        df = df.sample(frac=1, random_state=random_seed).reset_index(drop=True)

        n = len(df)
        n_test = int(n * test_size)
        n_val = int(n * val_size)

        if split == "test":
            df = df.iloc[:n_test]
        elif split == "val":
            df = df.iloc[n_test: n_test + n_val]
        else:
            df = df.iloc[n_test + n_val:]

        self.texts = df["text"].tolist()
        self.labels = df["sentiment"].tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "sentiment_label": torch.tensor(self.labels[idx], dtype=torch.long),
            "task": "sentiment",
        }


class RiskDataset(Dataset):
    """SEC filing risk-flag multi-label dataset."""

    def __init__(
        self,
        parquet_path: Path,
        tokenizer: DistilBertTokenizerFast,
        max_length: int = 512,
        split: str = "train",
        val_size: float = 0.15,
        test_size: float = 0.15,
        random_seed: int = 42,
    ):
        df = pd.read_parquet(parquet_path)
        df = df.sample(frac=1, random_state=random_seed).reset_index(drop=True)

        n = len(df)
        n_test = int(n * test_size)
        n_val = int(n * val_size)

        if split == "test":
            df = df.iloc[:n_test]
        elif split == "val":
            df = df.iloc[n_test: n_test + n_val]
        else:
            df = df.iloc[n_test + n_val:]

        self.texts = df["text"].tolist()
        self.labels = df[RISK_LABEL_COLS].values.astype("float32")
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "risk_labels": torch.tensor(self.labels[idx], dtype=torch.float),
            "task": "risk",
        }


class MultiTaskDataset(Dataset):
    """
    Interleaves SentimentDataset and RiskDataset samples.
    Even indices → sentiment, odd indices → risk.
    """

    def __init__(self, sentiment_ds: SentimentDataset, risk_ds: RiskDataset):
        self.sentiment_ds = sentiment_ds
        self.risk_ds = risk_ds

    def __len__(self) -> int:
        return len(self.sentiment_ds) + len(self.risk_ds)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if idx % 2 == 0:
            s_idx = (idx // 2) % len(self.sentiment_ds)
            return self.sentiment_ds[s_idx]
        else:
            r_idx = (idx // 2) % len(self.risk_ds)
            return self.risk_ds[r_idx]
