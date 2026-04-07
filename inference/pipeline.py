"""
Production inference pipeline.

Supports two backends:
  - "pytorch"  → loads the fine-tuned FinDocIntelModel checkpoint
  - "onnx"     → loads the quantised ONNX Runtime session (default, faster)

Usage:
    pipeline = InferencePipeline.from_config(cfg)
    result = pipeline.analyze("Revenue declined 8% as macro headwinds intensified.")
    # → DocumentInsights(sentiment=..., risk_flags=..., ...)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from scipy.special import softmax, expit  # expit = sigmoid
from transformers import DistilBertTokenizerFast

logger = logging.getLogger(__name__)

SENTIMENT_MAP = {0: "negative", 1: "neutral", 2: "positive"}
RISK_LABEL_NAMES = [
    "liquidity_risk",
    "credit_risk",
    "market_risk",
    "operational_risk",
    "regulatory_risk",
]
RISK_THRESHOLD = 0.5


@dataclass
class ChunkInsight:
    text: str
    sentiment: str
    sentiment_confidence: float
    risk_flags: list[str]
    risk_scores: dict[str, float]


@dataclass
class DocumentInsights:
    overall_sentiment: str
    sentiment_distribution: dict[str, float]
    risk_flags: list[str]
    risk_scores: dict[str, float]
    chunk_insights: list[ChunkInsight]
    num_chunks: int
    model_backend: str


class OnnxBackend:
    def __init__(self, model_path: Path, tokenizer_path: Path, max_length: int = 512):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.tokenizer = DistilBertTokenizerFast.from_pretrained(tokenizer_path)
        self.max_length = max_length

    def predict(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        enc = self.tokenizer(
            texts,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="np",
        )
        outputs = self.session.run(
            ["sentiment_logits", "risk_logits"],
            {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]},
        )
        return outputs[0], outputs[1]


class PytorchBackend:
    def __init__(self, checkpoint_dir: Path, max_length: int = 512):
        from training.model import FinDocIntelModel
        self.model = FinDocIntelModel.from_pretrained(checkpoint_dir)
        self.model.eval()
        self.tokenizer = DistilBertTokenizerFast.from_pretrained(checkpoint_dir)
        self.max_length = max_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def predict(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        enc = self.tokenizer(
            texts,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            s_logits, r_logits = self.model(
                enc["input_ids"].to(self.device),
                enc["attention_mask"].to(self.device),
            )
        return s_logits.cpu().numpy(), r_logits.cpu().numpy()


class InferencePipeline:
    """
    High-level pipeline: raw text → DocumentInsights.
    Handles chunking internally so callers pass full documents.
    """

    def __init__(
        self,
        backend: OnnxBackend | PytorchBackend,
        chunk_size: int = 256,
        overlap: int = 64,
        batch_size: int = 16,
    ):
        self.backend = backend
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.batch_size = batch_size
        self._backend_name = "onnx" if isinstance(backend, OnnxBackend) else "pytorch"

    @classmethod
    def from_config(cls, cfg, backend: Literal["onnx", "pytorch"] = "onnx") -> "InferencePipeline":
        if backend == "onnx":
            onnx_path = cfg.onnx.output_dir / "fin_doc_intel_quantized.onnx"
            if not onnx_path.exists():
                onnx_path = cfg.onnx.output_dir / "fin_doc_intel.onnx"
            b = OnnxBackend(onnx_path, cfg.training.output_dir / "best", cfg.data.max_seq_length)
        else:
            b = PytorchBackend(cfg.training.output_dir / "best", cfg.data.max_seq_length)
        return cls(b, cfg.data.chunk_size, cfg.data.chunk_overlap)

    def _chunk(self, text: str) -> list[str]:
        words = text.split()
        if len(words) <= self.chunk_size:
            return [text]
        chunks = []
        for i in range(0, len(words), self.chunk_size - self.overlap):
            chunks.append(" ".join(words[i: i + self.chunk_size]))
            if i + self.chunk_size >= len(words):
                break
        return chunks

    def analyze(self, text: str) -> DocumentInsights:
        chunks = self._chunk(text)

        all_s_logits, all_r_logits = [], []
        for i in range(0, len(chunks), self.batch_size):
            batch = chunks[i: i + self.batch_size]
            s_log, r_log = self.backend.predict(batch)
            all_s_logits.append(s_log)
            all_r_logits.append(r_log)

        s_logits = np.vstack(all_s_logits)
        r_logits = np.vstack(all_r_logits)

        s_probs = softmax(s_logits, axis=-1)        # (n_chunks, 3)
        r_probs = expit(r_logits)                   # (n_chunks, 5)

        chunk_insights = []
        for i, chunk in enumerate(chunks):
            s_label = SENTIMENT_MAP[int(np.argmax(s_probs[i]))]
            s_conf = float(np.max(s_probs[i]))
            risk_scores = {name: float(r_probs[i, j]) for j, name in enumerate(RISK_LABEL_NAMES)}
            risk_flags = [k for k, v in risk_scores.items() if v >= RISK_THRESHOLD]
            chunk_insights.append(ChunkInsight(
                text=chunk[:120] + "..." if len(chunk) > 120 else chunk,
                sentiment=s_label,
                sentiment_confidence=s_conf,
                risk_flags=risk_flags,
                risk_scores=risk_scores,
            ))

        # Aggregate
        mean_s_probs = s_probs.mean(axis=0)
        overall_sentiment = SENTIMENT_MAP[int(np.argmax(mean_s_probs))]
        sentiment_dist = {SENTIMENT_MAP[i]: float(mean_s_probs[i]) for i in range(3)}

        mean_r_probs = r_probs.mean(axis=0)
        agg_risk_scores = {name: float(mean_r_probs[j]) for j, name in enumerate(RISK_LABEL_NAMES)}
        agg_risk_flags = [k for k, v in agg_risk_scores.items() if v >= RISK_THRESHOLD]

        return DocumentInsights(
            overall_sentiment=overall_sentiment,
            sentiment_distribution=sentiment_dist,
            risk_flags=agg_risk_flags,
            risk_scores=agg_risk_scores,
            chunk_insights=chunk_insights,
            num_chunks=len(chunks),
            model_backend=self._backend_name,
        )
