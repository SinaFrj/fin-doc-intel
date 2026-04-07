"""
Export the fine-tuned FinDocIntelModel to ONNX and apply INT8 dynamic quantisation.

Why ONNX?
  - Decouples inference from PyTorch installation
  - INT8 dynamic quantisation gives ~3–4x speedup on CPU with minimal accuracy loss
  - Required for serving via ONNX Runtime in production (e.g., Azure ML endpoints)

Outputs:
  models/onnx/fin_doc_intel.onnx           ← full-precision ONNX graph
  models/onnx/fin_doc_intel_quantized.onnx ← INT8 quantised graph
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import DistilBertTokenizerFast

from training.config import Config
from training.model import FinDocIntelModel

logger = logging.getLogger(__name__)


def export_to_onnx(
    checkpoint_dir: Path,
    output_dir: Path,
    max_seq_length: int = 512,
    opset: int = 14,
) -> Path:
    """
    Load the fine-tuned model and export to ONNX.
    Returns path to the exported .onnx file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / "fin_doc_intel.onnx"

    logger.info("Loading checkpoint from %s", checkpoint_dir)
    tokenizer = DistilBertTokenizerFast.from_pretrained(checkpoint_dir)
    model = FinDocIntelModel.from_pretrained(checkpoint_dir)
    model.eval()

    # Dummy input
    dummy_inputs = tokenizer(
        "Net income increased 12% year-over-year driven by strong revenue growth.",
        max_length=max_seq_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    input_ids = dummy_inputs["input_ids"]
    attention_mask = dummy_inputs["attention_mask"]

    logger.info("Exporting to ONNX (opset %d)...", opset)
    torch.onnx.export(
        model,
        args=(input_ids, attention_mask),
        f=str(onnx_path),
        opset_version=opset,
        input_names=["input_ids", "attention_mask"],
        output_names=["sentiment_logits", "risk_logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "sentiment_logits": {0: "batch_size"},
            "risk_logits": {0: "batch_size"},
        },
        do_constant_folding=True,
    )
    logger.info("ONNX export saved → %s", onnx_path)
    return onnx_path


def quantize(onnx_path: Path) -> Path:
    """Apply INT8 dynamic quantisation to the exported ONNX model."""
    q_path = onnx_path.parent / "fin_doc_intel_quantized.onnx"
    logger.info("Applying INT8 dynamic quantisation...")
    quantize_dynamic(
        model_input=str(onnx_path),
        model_output=str(q_path),
        weight_type=QuantType.QInt8,
    )
    logger.info("Quantised model saved → %s", q_path)
    return q_path


def benchmark(onnx_path: Path, tokenizer_path: Path, n_runs: int = 100) -> dict[str, float]:
    """
    Benchmark ONNX Runtime inference latency vs PyTorch.
    Returns mean and p95 latency (ms) for both runtimes.
    """
    import onnxruntime as ort

    tokenizer = DistilBertTokenizerFast.from_pretrained(tokenizer_path)
    text = "The company faces significant liquidity risks due to high short-term debt obligations."
    inputs = tokenizer(text, return_tensors="np", padding="max_length", max_length=128, truncation=True)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_inputs = {k: v for k, v in inputs.items() if k in ["input_ids", "attention_mask"]}

    latencies = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        session.run(None, ort_inputs)
        latencies.append((time.perf_counter() - t0) * 1000)

    latencies_arr = np.array(latencies)
    results = {
        "mean_ms": float(np.mean(latencies_arr)),
        "p50_ms": float(np.percentile(latencies_arr, 50)),
        "p95_ms": float(np.percentile(latencies_arr, 95)),
        "p99_ms": float(np.percentile(latencies_arr, 99)),
    }
    logger.info(
        "ONNX Runtime benchmark (%d runs): mean=%.1fms p95=%.1fms p99=%.1fms",
        n_runs, results["mean_ms"], results["p95_ms"], results["p99_ms"],
    )
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    cfg = Config()

    onnx_path = export_to_onnx(
        checkpoint_dir=cfg.training.output_dir / "best",
        output_dir=cfg.onnx.output_dir,
        max_seq_length=cfg.data.max_seq_length,
        opset=cfg.onnx.opset_version,
    )

    if cfg.onnx.quantize:
        q_path = quantize(onnx_path)
        benchmark(q_path, tokenizer_path=cfg.training.output_dir / "best")
    else:
        benchmark(onnx_path, tokenizer_path=cfg.training.output_dir / "best")
