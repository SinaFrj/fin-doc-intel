"""
Multi-task training loop for FinDocIntelModel.

Features:
  - Weighted loss: sentiment (CE) + risk (BCE)
  - Mixed-precision training (fp16) via torch.cuda.amp
  - Linear warmup + cosine LR decay
  - Early stopping on combined validation loss
  - Best-checkpoint saving
  - Per-epoch evaluation with F1 (macro) and AUC-ROC
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from transformers import DistilBertConfig, DistilBertTokenizerFast, get_linear_schedule_with_warmup

from training.config import Config
from training.dataset import MultiTaskDataset, RiskDataset, SentimentDataset
from training.model import FinDocIntelModel

logger = logging.getLogger(__name__)


class EarlyStopper:
    def __init__(self, patience: int = 3, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")

    def step(self, val_loss: float) -> bool:
        """Returns True if training should stop."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


def evaluate(
    model: FinDocIntelModel,
    dataloader: DataLoader,
    device: torch.device,
    sentiment_weight: float,
    risk_weight: float,
) -> dict[str, float]:
    model.eval()
    ce_loss_fn = nn.CrossEntropyLoss()
    bce_loss_fn = nn.BCEWithLogitsLoss()

    total_loss = 0.0
    all_sentiment_preds, all_sentiment_labels = [], []
    all_risk_preds, all_risk_labels = [], []
    n_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            sentiment_logits, risk_logits = model(input_ids, attention_mask)

            # Only compute loss for samples that have the relevant label
            task = batch["task"]
            loss = torch.tensor(0.0, device=device)

            if "sentiment_label" in batch:
                s_mask = [i for i, t in enumerate(task) if t == "sentiment"]
                if s_mask:
                    s_logits = sentiment_logits[s_mask]
                    s_labels = batch["sentiment_label"][s_mask].to(device)
                    loss += sentiment_weight * ce_loss_fn(s_logits, s_labels)
                    all_sentiment_preds.extend(s_logits.argmax(dim=-1).cpu().tolist())
                    all_sentiment_labels.extend(s_labels.cpu().tolist())

            if "risk_labels" in batch:
                r_mask = [i for i, t in enumerate(task) if t == "risk"]
                if r_mask:
                    r_logits = risk_logits[r_mask]
                    r_labels = batch["risk_labels"][r_mask].to(device)
                    loss += risk_weight * bce_loss_fn(r_logits, r_labels)
                    all_risk_preds.extend(torch.sigmoid(r_logits).cpu().tolist())
                    all_risk_labels.extend(r_labels.cpu().tolist())

            total_loss += loss.item()
            n_batches += 1

    metrics: dict[str, float] = {"val_loss": total_loss / max(n_batches, 1)}

    if all_sentiment_labels:
        metrics["sentiment_f1"] = f1_score(all_sentiment_labels, all_sentiment_preds, average="macro")

    if all_risk_labels:
        try:
            import numpy as np
            metrics["risk_auc"] = roc_auc_score(
                all_risk_labels, all_risk_preds, average="macro"
            )
        except ValueError:
            pass  # Some labels may have only one class in small eval sets

    return metrics


def train(cfg: Config) -> Path:
    """
    Run the full training pipeline.
    Returns the path to the best checkpoint directory.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training on %s", device)

    cfg.training.output_dir.mkdir(parents=True, exist_ok=True)

    # ── Tokenizer & Model ──────────────────────────────────────────────────
    tokenizer = DistilBertTokenizerFast.from_pretrained(cfg.model.backbone)
    bert_cfg = DistilBertConfig.from_pretrained(cfg.model.backbone)
    model = FinDocIntelModel(
        bert_cfg,
        num_sentiment_classes=cfg.model.num_sentiment_classes,
        num_risk_labels=len(cfg.model.risk_labels),
        dropout=cfg.model.dropout,
    )
    model.distilbert = model.distilbert.from_pretrained(cfg.model.backbone)
    model = model.to(device)

    # ── Datasets ───────────────────────────────────────────────────────────
    sentiment_train = SentimentDataset(
        cfg.data.processed_dir / "sentiment.parquet", tokenizer,
        cfg.data.max_seq_length, split="train",
        val_size=cfg.data.val_size, test_size=cfg.data.test_size,
    )
    sentiment_val = SentimentDataset(
        cfg.data.processed_dir / "sentiment.parquet", tokenizer,
        cfg.data.max_seq_length, split="val",
    )
    risk_train = RiskDataset(
        cfg.data.processed_dir / "risk.parquet", tokenizer,
        cfg.data.max_seq_length, split="train",
    )
    risk_val = RiskDataset(
        cfg.data.processed_dir / "risk.parquet", tokenizer,
        cfg.data.max_seq_length, split="val",
    )

    train_ds = MultiTaskDataset(sentiment_train, risk_train)
    val_ds = MultiTaskDataset(sentiment_val, risk_val)

    train_loader = DataLoader(train_ds, batch_size=cfg.training.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.training.eval_batch_size, shuffle=False, num_workers=2)

    # ── Optimiser & Scheduler ──────────────────────────────────────────────
    optimizer = AdamW(model.parameters(), lr=cfg.training.learning_rate, weight_decay=cfg.training.weight_decay)
    total_steps = len(train_loader) * cfg.training.num_epochs // cfg.training.gradient_accumulation_steps
    warmup_steps = int(total_steps * cfg.training.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    scaler = torch.cuda.amp.GradScaler(enabled=cfg.training.fp16)
    ce_loss_fn = nn.CrossEntropyLoss()
    bce_loss_fn = nn.BCEWithLogitsLoss()
    early_stopper = EarlyStopper(patience=cfg.training.early_stopping_patience)

    best_val_loss = float("inf")
    best_ckpt_dir = cfg.training.output_dir / "best"

    # ── Training Loop ──────────────────────────────────────────────────────
    for epoch in range(cfg.training.num_epochs):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            with torch.cuda.amp.autocast(enabled=cfg.training.fp16):
                sentiment_logits, risk_logits = model(input_ids, attention_mask)
                loss = torch.tensor(0.0, device=device)

                task = batch["task"]
                s_mask = [i for i, t in enumerate(task) if t == "sentiment"]
                r_mask = [i for i, t in enumerate(task) if t == "risk"]

                if s_mask and "sentiment_label" in batch:
                    s_labels = batch["sentiment_label"][s_mask].to(device)
                    loss += cfg.training.sentiment_loss_weight * ce_loss_fn(sentiment_logits[s_mask], s_labels)

                if r_mask and "risk_labels" in batch:
                    r_labels = batch["risk_labels"][r_mask].to(device)
                    loss += cfg.training.risk_loss_weight * bce_loss_fn(risk_logits[r_mask], r_labels)

                loss = loss / cfg.training.gradient_accumulation_steps

            scaler.scale(loss).backward()

            if (step + 1) % cfg.training.gradient_accumulation_steps == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

            running_loss += loss.item() * cfg.training.gradient_accumulation_steps

        train_loss = running_loss / len(train_loader)
        metrics = evaluate(model, val_loader, device, cfg.training.sentiment_loss_weight, cfg.training.risk_loss_weight)

        logger.info(
            "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | "
            "sentiment_f1=%.4f | risk_auc=%.4f",
            epoch + 1, cfg.training.num_epochs, train_loss,
            metrics["val_loss"], metrics.get("sentiment_f1", 0.0), metrics.get("risk_auc", 0.0),
        )

        if metrics["val_loss"] < best_val_loss:
            best_val_loss = metrics["val_loss"]
            model.save_pretrained(best_ckpt_dir)
            tokenizer.save_pretrained(best_ckpt_dir)
            logger.info("  ✓ New best checkpoint saved → %s", best_ckpt_dir)

        if early_stopper.step(metrics["val_loss"]):
            logger.info("Early stopping triggered at epoch %d.", epoch + 1)
            break

    logger.info("Training complete. Best val_loss=%.4f", best_val_loss)
    return best_ckpt_dir


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    cfg = Config()
    train(cfg)
