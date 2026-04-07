"""
Multi-task DistilBERT model for financial document understanding.

Architecture:
  - Shared DistilBERT backbone (6 transformer layers, 768-dim hidden)
  - Sentiment head: 768 → 256 → 3  (cross-entropy)
  - Risk head:      768 → 256 → 5  (binary cross-entropy per label)

The model is trained jointly with a weighted sum of both losses.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import DistilBertModel, DistilBertPreTrainedModel
from transformers.modeling_outputs import BaseModelOutput


class FinDocIntelModel(DistilBertPreTrainedModel):
    """Multi-task DistilBERT: sentiment classification + risk flag detection."""

    def __init__(self, config, num_sentiment_classes: int = 3, num_risk_labels: int = 5, dropout: float = 0.1):
        super().__init__(config)
        self.distilbert = DistilBertModel(config)
        self.dropout = nn.Dropout(dropout)

        hidden = config.dim  # 768 for distilbert-base

        # Shared feature projection
        self.shared_proj = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Sentiment head
        self.sentiment_head = nn.Sequential(
            nn.Linear(hidden, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_sentiment_classes),
        )

        # Risk multi-label head
        self.risk_head = nn.Sequential(
            nn.Linear(hidden, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_risk_labels),
        )

        self.post_init()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            sentiment_logits: (batch, num_sentiment_classes)
            risk_logits:      (batch, num_risk_labels)  — raw (pre-sigmoid)
        """
        outputs: BaseModelOutput = self.distilbert(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        # CLS token representation
        cls = outputs.last_hidden_state[:, 0, :]
        cls = self.dropout(cls)
        shared = self.shared_proj(cls)

        sentiment_logits = self.sentiment_head(shared)
        risk_logits = self.risk_head(shared)

        return sentiment_logits, risk_logits
