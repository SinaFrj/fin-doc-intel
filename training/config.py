from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DataConfig:
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    max_seq_length: int = 512
    chunk_size: int = 256
    chunk_overlap: int = 64
    test_size: float = 0.15
    val_size: float = 0.15
    random_seed: int = 42


@dataclass
class ModelConfig:
    backbone: str = "distilbert-base-uncased"
    num_sentiment_classes: int = 3
    risk_labels: list = field(default_factory=lambda: [
        "liquidity_risk",
        "credit_risk",
        "market_risk",
        "operational_risk",
        "regulatory_risk",
    ])
    dropout: float = 0.1
    hidden_dim: int = 768


@dataclass
class TrainingConfig:
    output_dir: Path = Path("models/checkpoints")
    batch_size: int = 16
    eval_batch_size: int = 32
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    num_epochs: int = 5
    warmup_ratio: float = 0.1
    gradient_accumulation_steps: int = 2
    fp16: bool = True
    save_best_only: bool = True
    early_stopping_patience: int = 3
    sentiment_loss_weight: float = 0.6
    risk_loss_weight: float = 0.4


@dataclass
class ONNXConfig:
    output_dir: Path = Path("models/onnx")
    opset_version: int = 14
    quantize: bool = True
    dynamic_axes: bool = True


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    onnx: ONNXConfig = field(default_factory=ONNXConfig)
    project_name: str = "fin-doc-intel"
    experiment_name: str = "distilbert-multitask-v1"
