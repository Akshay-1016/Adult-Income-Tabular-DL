from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
import torch.nn as nn


@dataclass
class ModelConfig:
    cat_cardinalities: List[int]   # e.g. [n_workclass, n_education, ...]
    num_numeric: int               # number of numeric columns
    emb_dim_max: int = 32          # cap embedding size
    hidden_sizes: List[int] = None
    dropout: float = 0.2

    def __post_init__(self):
        if self.hidden_sizes is None:
            self.hidden_sizes = [128, 64]


def _default_emb_dim(cardinality: int, emb_dim_max: int) -> int:
    """
    A common heuristic: embedding_dim = min(emb_dim_max, round(sqrt(cardinality)) + 1)
    """
    return int(min(emb_dim_max, round(cardinality ** 0.5) + 1))


class TabularIncomeNet(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()

        self.cfg = cfg

        # Embedding layers for each categorical column
        self.emb_layers = nn.ModuleList()
        emb_dims = []
        for card in cfg.cat_cardinalities:
            dim = _default_emb_dim(card, cfg.emb_dim_max)
            emb_dims.append(dim)
            self.emb_layers.append(nn.Embedding(num_embeddings=card, embedding_dim=dim))

        self.emb_out_dim = sum(emb_dims)
        mlp_in = self.emb_out_dim + cfg.num_numeric

        layers = []
        in_dim = mlp_in
        for h in cfg.hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(cfg.dropout))
            in_dim = h

        # Output: 1 logit (use BCEWithLogitsLoss)
        layers.append(nn.Linear(in_dim, 1))

        self.mlp = nn.Sequential(*layers)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        """
        x_num: [B, num_numeric] float
        x_cat: [B, num_cat] long
        returns: logits [B]
        """
        embs = []
        for i, emb in enumerate(self.emb_layers):
            embs.append(emb(x_cat[:, i]))
        x = torch.cat(embs + [x_num], dim=1)
        logits = self.mlp(x).squeeze(1)
        return logits


if __name__ == "__main__":
    # quick sanity test
    cfg = ModelConfig(cat_cardinalities=[10, 20, 5], num_numeric=6)
    model = TabularIncomeNet(cfg)

    x_num = torch.randn(4, 6)
    x_cat = torch.randint(0, 10, (4, 3))
    out = model(x_num, x_cat)
    print("OK", out.shape)  # should be torch.Size([4])