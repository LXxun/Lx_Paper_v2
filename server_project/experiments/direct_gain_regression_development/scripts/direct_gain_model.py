"""Fixed-diagnostician signed candidate-gain regression (DIME-inspired).

This is an adaptation, not a reproduction of DIME. The two-hidden-layer
tabular MLP follows the audited official implementation's 128/ReLU/dropout
configuration; the input, signed regression target, and unconstrained output
are specific to the frozen EXP-012 comparison. No diagnostician is contained
in this module and no diagnostician parameter is optimized.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class DirectGainRegressor(nn.Module):
    """Map observed values, observation mask, and posterior to signed gains.

    The raw output is in units of sqrt(s2), where s2 is the positive scalar
    frozen from all EXP-012 training states. Multiplying by sqrt(s2) returns
    log-score gain in nats. This rescaling preserves the weighted MSE
    objective up to a positive constant; no clipping or output activation is
    applied. Expected TEP dimensions are 41 + 41 + 28 -> 41.
    """

    def __init__(self, channels: int = 41, classes: int = 28,
                 width: int = 128, dropout: float = 0.3):
        super().__init__()
        self.channels = int(channels)
        self.classes = int(classes)
        self.width = int(width)
        self.dropout = float(dropout)
        self.network = nn.Sequential(
            nn.Linear(2 * self.channels + self.classes, self.width),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.width, self.width),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.width, self.channels),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != 2 * self.channels + self.classes:
            raise ValueError("Expected a two-dimensional observed-state feature matrix")
        return self.network(features)

    def gains(self, features: torch.Tensor, s2: float) -> torch.Tensor:
        if not np.isfinite(s2) or s2 <= 0:
            raise ValueError("s2 must be a positive, finite frozen training scalar")
        return self(features) * float(np.sqrt(s2))


def candidate_mse_torch(prediction: torch.Tensor, target: torch.Tensor,
                        candidate_mask: torch.Tensor) -> torch.Tensor:
    """Per-state MSE across legal candidates only, without NaN propagation."""
    if prediction.shape != target.shape or prediction.shape != candidate_mask.shape:
        raise ValueError("Prediction, target, and candidate mask shapes must agree")
    counts = candidate_mask.sum(dim=1)
    if not bool(torch.all(counts > 0)):
        raise ValueError("Every state must have at least one legal candidate")
    # Mask before subtracting: target entries outside the candidate set are NaN.
    difference = torch.where(candidate_mask, prediction, 0.0) - torch.where(
        candidate_mask, target, 0.0
    )
    return difference.square().sum(dim=1) / counts


def legal_argmax(prediction: np.ndarray, candidate_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return deterministic channel-index-tiebroken actions and masked scores."""
    prediction = np.asarray(prediction, dtype=np.float64)
    candidate_mask = np.asarray(candidate_mask, dtype=bool)
    if prediction.shape != candidate_mask.shape or not candidate_mask.any(axis=1).all():
        raise ValueError("Invalid candidate mask")
    if not np.isfinite(prediction[candidate_mask]).all():
        raise ValueError("Legal candidate predictions must be finite")
    scores = np.where(candidate_mask, prediction, -np.inf)
    selected = np.argmax(scores, axis=1)
    return selected, scores
