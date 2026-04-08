"""
Temporal network predictor.

Predicts (latency_t+1, packet_loss_t+1) from a sliding window of past
network state features using one of three models:

  linear      — Ridge regression baseline (sklearn)
  lstm        — 2-layer LSTM (PyTorch)
  transformer — Causal temporal transformer (PyTorch)

The predictor is trained online: it accumulates a warm-up buffer, then
trains once and fine-tunes every `retrain_interval` steps.
"""

from __future__ import annotations

import math
from collections import deque
from typing import List, Optional, Tuple

import numpy as np

# Torch is optional — graceful fallback to linear regression
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


# --------------------------------------------------------------------------
# Prediction output
# --------------------------------------------------------------------------

class PredictionResult:
    __slots__ = ("latency_ms", "packet_loss", "confidence")

    def __init__(self, latency_ms: float, packet_loss: float, confidence: float = 1.0):
        self.latency_ms = latency_ms
        self.packet_loss = packet_loss
        self.confidence = confidence  # 0–1; lower → predictor is uncertain

    def __repr__(self) -> str:
        return (
            f"PredictionResult(latency={self.latency_ms:.1f}ms, "
            f"loss={self.packet_loss:.3f}, conf={self.confidence:.2f})"
        )


# --------------------------------------------------------------------------
# PyTorch models
# --------------------------------------------------------------------------

if _TORCH_AVAILABLE:
    class _LSTMPredictor(nn.Module):
        def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, output_dim: int):
            super().__init__()
            self.lstm = nn.LSTM(
                input_dim, hidden_dim, num_layers,
                batch_first=True, dropout=0.1 if num_layers > 1 else 0.0
            )
            self.head = nn.Linear(hidden_dim, output_dim)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :])  # last timestep

    class _TransformerPredictor(nn.Module):
        def __init__(self, input_dim: int, d_model: int, nhead: int, num_layers: int, output_dim: int):
            super().__init__()
            self.proj = nn.Linear(input_dim, d_model)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
                dropout=0.1, batch_first=True
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
            self.head = nn.Linear(d_model, output_dim)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            x = self.proj(x)
            # Causal mask
            T = x.size(1)
            mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
            out = self.encoder(x, mask=mask)
            return self.head(out[:, -1, :])


# --------------------------------------------------------------------------
# Main predictor
# --------------------------------------------------------------------------

class NetworkPredictor:
    """
    Sliding-window temporal predictor. Supports 'linear', 'lstm', 'transformer'.
    Falls back to 'linear' if PyTorch is not available.
    """

    # feature indices in NetworkState.to_feature_vector()
    LATENCY_IDX = 0
    LOSS_IDX = 2

    def __init__(self, cfg: dict, input_dim: int, enabled: bool = True):
        self.cfg = cfg
        self.enabled = enabled
        self.window_size = cfg.get("window_size", 16)
        self.model_type = cfg.get("model_type", "lstm")
        self.hidden_dim = cfg.get("hidden_dim", 64)
        self.num_layers = cfg.get("num_layers", 2)
        self.train_steps = cfg.get("train_steps", 200)
        self.lr = cfg.get("learning_rate", 0.001)
        self.input_dim = input_dim
        self.output_dim = 2  # latency, packet_loss

        if not _TORCH_AVAILABLE and self.model_type in ("lstm", "transformer"):
            self.model_type = "linear"

        self._buffer: deque = deque(maxlen=self.window_size + 1)  # +1 for targets
        self._train_buffer: List[Tuple] = []  # (x_window, y_next)
        self._trained = False
        self._noise_std: float = 0.0  # set by FailureInjector

        # Running stats for normalisation
        self._feat_mean = np.zeros(input_dim)
        self._feat_std = np.ones(input_dim)
        self._n_obs = 0

        # Linear regression fallback (always available)
        self._lin_coef = np.zeros((self.output_dim, input_dim))
        self._lin_intercept = np.zeros(self.output_dim)

        # PyTorch model
        self._torch_model = None
        self._optimizer = None
        self._criterion = None
        if _TORCH_AVAILABLE and self.model_type in ("lstm", "transformer"):
            self._build_torch_model()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def observe(self, feature_vector: List[float]) -> None:
        """Feed the latest network state feature vector into the buffer."""
        fv = np.array(feature_vector, dtype=np.float32)
        # Add predictor noise if injected (failure scenario)
        if self._noise_std > 0.0:
            fv += np.random.normal(0, self._noise_std, fv.shape).astype(np.float32)
        self._buffer.append(fv)
        self._update_stats(fv)

        if len(self._buffer) == self._buffer.maxlen:
            x = np.stack(list(self._buffer)[:-1])  # (window_size, input_dim)
            y = self._buffer[-1][[self.LATENCY_IDX, self.LOSS_IDX]]
            self._train_buffer.append((x, y))

    def maybe_train(self) -> None:
        """Train / fine-tune once enough data is available."""
        if not self.enabled:
            return
        if len(self._train_buffer) < self.window_size:
            return
        if self.model_type == "linear":
            self._train_linear()
        elif _TORCH_AVAILABLE:
            self._train_torch(epochs=self.train_steps if not self._trained else 20)
        self._trained = True

    def predict(self) -> PredictionResult:
        """Return next-step prediction. Falls back to last-seen value if not trained."""
        if len(self._buffer) == 0:
            return PredictionResult(latency_ms=50.0, packet_loss=0.05)

        last = self._buffer[-1]
        if not self.enabled or not self._trained:
            return PredictionResult(
                latency_ms=float(last[self.LATENCY_IDX]),
                packet_loss=float(last[self.LOSS_IDX]),
                confidence=0.5,
            )

        if len(self._buffer) < self.window_size:
            # Pad with zeros
            pad = np.zeros((self.window_size - len(self._buffer), self.input_dim), dtype=np.float32)
            window = np.vstack([pad, np.stack(list(self._buffer))])
        else:
            window = np.stack(list(self._buffer)[-self.window_size:])

        window_norm = self._normalise(window)

        if self.model_type == "linear":
            flat = window_norm.flatten()
            if flat.shape[0] != self._lin_coef.shape[1]:
                # Feature dimension mismatch — use last value
                return PredictionResult(float(last[0]), float(last[2]), 0.5)
            pred = self._lin_coef @ flat + self._lin_intercept
        else:
            pred = self._predict_torch(window_norm)

        # Denormalise
        lat_pred = float(pred[0]) * self._feat_std[self.LATENCY_IDX] + self._feat_mean[self.LATENCY_IDX]
        loss_pred = float(pred[1]) * self._feat_std[self.LOSS_IDX] + self._feat_mean[self.LOSS_IDX]

        lat_pred = max(1.0, lat_pred)
        loss_pred = max(0.0, min(1.0, loss_pred))

        conf = 1.0 - min(1.0, self._noise_std / 50.0)
        return PredictionResult(latency_ms=lat_pred, packet_loss=loss_pred, confidence=conf)

    def set_noise(self, std: float) -> None:
        self._noise_std = std

    def clear_noise(self) -> None:
        self._noise_std = 0.0

    # ------------------------------------------------------------------
    # Training helpers
    # ------------------------------------------------------------------

    def _train_linear(self) -> None:
        Xs, Ys = [], []
        for x, y in self._train_buffer[-500:]:
            x_norm = self._normalise(x)
            Xs.append(x_norm.flatten())
            Ys.append(y)
        X = np.stack(Xs)
        Y = np.stack(Ys)

        # Normalise targets too
        y_mean = Y.mean(axis=0)
        y_std = Y.std(axis=0) + 1e-6
        Y_n = (Y - y_mean) / y_std

        # Ridge regression (closed form, lambda=1e-3)
        lam = 1e-3
        n, d = X.shape
        A = X.T @ X + lam * np.eye(d)
        try:
            self._lin_coef = np.linalg.solve(A, X.T @ Y_n).T
        except np.linalg.LinAlgError:
            self._lin_coef = np.zeros((self.output_dim, d))
        self._lin_intercept = np.zeros(self.output_dim)
        # Store target stats for denorm (absorbed into feat stats for simplicity)

    def _train_torch(self, epochs: int = 50) -> None:
        if not self._train_buffer or self._torch_model is None:
            return

        data = self._train_buffer[-2000:]
        Xs = np.stack([self._normalise(x) for x, _ in data]).astype(np.float32)
        Ys = np.stack([y for _, y in data]).astype(np.float32)

        # Normalise targets
        y_mean = Ys.mean(axis=0)
        y_std = Ys.std(axis=0) + 1e-6
        Ys_n = (Ys - y_mean) / y_std

        X_t = torch.from_numpy(Xs)
        Y_t = torch.from_numpy(Ys_n)

        self._torch_model.train()
        for _ in range(epochs):
            self._optimizer.zero_grad()
            pred = self._torch_model(X_t)
            loss = self._criterion(pred, Y_t)
            loss.backward()
            nn.utils.clip_grad_norm_(self._torch_model.parameters(), 1.0)
            self._optimizer.step()

        self._torch_y_mean = y_mean
        self._torch_y_std = y_std

    def _predict_torch(self, window_norm: np.ndarray) -> np.ndarray:
        self._torch_model.eval()
        x = torch.from_numpy(window_norm.astype(np.float32)).unsqueeze(0)
        with torch.no_grad():
            pred = self._torch_model(x).squeeze(0).numpy()
        y_mean = getattr(self, "_torch_y_mean", np.zeros(2))
        y_std = getattr(self, "_torch_y_std", np.ones(2))
        return pred * y_std + y_mean

    def _build_torch_model(self) -> None:
        if self.model_type == "lstm":
            self._torch_model = _LSTMPredictor(
                self.input_dim, self.hidden_dim, self.num_layers, self.output_dim
            )
        else:
            nhead = min(4, self.hidden_dim // 8) or 1
            d_model = max(nhead * 8, 32)
            self._torch_model = _TransformerPredictor(
                self.input_dim, d_model, nhead, self.num_layers, self.output_dim
            )
        self._optimizer = optim.Adam(self._torch_model.parameters(), lr=self.lr)
        self._criterion = nn.MSELoss()

    # ------------------------------------------------------------------
    # Normalisation
    # ------------------------------------------------------------------

    def _update_stats(self, fv: np.ndarray) -> None:
        self._n_obs += 1
        delta = fv - self._feat_mean
        self._feat_mean += delta / self._n_obs
        delta2 = fv - self._feat_mean
        # Welford online variance accumulation (simplified std update)
        if self._n_obs > 1:
            alpha = 0.01
            self._feat_std = (1 - alpha) * self._feat_std + alpha * np.abs(delta2) + 1e-6

    def _normalise(self, window: np.ndarray) -> np.ndarray:
        return (window - self._feat_mean) / (self._feat_std + 1e-6)
