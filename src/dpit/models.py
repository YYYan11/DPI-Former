from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


STATE_NAMES = ("soil_water", "et", "water_sufficiency", "biomass", "lai")


class SinusoidalPositionEncoding(nn.Module):
    """Deterministic temporal encoding for daily sequences."""

    def __init__(self, d_model: int, max_len: int = 366) -> None:
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        frequency = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10_000.0) / d_model)
        )
        encoding = torch.zeros(max_len, d_model, dtype=torch.float32)
        encoding[:, 0::2] = torch.sin(position * frequency)
        encoding[:, 1::2] = torch.cos(position * frequency[: encoding[:, 1::2].shape[1]])
        self.register_buffer("encoding", encoding.unsqueeze(0), persistent=False)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if values.shape[1] > self.encoding.shape[1]:
            raise ValueError("Sequence length exceeds the configured positional encoding.")
        return values + self.encoding[:, : values.shape[1]].to(values)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    weight = mask.to(values.dtype)
    return (values * weight).sum(dim=dim) / weight.sum(dim=dim).clamp_min(1.0)


def _last_valid(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    time = torch.arange(values.shape[1], device=values.device).view(1, -1)
    index = (time * mask.to(time.dtype)).max(dim=1).values.long()
    return values.gather(1, index.unsqueeze(1)).squeeze(1)


class PhysicalStateTransform(nn.Module):
    """Map unconstrained outputs to non-negative states and a bounded water factor."""

    def __init__(self, state_mean: torch.Tensor, state_std: torch.Tensor) -> None:
        super().__init__()
        mean = torch.as_tensor(state_mean, dtype=torch.float32)
        std = torch.as_tensor(state_std, dtype=torch.float32)
        if mean.numel() != len(STATE_NAMES) or std.numel() != len(STATE_NAMES):
            raise ValueError(f"Expected {len(STATE_NAMES)} state scaling values.")
        self.register_buffer("state_mean", mean)
        self.register_buffer("state_std", std.clamp_min(1e-6))
        water_mean = mean[2].clamp(1e-4, 1.0 - 1e-4)
        self.register_buffer("water_logit_mean", torch.logit(water_mean))

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        soil_water = F.softplus(raw[..., 0] * self.state_std[0] + self.state_mean[0])
        et = F.softplus(raw[..., 1] * self.state_std[1] + self.state_mean[1])
        water_sufficiency = torch.sigmoid(raw[..., 2] + self.water_logit_mean)
        biomass = F.softplus(raw[..., 3] * self.state_std[3] + self.state_mean[3])
        lai = F.softplus(raw[..., 4] * self.state_std[4] + self.state_mean[4])
        return torch.stack(
            [soil_water, et, water_sufficiency, biomass, lai], dim=-1
        )

    def normalize(self, states: torch.Tensor) -> torch.Tensor:
        return (states - self.state_mean) / self.state_std


class _DailyEncoder(nn.Module):
    def __init__(
        self,
        daily_dim: int,
        static_dim: int,
        *,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
        max_len: int,
    ) -> None:
        super().__init__()
        self.daily_proj = nn.Linear(daily_dim, d_model)
        self.static_proj = nn.Sequential(
            nn.Linear(static_dim, d_model), nn.GELU(), nn.LayerNorm(d_model)
        )
        self.positional = SinusoidalPositionEncoding(d_model=d_model, max_len=max_len)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.attention_score = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def encode(
        self,
        daily: torch.Tensor,
        static: torch.Tensor,
        sequence_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        static_context = self.static_proj(static)
        hidden = self.daily_proj(daily) + static_context.unsqueeze(1)
        if sequence_mask is None:
            sequence_mask = torch.ones(
                hidden.shape[:2], dtype=torch.bool, device=hidden.device
            )
        valid = sequence_mask.bool()
        if not torch.all(valid.any(dim=1)):
            raise ValueError("Every sequence must contain at least one valid day.")
        hidden = self.encoder(
            self.positional(hidden), src_key_padding_mask=~valid
        )
        scores = self.attention_score(hidden).squeeze(-1).masked_fill(~valid, -1e9)
        attention = torch.softmax(scores, dim=1) * valid.to(hidden.dtype)
        attention = attention / attention.sum(dim=1, keepdim=True).clamp_min(1e-8)
        season_repr = torch.sum(hidden * attention.unsqueeze(-1), dim=1)
        return hidden, static_context, attention, season_repr


class DailyYieldTransformer(_DailyEncoder):
    """State-free Transformer used as the annual yield backbone and control model."""

    def __init__(
        self,
        daily_dim: int,
        static_dim: int,
        *,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.2,
        max_len: int = 366,
    ) -> None:
        super().__init__(
            daily_dim,
            static_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_len=max_len,
        )
        self.yield_head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        daily: torch.Tensor,
        static: torch.Tensor,
        sequence_mask: torch.Tensor | None = None,
        *,
        return_features: bool = False,
    ) -> dict[str, torch.Tensor]:
        hidden, static_context, attention, season_repr = self.encode(
            daily, static, sequence_mask
        )
        yield_features = torch.cat([season_repr, static_context], dim=1)
        result = {"yield": self.yield_head(yield_features), "attention": attention}
        if return_features:
            result.update(
                hidden=hidden,
                season_repr=season_repr,
                static_context=static_context,
                yield_features=yield_features,
            )
        return result


class DailyProcessTransformer(_DailyEncoder):
    """Daily Transformer with five process-state heads and an auxiliary yield head."""

    def __init__(
        self,
        daily_dim: int,
        static_dim: int,
        state_mean: torch.Tensor,
        state_std: torch.Tensor,
        *,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.2,
        max_len: int = 366,
    ) -> None:
        super().__init__(
            daily_dim,
            static_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_len=max_len,
        )
        self.state_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, len(STATE_NAMES)),
        )
        self.state_transform = PhysicalStateTransform(state_mean, state_std)
        self.yield_head = nn.Sequential(
            nn.LayerNorm(d_model * 2 + len(STATE_NAMES)),
            nn.Linear(d_model * 2 + len(STATE_NAMES), d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        nn.init.normal_(self.state_head[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.state_head[-1].bias)

    def forward(
        self,
        daily: torch.Tensor,
        static: torch.Tensor,
        sequence_mask: torch.Tensor | None = None,
        *,
        return_features: bool = False,
    ) -> dict[str, torch.Tensor]:
        hidden, static_context, attention, season_repr = self.encode(
            daily, static, sequence_mask
        )
        valid = (
            sequence_mask.bool()
            if sequence_mask is not None
            else torch.ones(hidden.shape[:2], dtype=torch.bool, device=hidden.device)
        )
        states = self.state_transform(self.state_head(hidden))
        normalized_states = self.state_transform.normalize(states)
        state_summary = torch.stack(
            [
                _last_valid(normalized_states[..., 0], valid),
                _masked_mean(normalized_states[..., 1], valid, dim=1),
                _masked_mean(normalized_states[..., 2], valid, dim=1),
                _last_valid(normalized_states[..., 3], valid),
                normalized_states[..., 4].masked_fill(~valid, -1e9).max(dim=1).values,
            ],
            dim=1,
        )
        yield_features = torch.cat(
            [season_repr, static_context, state_summary], dim=1
        )
        result = {
            "yield": self.yield_head(yield_features),
            "states": states,
            "attention": attention,
        }
        if return_features:
            result.update(
                hidden=hidden,
                season_repr=season_repr,
                static_context=static_context,
                state_summary=state_summary,
                yield_features=yield_features,
            )
        return result
