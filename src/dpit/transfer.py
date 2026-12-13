from __future__ import annotations

import copy

import torch
import torch.nn as nn

from .models import DailyProcessTransformer, DailyYieldTransformer, STATE_NAMES


def freeze_all_but_last_encoder_block(model: DailyProcessTransformer) -> list[str]:
    """Expose only the final process-encoder block to annual yield gradients."""

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if not model.encoder.layers:
        raise ValueError("The process encoder contains no Transformer blocks.")
    for parameter in model.encoder.layers[-1].parameters():
        parameter.requires_grad_(True)
    final_norm = getattr(model.encoder, "norm", None)
    if final_norm is not None:
        for parameter in final_norm.parameters():
            parameter.requires_grad_(True)
    return [name for name, value in model.named_parameters() if value.requires_grad]


class ProcessRetainedYieldTransformer(nn.Module):
    """Annual yield model that retains source-domain process representations.

    The adaptive process encoder and the yield backbone receive only deployable
    weather, soil, and management features. A frozen reference encoder supplies
    a training-only alignment target. It is never called by ``predict``.
    """

    def __init__(
        self,
        yield_backbone: DailyYieldTransformer,
        pretrained_process_model: DailyProcessTransformer,
        *,
        adapter_hidden_dim: int = 64,
        adapter_dropout: float = 0.1,
        gate_max: float = 0.25,
        gate_initial_bias: float = -6.0,
    ) -> None:
        super().__init__()
        if not 0.0 <= gate_max <= 1.0:
            raise ValueError("gate_max must be within [0, 1].")
        self.yield_backbone = yield_backbone
        self.adaptive_process_model = copy.deepcopy(pretrained_process_model)
        self.reference_process_model = copy.deepcopy(pretrained_process_model)
        # The adaptive encoder mixes frozen eval blocks with a trainable final
        # block. That final block needs dense tensors for attention in training.
        self.adaptive_process_model.encoder.use_nested_tensor = False
        self.trainable_process_parameters = freeze_all_but_last_encoder_block(
            self.adaptive_process_model
        )
        for parameter in self.reference_process_model.parameters():
            parameter.requires_grad_(False)
        self.reference_process_model.eval()

        d_model = int(yield_backbone.daily_proj.out_features)
        base_width = d_model * 2
        process_width = d_model + len(STATE_NAMES)
        self.gate_max = float(gate_max)
        self.process_adapter = nn.Sequential(
            nn.LayerNorm(process_width),
            nn.Linear(process_width, adapter_hidden_dim),
            nn.GELU(),
            nn.Dropout(adapter_dropout),
            nn.Linear(adapter_hidden_dim, base_width),
        )
        self.gate = nn.Sequential(
            nn.LayerNorm(base_width * 2), nn.Linear(base_width * 2, base_width)
        )
        nn.init.normal_(self.process_adapter[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.process_adapter[-1].bias)
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, gate_initial_bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.reference_process_model.eval()
        self.adaptive_process_model.eval()
        if mode:
            self.adaptive_process_model.encoder.layers[-1].train(True)
            final_norm = getattr(self.adaptive_process_model.encoder, "norm", None)
            if final_norm is not None:
                final_norm.train(True)
        return self

    @staticmethod
    def _process_features(outputs: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([outputs["season_repr"], outputs["state_summary"]], dim=1)

    def predict(
        self,
        daily: torch.Tensor,
        static: torch.Tensor,
        sequence_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Deployable prediction path; no simulated states or reference encoder."""

        base = self.yield_backbone(
            daily, static, sequence_mask, return_features=True
        )
        process = self.adaptive_process_model(
            daily, static, sequence_mask, return_features=True
        )
        base_features = base["yield_features"]
        process_features = self._process_features(process)
        adapted = self.process_adapter(process_features)
        gate = self.gate_max * torch.sigmoid(
            self.gate(torch.cat([base_features.detach(), adapted], dim=1))
        )
        residual = gate * adapted
        return {
            "yield": self.yield_backbone.yield_head(base_features + residual),
            "baseline_yield": base["yield"],
            "attention": base["attention"],
            "gate": gate,
            "adapter_residual": residual,
            "adaptive_process_features": process_features,
            "adaptive_process_outputs": process,
        }

    def forward(
        self,
        daily: torch.Tensor,
        static: torch.Tensor,
        sequence_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        outputs = self.predict(daily, static, sequence_mask)
        with torch.no_grad():
            reference = self.reference_process_model(
                daily, static, sequence_mask, return_features=True
            )
        outputs["reference_process_features"] = self._process_features(reference)
        return outputs


def representation_alignment_loss(outputs: dict[str, torch.Tensor]) -> torch.Tensor:
    adaptive = outputs["adaptive_process_features"]
    reference = outputs["reference_process_features"]
    return torch.mean((adaptive - reference).square())
