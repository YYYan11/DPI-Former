from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .models import STATE_NAMES


STAGE_NAMES = ("seedling", "squaring", "flowering_boll", "boll_opening")
FLUX_NAMES = (
    "rainfall",
    "irrigation",
    "runoff_prior",
    "drainage_prior",
    "et_potential",
    "solar_radiation",
)


@dataclass(frozen=True)
class GrowthPrior:
    """Stage-specific crop-growth prior used by the differentiable residual."""

    stage_rue: tuple[float, float, float, float]
    stage_senescence: tuple[float, float, float, float]
    extinction_k: float


@dataclass(frozen=True)
class DailyLossWeights:
    yield_data: float = 1.0
    state: float = 1.0
    water_balance: float = 0.1
    et_bounds: float = 0.1
    growth: float = 0.1


def _weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


def daily_process_components(
    outputs: dict[str, torch.Tensor],
    *,
    yield_target: torch.Tensor,
    state_target: torch.Tensor,
    state_mask: torch.Tensor,
    state_confidence: torch.Tensor,
    state_std: torch.Tensor,
    fluxes: torch.Tensor,
    flux_mask: torch.Tensor,
    stage_index: torch.Tensor,
    stage_mask: torch.Tensor,
    growth_prior: GrowthPrior,
    stage_weights: torch.Tensor,
    water_scale_mm: float = 50.0,
    et_scale_mm: float = 10.0,
    biomass_scale_kg_ha: float = 100.0,
) -> dict[str, torch.Tensor]:
    """Compute source-domain supervision and differentiable process residuals.

    Flux order is fixed by ``FLUX_NAMES``. The ET state is non-negative by
    construction, so the ET constraint penalizes only values above potential ET.
    """

    states = outputs["states"]
    if states.shape[-1] != len(STATE_NAMES):
        raise ValueError("Unexpected process-state width.")
    if fluxes.shape[-1] != len(FLUX_NAMES):
        raise ValueError("Unexpected flux width or ordering.")

    yield_loss = F.mse_loss(outputs["yield"], yield_target)
    state_losses = []
    for index in range(len(STATE_NAMES)):
        weights = state_mask[..., index] * state_confidence[..., index]
        residual = (states[..., index] - state_target[..., index]) / state_std[index]
        state_losses.append(_weighted_mean(residual.square(), weights))
    state_components = torch.stack(state_losses)

    soil_water, et, water_sufficiency, biomass, lai = states.unbind(dim=-1)

    water_mask = (
        state_mask[:, 1:, 0]
        * state_mask[:, :-1, 0]
        * state_mask[:, 1:, 1]
        * flux_mask[:, 1:, :4].prod(dim=-1)
    )
    storage_change = soil_water[:, 1:] - soil_water[:, :-1]
    water_input = fluxes[:, 1:, 0] + fluxes[:, 1:, 1]
    water_output = et[:, 1:] + fluxes[:, 1:, 2] + fluxes[:, 1:, 3]
    water_residual = (
        storage_change - (water_input - water_output)
    ) / float(water_scale_mm)
    water_balance = _weighted_mean(water_residual.square(), water_mask)

    et_mask = state_mask[..., 1] * flux_mask[..., 4]
    et_excess = F.relu(et - fluxes[..., 4]) / float(et_scale_mm)
    et_bounds = _weighted_mean(et_excess.square(), et_mask)

    valid_stage = stage_index[:, 1:].clamp(0, len(STAGE_NAMES) - 1)
    growth_mask = (
        state_mask[:, 1:, 3]
        * state_mask[:, :-1, 3]
        * state_mask[:, 1:, 2]
        * state_mask[:, 1:, 4]
        * flux_mask[:, 1:, 5]
        * stage_mask[:, 1:]
        * (stage_index[:, 1:] >= 0).to(stage_mask.dtype)
    )
    rue_table = states.new_tensor(growth_prior.stage_rue)
    senescence_table = states.new_tensor(growth_prior.stage_senescence)
    rue = rue_table[valid_stage]
    senescence = senescence_table[valid_stage]
    intercepted_fraction = 1.0 - torch.exp(
        -float(growth_prior.extinction_k) * lai[:, 1:].clamp_min(0.0)
    )
    photosynthetically_active_radiation = 0.48 * fluxes[:, 1:, 5].clamp_min(0.0)
    expected_growth = (
        10.0
        * rue
        * photosynthetically_active_radiation
        * intercepted_fraction
        * water_sufficiency[:, 1:].clamp(0.0, 1.0)
        - senescence * biomass[:, :-1]
    )
    growth_residual = (
        biomass[:, 1:] - biomass[:, :-1] - expected_growth
    ) / float(biomass_scale_kg_ha)
    normalized_stage_weights = stage_weights / stage_weights.mean().clamp_min(1e-8)
    growth_weight = growth_mask * normalized_stage_weights[valid_stage]
    growth = _weighted_mean(growth_residual.square(), growth_weight)

    return {
        "yield": yield_loss,
        "state": state_components.mean(),
        **{
            f"state_{name}": state_components[index]
            for index, name in enumerate(STATE_NAMES)
        },
        "water_balance": water_balance,
        "et_bounds": et_bounds,
        "growth": growth,
    }


def daily_process_objective(
    components: dict[str, torch.Tensor], weights: DailyLossWeights
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combine the yield task and process terms without hiding their balance."""

    yield_objective = float(weights.yield_data) * components["yield"]
    process_objective = (
        float(weights.state) * components["state"]
        + float(weights.water_balance) * components["water_balance"]
        + float(weights.et_bounds) * components["et_bounds"]
        + float(weights.growth) * components["growth"]
    )
    return yield_objective + process_objective, yield_objective, process_objective
