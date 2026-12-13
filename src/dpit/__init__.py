"""Daily process-informed Transformer reference implementation.

The package exposes three method layers:

1. daily process-informed pretraining with privileged source-domain trajectories;
2. process-retained transfer to annual yield prediction using deployable inputs; and
3. canal-feasible irrigation optimization with an explicit hard audit.
"""

from .decision import FieldDecisionBounds, hard_audit, project_irrigation
from .losses import DailyLossWeights, GrowthPrior, daily_process_objective
from .models import DailyProcessTransformer, DailyYieldTransformer
from .transfer import ProcessRetainedYieldTransformer

__all__ = [
    "DailyLossWeights",
    "DailyProcessTransformer",
    "DailyYieldTransformer",
    "FieldDecisionBounds",
    "GrowthPrior",
    "ProcessRetainedYieldTransformer",
    "daily_process_objective",
    "hard_audit",
    "project_irrigation",
]

__version__ = "0.1.0"
