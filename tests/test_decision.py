import numpy as np
import torch

from dpit.decision import FieldDecisionBounds, hard_audit, project_irrigation


def test_projection_and_audit_agree() -> None:
    bounds = FieldDecisionBounds(
        daily_max_mm=20.0,
        seasonal_max_mm=35.0,
        training_event_days=(2, 3, 6),
        trust_region_days=(1, 2, 3, 4, 5, 6),
        canal_available_days=(2, 3, 6),
        allocation_windows=((2, 3), (6,)),
        allocation_caps_mm=(25.0, 15.0),
        capacity_source="unit test",
    )
    allowed = torch.tensor([0, 1, 1, 0, 0, 1], dtype=torch.float32)
    plan = project_irrigation(torch.ones((3, 6)), allowed, bounds).detach().numpy()
    audit = hard_audit(plan, allowed.numpy(), bounds)
    assert np.all(audit["all_available_hard_checks_zero"])
