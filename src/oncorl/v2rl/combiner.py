"""Action combiners for the two-actor dose rule: executed = min(oncology proposal, toxicity ceiling).

Actions are in normalised units a ∈ [-1, 1], with dose = (a + 1)/2 · max_dose. The affine map is increasing, so
the min commutes with it.

* ``hard_min`` (used for execution and for every critic input):
  m = min(a_O, a_X). Its gradient is 1 for the binding proposal and 0 for the other. A tie (probability 0 under
  continuous actions) is split by torch's convention.
* ``softmin_st``, a straight-through soft-min, used ONLY in actor-gradient updates:
  * forward:  m = min(a_O, a_X)  (exactly the executed value, so it is never negative and never below the true
    dose);
  * backward: ∂m/∂a_O = σ((a_X − a_O)/τ),  ∂m/∂a_X = σ((a_O − a_X)/τ).

  These are the gradients of the log-sum-exp soft-min −τ·log(e^{−a_O/τ} + e^{−a_X/τ}). They are positive, they sum
  to 1 and they are monotone, unlike the Boltzmann-weighted average, whose derivative changes sign. The
  train/execution mismatch is therefore confined to the *gradient*. The critic is always evaluated at the
  hard-min value, and the non-binding actor receives a share σ(−|gap|/τ) of ∂Q/∂m that the true environment
  would not give it.
* ``gap_penalty`` (normalised action-gap regulariser): ((a_O − a_X)/2)², the squared gap as a fraction of the
  dose range.
"""

from __future__ import annotations

import torch


def hard_min(a_o: torch.Tensor, a_x: torch.Tensor) -> torch.Tensor:
    return torch.minimum(a_o, a_x)


def softmin_weights(a_o: torch.Tensor, a_x: torch.Tensor, temperature: float) -> tuple[torch.Tensor, torch.Tensor]:
    w_o = torch.sigmoid((a_x - a_o) / temperature)
    return w_o, 1.0 - w_o


def softmin_st(a_o: torch.Tensor, a_x: torch.Tensor, temperature: float) -> torch.Tensor:
    """Hard-min value with log-sum-exp soft-min gradients (straight-through)."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    hard = torch.minimum(a_o, a_x).detach()  # value only; the gradient comes entirely from the soft term
    soft = -temperature * torch.logaddexp(-a_o / temperature, -a_x / temperature)
    return hard + (soft - soft.detach())


def gap_penalty(a_o: torch.Tensor, a_x: torch.Tensor) -> torch.Tensor:
    return (0.5 * (a_o - a_x)).pow(2).mean()


def temperature_normalised(temperature_mg: float, max_dose: float) -> float:
    """Convert a temperature in mg/m² to normalised action units (the range [-1, 1] spans max_dose)."""
    return 2.0 * temperature_mg / max_dose
