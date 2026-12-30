"""Four fitted coordinates: two lapse rates and two learning-rate logits."""
from dataclasses import dataclass
import torch

EXTENDED_WSLS_TWO_RATES_PARAMETER_ORDER = ("ell_short", "ell_long", "a_win", "a_loss")

@dataclass(frozen=True)
class ExtendedWslsTwoRatesDecodedParameters:
    ell_short: torch.Tensor
    ell_long: torch.Tensor
    a_win: torch.Tensor
    a_loss: torch.Tensor
    alpha_win: torch.Tensor
    alpha_loss: torch.Tensor

    def as_tensor(self):
        return torch.stack((self.ell_short, self.ell_long, self.a_win, self.a_loss), dim=-1)

def _validate(values, lapse_max, epsilon):
    if not isinstance(values, torch.Tensor) or not values.is_floating_point():
        raise TypeError("Parameters must be a floating torch tensor")
    if values.ndim == 0 or values.shape[-1] != 4:
        raise ValueError("Two-rate WSLS parameters must have final dimension 4")
    if not 0 < lapse_max <= 1 or epsilon <= 0:
        raise ValueError("Invalid lapse bound or epsilon")
    if not bool(torch.isfinite(values).all()):
        raise ValueError("All parameter coordinates must be finite")

def decode_extended_wsls_two_rates_raw_parameters(raw_parameters, *, lapse_max=1.0, epsilon=1e-10):
    _validate(raw_parameters, lapse_max, epsilon)
    short, long, win, loss = raw_parameters.unbind(dim=-1)
    return ExtendedWslsTwoRatesDecodedParameters(
        lapse_max * torch.sigmoid(short), lapse_max * torch.sigmoid(long),
        win, loss, torch.sigmoid(win), torch.sigmoid(loss))

def encode_extended_wsls_two_rates_constrained_parameters(constrained_parameters, *, lapse_max=1.0, epsilon=1e-10):
    _validate(constrained_parameters, lapse_max, epsilon)
    short, long, win, loss = constrained_parameters.unbind(dim=-1)
    if not bool(((short > 0) & (short < lapse_max) & (long > 0) & (long < lapse_max)).all()):
        raise ValueError("Lapse rates must lie inside their open bounds")
    return torch.stack((torch.logit(short/lapse_max), torch.logit(long/lapse_max), win, loss), dim=-1)
