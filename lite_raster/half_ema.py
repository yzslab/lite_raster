"""An independent half-precision EMA residual for optimizers that expose their updates."""

from math import log

import torch


class HalfEma(torch.nn.Module):
    def __init__(self, parameter, decay=.98):
        super().__init__()
        if not 0. < decay < 1.:
            raise ValueError("EMA decay must lie in (0, 1)")
        self.decay = decay
        self.segment = max(1, min(128, int(log(16.) / -log(decay))))
        self.phase = 0
        self.register_buffer("residual", torch.zeros_like(parameter, dtype=torch.float16))

    @torch.no_grad()
    def accumulate(self, delta):
        if delta.shape != self.residual.shape or delta.device != self.residual.device:
            raise ValueError("EMA deltas must match the parameter layout and device")
        updated = self.residual.float().add_(delta.float(), alpha=-(self.decay ** -self.phase))
        self.phase += 1
        if self.phase == self.segment:
            updated.mul_(self.decay ** self.phase)
            self.phase = 0
        self.residual.copy_(updated)

    def value(self, parameter):
        return parameter.float().add(self.residual.float(), alpha=self.decay ** self.phase)

    def get_extra_state(self):
        return {"phase": self.phase, "decay": self.decay, "segment": self.segment}

    def set_extra_state(self, state):
        self.phase = state["phase"]
        self.decay = state["decay"]
        self.segment = state["segment"]
