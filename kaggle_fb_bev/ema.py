import copy

import torch


class ModelEMA:
    """Shadow copy used for validation, TTA and the saved model weights."""

    def __init__(self, model, decay=0.998):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for parameter in self.shadow.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for shadow, live in zip(self.shadow.parameters(), model.parameters()):
            shadow.mul_(self.decay).add_(live.detach(), alpha=1 - self.decay)
        for shadow, live in zip(self.shadow.buffers(), model.buffers()):
            shadow.copy_(live)

    def state_dict(self):
        return self.shadow.state_dict()

    def load_state_dict(self, state):
        self.shadow.load_state_dict(state)
