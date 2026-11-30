"""Shared atom-attribution utilities for uncertainty experiments."""

from __future__ import annotations

from contextlib import contextmanager

import torch

from .model.GCN_model import GCN


@contextmanager
def isolated_torch_seed(device: torch.device, seed: int):
    """Temporarily seed Torch without advancing the caller's RNG stream."""
    cuda_devices = []
    if device.type == "cuda":
        cuda_devices = [
            device.index if device.index is not None else torch.cuda.current_device()
        ]
    mps_state = torch.mps.get_rng_state() if device.type == "mps" else None
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        if device.type == "mps":
            torch.mps.manual_seed(seed)
        try:
            yield
        finally:
            if mps_state is not None:
                torch.mps.set_rng_state(mps_state)


def prepare_mc_dropout(model: GCN) -> GCN:
    """Enable dropout while keeping the rest of the model in evaluation mode."""
    model.eval()
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.train()
    model.zero_grad(set_to_none=True)
    return model


def mug_signed_attribution(
    final_conv_acts: torch.Tensor,
    final_conv_grads: torch.Tensor,
    num_atoms: int,
) -> torch.Tensor:
    """Compute signed MUG scores for each atom."""
    products = final_conv_grads[:, :num_atoms] * final_conv_acts[:, :num_atoms]
    return products.sum(dim=2).mean(dim=0)
