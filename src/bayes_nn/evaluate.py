import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm

from bayes_nn.utils.uncertainty import mc_predict, quantify_uncertainties


def evaluate(model: nn.Module, test_loader: DataLoader, device: torch.device, *,
             mc_samples: int = 1) -> tuple[Tensor, tuple[Tensor, Tensor, Tensor]]:
    """
    Runs uncertainty over the *entire* test loader.
    """
    model.eval()

    all_preds: list[Tensor] = []
    all_uncertainties: list[list[Tensor]] = [[], [], []]

    for x, y in tqdm(test_loader, desc="Evaluating", leave=False):
        x = x.to(device)

        mc_preds = mc_predict(model, x, mc_samples=mc_samples)

        all_preds.append(mc_preds.mean(dim=0))
        for batch, uncertainty in zip(all_uncertainties, quantify_uncertainties(mc_preds)):
            batch.append(uncertainty)

    return torch.cat(all_preds), tuple(torch.cat(batch) for batch in all_uncertainties)