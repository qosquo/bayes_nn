from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

UncertaintyMethod = Literal["variance", "entropy", "entropy_reverse"]


@torch.no_grad()
def mc_predict(model: nn.Module, x: Tensor, mc_samples: int = 10) -> Tensor:
    """
    Runs T stochastic forward passes.

    :param model: The model to evaluate.
    :param x: Input tensor of shape [batch, ...].
    :param mc_samples: Number of Monte Carlo samples (forward passes).
    :return: Tensor shape: [T, batch, num_classes]
    """
    model.train()
    preds = []

    for _ in range(mc_samples):
        logits = model(x)
        probs = F.softmax(logits, dim=1)
        preds.append(probs.unsqueeze(0))

    return torch.cat(preds)


@torch.no_grad()
def quantify_uncertainties(
        mc_preds: Tensor,
        method: UncertaintyMethod = "variance",
        pairwise: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Quantifies aleatoric and epistemic uncertainties from MC predictions.

    Args:
        mc_preds: Class probabilities from `T` Monte Carlo forward passes.
            Shape: `[T, B, C]`, where:
                `T` = number of MC samples,
                `B` = batch size,
                `C` = number of classes.
            Each mc_preds[t, b] is a probability vector over C classes.
        method: Uncertainty decomposition method.
            "variance": covariance-matrix decomposition; returns [B, C, C] tensors.
            "entropy": entropy/mutual-information decomposition; returns [B] tensors.
            "entropy_reverse": same with reverse-KL epistemic term; returns [B] tensors.
        pairwise: Whether to compute pairwise (expected pairwise divergence) uncertainties.

    Returns Tuple of (total, aleatoric, epistemic) uncertainties.
    """
    if method == "variance":
        return _variance_uncertainties(mc_preds, pairwise)
    if method in ("entropy", "entropy_reverse"):
        return _entropy_uncertainties(mc_preds, method, pairwise)
    raise ValueError(f"Unknown uncertainty method: {method!r}")


@torch.no_grad()
def _variance_uncertainties(mc_preds: Tensor, pairwise: bool = False) -> tuple[Tensor, Tensor, Tensor]:
    """
    Covariance-matrix uncertainty decomposition.
    :param mc_preds: Class probabilities of shape [T, B, C].
    :param pairwise: Whether to compute pairwise uncertainties.
    :return: Tuple of (total, aleatoric, epistemic) matrices, each of shape [B, C, C].
    """
    T = mc_preds.shape[0]
    # Средние вероятности по T проходам: [batch_size, num_classes]
    mean_probs = torch.mean(mc_preds, dim=0)
    # Aleatoric: E[diag(p) - p⊗p]
    aleatoric = (
            torch.diag_embed(mc_preds).mean(dim=0) -
            torch.einsum('tbi,tbj->bij', mc_preds, mc_preds) / T
    )

    # Epistemic: E[(p - p̄)⊗(p - p̄)]
    deviation = mc_preds - mean_probs
    epistemic = torch.einsum('tbi,tbj->bij', deviation, deviation) / T

    if pairwise:
        # R^(1,1): E_{t,t'} ||p_t - p_t'||^2 = 2 * tr(Cov_t), so the total is aleatoric + 2 * epistemic.
        return aleatoric + 2 * epistemic, aleatoric, 2 * epistemic.diagonal(dim1=1, dim2=2)

    return aleatoric + epistemic, aleatoric, epistemic


@torch.no_grad()
def _entropy_uncertainties(
        mc_preds: Tensor,
        variant: Literal["entropy", "entropy_reverse"],
        pairwise: bool = False
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Entropy / mutual-information uncertainty decomposition (log score).

    The epistemic term is the Excess-risk approximation selected by `variant`:
        "entropy":          E_t KL(p_t || p̄)              = R^(1,2)  (Mutual Information / BALD)
        "entropy_reverse":  E_t KL(p̄ || p_t)              = R^(2,1)  (Reverse Mutual Information)

    With `pairwise=True`, the expected pairwise KL is used instead:
        E_t KL(p_t || p̄) + E_t KL(p̄ || p_t) = E_{t,t'} KL(p_t || p_t') = R^(1,1).

    :param mc_preds: Class probabilities of shape [T, B, C].
    :param variant: Which Excess-risk approximation to use as epistemic uncertainty.
    :param pairwise: Whether to use the expected pairwise KL (R^(1,1)) as epistemic term.
    :return: Tuple of (total, aleatoric, epistemic) uncertainties, each of shape [B].
    """
    # Средние вероятности по T проходам: [batch_size, num_classes]
    mean_probs = torch.mean(mc_preds, dim=0)
    log_mean = torch.log(mean_probs + 1e-12)
    log_probs = torch.log(mc_preds + 1e-12)

    # H(p̄) — entropy of the posterior predictive.
    entropy_mean = -torch.sum(mean_probs * log_mean, dim=1)
    # E[H(p)] — expected entropy of the individual predictive distributions.
    entropy_expected = -torch.sum(mc_preds * log_probs, dim=2).mean(dim=0)

    # R^(1,2) = E_t KL(p_t || p̄), R^(2,1) = E_t KL(p̄ || p_t).
    mi = (mc_preds * (log_probs - log_mean.unsqueeze(0))).sum(dim=2).mean(dim=0)
    rmi = (mean_probs.unsqueeze(0) * (log_mean.unsqueeze(0) - log_probs)).sum(dim=2).mean(dim=0)

    if pairwise:
        return entropy_expected + mi + rmi, entropy_expected, mi + rmi

    if variant == "entropy":
        return entropy_mean, entropy_expected, mi
    if variant == "entropy_reverse":
        return entropy_mean + rmi, entropy_mean, rmi

    raise ValueError(f"Unknown entropy variant: {variant!r}")
