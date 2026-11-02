import math

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from bayes_nn import compute_beta
from bayes_nn.models.bayesian_layers import BayesianModel


class ELBOLoss(nn.Module):
    def __init__(self):
        super(ELBOLoss, self).__init__()
        self._criterion = nn.NLLLoss(reduction='sum')

    def get_inner_criterion(self) -> nn.Module:
        return self._criterion

    def forward(self, input: Tensor, target: Tensor, kl: Tensor, beta: float):
        assert not target.requires_grad
        return self._criterion(input, target) + beta * kl


def elbo_loss(output: Tensor, y: Tensor, kl: Tensor | float, beta: float) -> Tensor:
    return F.nll_loss(output, y, reduction='sum') + beta * kl


def train(model: nn.Module, criterion: nn.Module, optimizer: optim.Optimizer, train_loader: DataLoader,
          device: str | torch.device, epoch: int, *, grad_clip: float | None = None, mc_samples: int = 1,
          beta_schedule: str = 'blundell', warmup_factor: float = 1.0, writer: SummaryWriter | None = None) -> float:
    model.eval()
    total_loss = 0
    accuracy = 0

    loop = tqdm(train_loader, desc=f"Epoch {epoch}", leave=False)
    M = len(train_loader)

    for batch_idx, (x, y) in enumerate(loop):
        x, y = x.detach().to(device), y.detach().to(device)

        optimizer.zero_grad()

        beta = compute_beta(batch_idx, M, beta_schedule, warmup_factor)

        output_ = []
        log_var_post_ = []
        log_prior_ = []
        kl_ = []
        for _ in range(mc_samples):
            output_.append(F.log_softmax(model(x), dim=1))
            log_var_post_.append(model.log_var_posterior())
            log_prior_.append(model.log_prior())
            kl_.append(model.kl_divergence())
        output = torch.logsumexp(torch.stack(output_), dim=0) - math.log(mc_samples)
        log_var_posterior = torch.mean(torch.stack(log_var_post_), dim=0)
        log_prior = torch.mean(torch.stack(log_prior_), dim=0)
        kl = torch.mean(torch.stack(kl_), dim=0)
        loss = criterion(output, y, kl, beta)
        loss.backward()

        nll = criterion.get_inner_criterion()(output, y)

        if grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        # Accuracy calculation
        pred = output.argmax(dim=1)
        batch_acc = (pred == y).float().mean().item()
        accuracy += batch_acc

        total_loss += loss.item()
        loop.set_postfix(loss=loss.item())

        # TensorBoard logging
        if writer:
            step = epoch * M + batch_idx
            if batch_idx % 20 == 0:
                writer.add_scalar("train/batch_accuracy", batch_acc, step)
                writer.add_scalar("train/nll", nll.item(), step)
                writer.add_scalar("train/kl_divergence", kl.item(), step)
                writer.add_scalar("train/loss", loss.item(), step)
                writer.add_scalar('train/log_prior', log_prior, step)
                writer.add_scalar('train/log_variational_posterior', log_var_posterior, step)

    if writer:
        writer.add_scalar("train/epoch_accuracy", accuracy / M, epoch)

    return total_loss / len(train_loader.dataset)


def test(model: BayesianModel, criterion: nn.Module, test_loader: DataLoader, device: str | torch.device, epoch: int, *,
         mc_samples: int = 1, writer: SummaryWriter | None = None) -> tuple[float, float]:
    model.train()
    test_nll = 0
    correct = 0

    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(test_loader):
            x, y = x.detach().to(device), y.detach().to(device)

            output_ = []
            for _ in range(mc_samples):
                output_.append(F.log_softmax(model(x), dim=1))
            output = torch.logsumexp(torch.stack(output_), dim=0) - math.log(mc_samples)
            test_nll += criterion.get_inner_criterion()(output, y).item()

            pred = output.argmax(dim=1)
            correct += (pred == y).sum().item()

    test_nll /= len(test_loader.dataset)
    test_kl = model.kl_divergence()
    accuracy = correct / len(test_loader.dataset)

    if writer:
        writer.add_scalar("test/accuracy", accuracy, epoch)
        writer.add_scalar("test/nll", test_nll, epoch)

    return test_nll, accuracy
