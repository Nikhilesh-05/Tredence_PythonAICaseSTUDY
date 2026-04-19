"""
Self-Pruning Neural Network on CIFAR-10
---------------------------------------
Implements PrunableLinear (gated weights), L1 sparsity on sigmoid gates,
training/evaluation, and comparison across lambda values.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import sys
import warnings
import tarfile
import urllib.request
from dataclasses import dataclass
from typing import Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# Silence noisy NumPy pickle warnings from CIFAR batch files.
warnings.filterwarnings("ignore", message=r"dtype\(\): align should be passed.*")

try:
    from torchvision import datasets as tv_datasets
    from torchvision import transforms

    _HAS_TORCHVISION = True
except ImportError:
    _HAS_TORCHVISION = False

# CIFAR-10 normalization (standard values used with torchvision)
_CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
_CIFAR_STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)
_CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"


class _CIFAR10Numpy(Dataset):
    """Minimal CIFAR-10 Dataset (same files as torchvision.datasets.CIFAR10)."""

    def __init__(self, images: torch.Tensor, labels: torch.Tensor, train: bool) -> None:
        self.images = images
        self.labels = labels
        self.train = train

    def __len__(self) -> int:
        return self.images.size(0)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        x = self.images[idx]
        if self.train and random.random() < 0.5:
            x = x.flip(-1)
        y = int(self.labels[idx].item())
        return x, y


def _ensure_cifar10_on_disk(data_dir: str) -> str:
    """Download and extract the official CIFAR-10 archive; return path to batch folder."""
    os.makedirs(data_dir, exist_ok=True)
    batch_dir = os.path.join(data_dir, "cifar-10-batches-py")
    if os.path.isdir(batch_dir):
        return batch_dir
    tar_path = os.path.join(data_dir, "cifar-10-python.tar.gz")
    if not os.path.isfile(tar_path):
        print(f"Downloading CIFAR-10 to {tar_path} ...", file=sys.stderr)
        urllib.request.urlretrieve(_CIFAR_URL, tar_path)
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(data_dir)
    return batch_dir


def _load_cifar10_tensors(data_dir: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    root = _ensure_cifar10_on_disk(data_dir)
    train_images: List[torch.Tensor] = []
    train_labels: List[torch.Tensor] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in [f"data_batch_{i}" for i in range(1, 6)]:
            path = os.path.join(root, name)
            with open(path, "rb") as f:
                entry = pickle.load(f, encoding="bytes")
            data = torch.as_tensor(entry[b"data"], dtype=torch.float32).reshape(-1, 3, 32, 32) / 255.0
            labels = torch.as_tensor(entry[b"labels"], dtype=torch.int64)
            train_images.append(data)
            train_labels.append(labels)
        test_path = os.path.join(root, "test_batch")
        with open(test_path, "rb") as f:
            entry = pickle.load(f, encoding="bytes")
        x_test = torch.as_tensor(entry[b"data"], dtype=torch.float32).reshape(-1, 3, 32, 32) / 255.0
        y_test = torch.as_tensor(entry[b"labels"], dtype=torch.int64)
    x_train = torch.cat(train_images, dim=0)
    y_train = torch.cat(train_labels, dim=0)
    mean = _CIFAR_MEAN.to(x_train.device)
    std = _CIFAR_STD.to(x_train.device)
    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std
    return x_train, y_train, x_test, y_test


def build_cifar10_loaders(
    data_dir: str,
    batch_size: int,
    workers: int,
    pin_memory: bool,
) -> Tuple[DataLoader, DataLoader]:
    if _HAS_TORCHVISION:
        transform_train = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
            ]
        )
        transform_test = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
            ]
        )
        train_set = tv_datasets.CIFAR10(root=data_dir, train=True, download=True, transform=transform_train)
        test_set = tv_datasets.CIFAR10(root=data_dir, train=False, download=True, transform=transform_test)
    else:
        print("torchvision not found; using built-in CIFAR-10 loader (same dataset files).", file=sys.stderr)
        x_tr, y_tr, x_te, y_te = _load_cifar10_tensors(data_dir)
        train_set = _CIFAR10Numpy(x_tr, y_tr, train=True)
        test_set = _CIFAR10Numpy(x_te, y_te, train=False)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_memory,
    )
    return train_loader, test_loader


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PrunableLinear(nn.Module):
    """
    Linear layer whose effective weights are element-wise gated by learnable scores.

    Forward: y = (x @ (W ⊙ σ(G))^T) + b
    where G (gate_scores) has the same shape as W.
    Gradients flow to both W and G through the product and sigmoid.
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, nonlinearity="relu")
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / fan_in**0.5 if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)
        # Random small scores break symmetry: a uniform L1 penalty on sum(sigmoid(g))
        # otherwise pushes every gate identically when all gate_scores start equal.
        nn.init.uniform_(self.gate_scores, -0.25, 0.25)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates = torch.sigmoid(self.gate_scores)
        pruned_weights = self.weight * gates
        return F.linear(x, pruned_weights, self.bias)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}"


class PrunableMLP(nn.Module):
    """Simple feed-forward classifier for flattened CIFAR-10 images."""

    def __init__(self, input_dim: int = 32 * 32 * 3, hidden1: int = 256, hidden2: int = 128, num_classes: int = 10):
        super().__init__()
        self.fc1 = PrunableLinear(input_dim, hidden1)
        self.fc2 = PrunableLinear(hidden1, hidden2)
        self.fc3 = PrunableLinear(hidden2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def iter_prunable_linears(model: nn.Module) -> Iterable[PrunableLinear]:
    for m in model.modules():
        if isinstance(m, PrunableLinear):
            yield m


def sparsity_loss_from_gates(model: nn.Module) -> torch.Tensor:
    """
    Sum of all gate values (L1 norm of gates; gates are in (0,1) after sigmoid).
    """
    total = torch.zeros((), device=next(model.parameters()).device)
    for layer in iter_prunable_linears(model):
        gates = torch.sigmoid(layer.gate_scores)
        total = total + gates.sum()
    return total


def compute_sparsity_level(model: nn.Module, threshold: float = 1e-2) -> float:
    """
    Fraction of weight elements whose gate is below threshold (reported as percentage).
    """
    below = 0
    total = 0
    for layer in iter_prunable_linears(model):
        gates = torch.sigmoid(layer.gate_scores).detach()
        wnum = gates.numel()
        total += wnum
        below += (gates < threshold).sum().item()
    return 100.0 * below / max(total, 1)


def collect_all_gate_values(model: nn.Module) -> torch.Tensor:
    vals: List[torch.Tensor] = []
    for layer in iter_prunable_linears(model):
        vals.append(torch.sigmoid(layer.gate_scores).detach().reshape(-1))
    return torch.cat(vals, dim=0)


@dataclass
class RunResult:
    lambda_: float
    test_accuracy: float
    sparsity_percent: float


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    lambda_sparse: float,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    ce_sum = 0.0
    sparse_sum = 0.0
    n_batches = 0
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        ce = F.cross_entropy(logits, targets)
        sparse = sparsity_loss_from_gates(model)
        loss = ce + lambda_sparse * sparse
        loss.backward()
        optimizer.step()

        ce_sum += ce.item()
        sparse_sum += sparse.item()
        n_batches += 1
    return ce_sum / n_batches, sparse_sum / n_batches


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        logits = model(images)
        pred = logits.argmax(dim=1)
        correct += (pred == targets).sum().item()
        total += targets.size(0)
    return 100.0 * correct / max(total, 1)


def plot_gate_histogram(gates: torch.Tensor, out_path: str, title: str) -> None:
    g = gates.cpu().numpy()
    plt.figure(figsize=(8, 4))
    plt.hist(g, bins=80, range=(0, 1), color="steelblue", edgecolor="black", alpha=0.85)
    plt.xlabel("Gate value (sigmoid of gate_scores)")
    plt.ylabel("Count")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def parse_lambdas(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description="Self-pruning MLP on CIFAR-10")
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--lambdas",
        type=str,
        default="0.02,0.08,0.28",
        help="Comma-separated λ values. Sparsity term is λ·Σσ(g); larger λ prunes harder (see REPORT).",
    )
    parser.add_argument("--hidden1", type=int, default=256)
    parser.add_argument("--hidden2", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--gate-threshold", type=float, default=1e-2)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    lambdas = parse_lambdas(args.lambdas)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", file=sys.stderr)

    train_loader, test_loader = build_cifar10_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    results: List[RunResult] = []
    best_by_acc: tuple[float, nn.Module | None, float] = (-1.0, None, lambdas[0])

    for lam in lambdas:
        set_seed(args.seed)
        model = PrunableMLP(hidden1=args.hidden1, hidden2=args.hidden2).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

        print(f"\n=== Training with lambda = {lam} ===", file=sys.stderr)
        for epoch in range(1, args.epochs + 1):
            ce_avg, sp_avg = train_one_epoch(model, train_loader, optimizer, lam, device)
            acc = evaluate(model, test_loader, device)
            sp = compute_sparsity_level(model, args.gate_threshold)
            print(
                f"Epoch {epoch:02d}/{args.epochs} | train CE: {ce_avg:.4f} | "
                f"mean sparsity term (sum gates): {sp_avg:.2f} | test acc: {acc:.2f}% | sparsity: {sp:.2f}%",
                file=sys.stderr,
            )

        final_acc = evaluate(model, test_loader, device)
        final_sp = compute_sparsity_level(model, args.gate_threshold)
        gmin = float(collect_all_gate_values(model).min().cpu())
        print(f"Final | min gate={gmin:.5f} | test acc={final_acc:.2f}% | sparsity={final_sp:.2f}%", file=sys.stderr)
        results.append(RunResult(lambda_=lam, test_accuracy=final_acc, sparsity_percent=final_sp))
        if final_acc > best_by_acc[0]:
            best_by_acc = (final_acc, model, lam)

    assert best_by_acc[1] is not None
    best_model = best_by_acc[1]
    best_lambda = best_by_acc[2]
    gates_all = collect_all_gate_values(best_model)

    os.makedirs("artifacts", exist_ok=True)
    plot_path = os.path.join("artifacts", "gate_distribution_best.png")
    plot_gate_histogram(
        gates_all,
        plot_path,
        title=f"Gate value distribution (best test acc, lambda={best_lambda})",
    )

    out_json = {
        "epochs": args.epochs,
        "gate_threshold": args.gate_threshold,
        "best_lambda": best_lambda,
        "best_test_accuracy": best_by_acc[0],
        "runs": [
            {"lambda": r.lambda_, "test_accuracy": r.test_accuracy, "sparsity_level_percent": r.sparsity_percent}
            for r in results
        ],
    }
    with open(os.path.join("artifacts", "results.json"), "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)

    print("\n=== Summary (copy into report) ===")
    print("| Lambda | Test Accuracy (%) | Sparsity Level (%) |")
    print("|--------|-------------------|--------------------|")
    for r in results:
        print(f"| {r.lambda_} | {r.test_accuracy:.2f} | {r.sparsity_percent:.2f} |")

    print(f"\nGate histogram saved to: {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
