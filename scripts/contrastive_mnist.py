#!/usr/bin/env python3
"""Contrastive learning baseline on MNIST with a tiny 2D projection head."""
from __future__ import annotations

import os
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


@dataclass
class TrainConfig:
    """Configuration controlling training and evaluation behaviour."""

    data_dir: str = "./data"
    output_dir: str = "./outputs"
    batch_size: int = 256
    epochs: int = 50
    eval_interval: int = 5
    temperature: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 1e-4
    projection_dim: int = 2
    hidden_dim: int = 128
    knn_k: int = 5
    knn_train_samples: int = 10_000
    knn_val_samples: int = 2_000
    latent_plot_samples: int = 1_000
    latent_plot_images: int = 40
    num_workers: int = 0
    seed: int = 13
    cuda: bool = torch.cuda.is_available()


@dataclass
class History:
    """Container tracking key metrics during training."""

    epochs: List[int]
    loss: List[float]
    knn_accuracy: List[Tuple[int, float]]

    def __init__(self) -> None:
        self.epochs = []
        self.loss = []
        self.knn_accuracy = []

    def add_loss(self, epoch: int, value: float) -> None:
        self.epochs.append(epoch)
        self.loss.append(value)

    def add_knn_accuracy(self, epoch: int, value: float) -> None:
        self.knn_accuracy.append((epoch, value))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ContrastivePairDataset(Dataset):
    """Returns two augmented views of the same MNIST digit."""

    def __init__(self, base_dataset: Dataset, transform: transforms.Compose) -> None:
        self.base_dataset = base_dataset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        image, label = self.base_dataset[idx]
        view_one = self.transform(image)
        view_two = self.transform(image)
        return view_one, view_two, label


class SingleViewDataset(Dataset):
    """Applies a single transform to each sample, used for evaluation."""

    def __init__(self, base_dataset: Dataset, transform: transforms.Compose) -> None:
        self.base_dataset = base_dataset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        image, label = self.base_dataset[idx]
        return self.transform(image), label


class TinyMNISTProjector(nn.Module):
    """Very small MLP projecting 28x28 digits into a 2D latent space."""

    def __init__(self, projection_dim: int = 2, hidden_dim: int = 128) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, projection_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.network(x)
        return F.normalize(z, dim=1)


def info_nce_loss(z_one: torch.Tensor, z_two: torch.Tensor, temperature: float) -> torch.Tensor:
    batch_size = z_one.shape[0]
    representations = torch.cat([z_one, z_two], dim=0)
    representations = F.normalize(representations, dim=1)

    similarity = representations @ representations.T
    similarity = similarity / temperature

    mask = torch.eye(2 * batch_size, dtype=torch.bool, device=similarity.device)
    similarity = similarity.masked_fill(mask, float("-inf"))

    positive_mask = torch.zeros_like(similarity, dtype=torch.bool)
    positive_mask[:batch_size, batch_size:] = torch.eye(batch_size, dtype=torch.bool, device=similarity.device)
    positive_mask[batch_size:, :batch_size] = torch.eye(batch_size, dtype=torch.bool, device=similarity.device)

    positives = similarity[positive_mask].view(2 * batch_size, 1)
    negatives = similarity[~positive_mask].view(2 * batch_size, -1)
    logits = torch.cat([positives, negatives], dim=1)
    labels = torch.zeros(2 * batch_size, dtype=torch.long, device=similarity.device)

    return F.cross_entropy(logits, labels)


def build_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    augmentation = transforms.Compose(
        [
            transforms.RandomApply([transforms.RandomRotation(degrees=15, fill=0)], p=0.8),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), fill=0),
            transforms.RandomPerspective(distortion_scale=0.3, p=0.2),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.3),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5,), std=(0.5,)),
        ]
    )

    evaluate = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5,), std=(0.5,)),
        ]
    )

    return augmentation, evaluate


def prepare_datasets(data_dir: Path) -> Tuple[datasets.MNIST, datasets.MNIST]:
    train_base = datasets.MNIST(root=str(data_dir), train=True, download=True)
    test_base = datasets.MNIST(root=str(data_dir), train=False, download=True)
    return train_base, test_base


def build_dataloaders(
    train_dataset: Dataset,
    eval_train_dataset: Dataset,
    eval_test_dataset: Dataset,
    batch_size: int,
    num_workers: int,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    eval_train_loader = DataLoader(
        eval_train_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    eval_test_loader = DataLoader(
        eval_test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, eval_train_loader, eval_test_loader


def compute_embeddings(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    embeddings: List[torch.Tensor] = []
    labels: List[torch.Tensor] = []
    inputs: List[torch.Tensor] = []

    with torch.no_grad():
        for batch, targets in dataloader:
            batch = batch.to(device)
            outputs = model(batch)
            embeddings.append(outputs.cpu())
            labels.append(targets)
            inputs.append(batch.cpu())

    embedding_tensor = torch.cat(embeddings, dim=0)
    label_tensor = torch.cat(labels, dim=0)
    input_tensor = torch.cat(inputs, dim=0)
    return embedding_tensor, label_tensor, input_tensor


def knn_accuracy(
    train_embeddings: torch.Tensor,
    train_labels: torch.Tensor,
    test_embeddings: torch.Tensor,
    test_labels: torch.Tensor,
    k: int,
) -> float:
    if train_embeddings.shape[0] == 0 or test_embeddings.shape[0] == 0:
        return float("nan")

    # Compute pairwise distances in chunks to limit memory footprint.
    num_test = test_embeddings.shape[0]
    chunk_size = max(1, min(512, num_test))
    predictions: List[int] = []

    for start in range(0, num_test, chunk_size):
        end = min(start + chunk_size, num_test)
        chunk = test_embeddings[start:end]
        distances = torch.cdist(chunk, train_embeddings)
        knn_indices = distances.topk(k=k, largest=False).indices
        votes = train_labels[knn_indices]
        majority = votes.mode(dim=1).values
        predictions.append(majority)

    predicted = torch.cat(predictions, dim=0)
    accuracy = (predicted == test_labels).float().mean().item()
    return accuracy


def denormalize(images: torch.Tensor) -> torch.Tensor:
    return images * 0.5 + 0.5


def plot_training_curve(history: History, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history.epochs, history.loss, marker="o")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("InfoNCE loss")
    ax.set_title("Training loss")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_knn_curve(history: History, output_path: Path) -> None:
    if not history.knn_accuracy:
        return
    epochs, accuracies = zip(*history.knn_accuracy)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, accuracies, marker="o", color="tab:green")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("k-NN validation accuracy")
    ax.set_ylim(0, 1.0)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_latent_space(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    images: torch.Tensor,
    output_path: Path,
    max_images: int,
) -> None:
    if embeddings.shape[0] == 0:
        return

    embeddings_np = embeddings.numpy()
    labels_np = labels.numpy()
    images_np = denormalize(images).numpy()

    fig, ax = plt.subplots(figsize=(6, 6))
    scatter = ax.scatter(
        embeddings_np[:, 0],
        embeddings_np[:, 1],
        c=labels_np,
        cmap="tab10",
        s=6,
        alpha=0.4,
    )
    ax.set_xlabel("z[0]")
    ax.set_ylabel("z[1]")
    ax.set_title("Latent distribution (validation)")
    fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04, label="digit")

    num_images = min(max_images, embeddings_np.shape[0])
    if num_images > 0:
        indices = np.random.choice(embeddings_np.shape[0], size=num_images, replace=False)
        for idx in indices:
            image = images_np[idx]
            image = np.clip(image, 0.0, 1.0)
            if image.ndim == 3:
                image = image.squeeze(0)
            zoom = 0.5
            ab = AnnotationBbox(OffsetImage(image, cmap="gray", zoom=zoom), embeddings_np[idx], frameon=False)
            ax.add_artist(ab)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_embedding_norms(embeddings: torch.Tensor, output_path: Path) -> None:
    if embeddings.shape[0] == 0:
        return
    norms = embeddings.norm(dim=1).numpy()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(norms, bins=30, color="tab:purple", alpha=0.7)
    ax.set_xlabel("L2 norm")
    ax.set_ylabel("Frequency")
    ax.set_title("Embedding norm distribution")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_augmentations(
    base_dataset: Dataset,
    transform: transforms.Compose,
    output_path: Path,
    num_examples: int = 6,
) -> None:
    fig, axes = plt.subplots(num_examples, 3, figsize=(6, 2 * num_examples))
    axes = axes.reshape(num_examples, 3)

    for row in range(num_examples):
        image, label = base_dataset[row]
        aug_one = transform(image)
        aug_two = transform(image)

        original_np = np.array(image)
        aug_one_np = denormalize(aug_one).squeeze(0).numpy()
        aug_two_np = denormalize(aug_two).squeeze(0).numpy()

        axes[row, 0].imshow(original_np, cmap="gray")
        axes[row, 0].set_title(f"label {label}")
        axes[row, 0].axis("off")

        axes[row, 1].imshow(np.clip(aug_one_np, 0.0, 1.0), cmap="gray")
        axes[row, 1].set_title("aug 1")
        axes[row, 1].axis("off")

        axes[row, 2].imshow(np.clip(aug_two_np, 0.0, 1.0), cmap="gray")
        axes[row, 2].set_title("aug 2")
        axes[row, 2].axis("off")

    fig.suptitle("Augmentation samples")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def maybe_subset(dataset: Dataset, max_samples: int) -> Dataset:
    if max_samples <= 0 or max_samples >= len(dataset):
        return dataset
    indices = torch.randperm(len(dataset))[:max_samples]
    return Subset(dataset, indices.tolist())


def train(config: TrainConfig) -> None:
    device = torch.device("cuda" if config.cuda and torch.cuda.is_available() else "cpu")
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(config.seed)

    augmentation_transform, eval_transform = build_transforms()
    train_base, test_base = prepare_datasets(Path(config.data_dir))

    contrastive_dataset = ContrastivePairDataset(train_base, augmentation_transform)
    eval_train_dataset = SingleViewDataset(train_base, eval_transform)
    eval_test_dataset = SingleViewDataset(test_base, eval_transform)

    eval_train_dataset = maybe_subset(eval_train_dataset, config.knn_train_samples)
    eval_test_dataset = maybe_subset(eval_test_dataset, config.knn_val_samples)

    train_loader, eval_train_loader, eval_test_loader = build_dataloaders(
        contrastive_dataset,
        eval_train_dataset,
        eval_test_dataset,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
    )

    model = TinyMNISTProjector(projection_dim=config.projection_dim, hidden_dim=config.hidden_dim)
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    history = History()

    plot_augmentations(train_base, augmentation_transform, output_dir / "augmentation_examples.png")

    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            x_one, x_two, _ = batch
            x_one = x_one.to(device, non_blocking=True)
            x_two = x_two.to(device, non_blocking=True)

            z_one = model(x_one)
            z_two = model(x_two)

            loss = info_nce_loss(z_one, z_two, temperature=config.temperature)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        epoch_loss = running_loss / len(train_loader)
        history.add_loss(epoch, epoch_loss)

        if epoch == 1 or epoch % config.eval_interval == 0:
            train_embeddings, train_labels, _ = compute_embeddings(model, eval_train_loader, device)
            test_embeddings, test_labels, test_inputs = compute_embeddings(model, eval_test_loader, device)

            accuracy = knn_accuracy(train_embeddings, train_labels, test_embeddings, test_labels, k=config.knn_k)
            history.add_knn_accuracy(epoch, accuracy)

            plot_training_curve(history, output_dir / "training_loss.png")
            plot_knn_curve(history, output_dir / "knn_accuracy.png")

            plot_latent_space(
                test_embeddings[: config.latent_plot_samples],
                test_labels[: config.latent_plot_samples],
                test_inputs[: config.latent_plot_samples],
                output_dir / f"latent_epoch_{epoch:04d}.png",
                max_images=config.latent_plot_images,
            )

            plot_embedding_norms(test_embeddings, output_dir / "embedding_norms.png")

        print(f"Epoch {epoch:03d}: loss={epoch_loss:.4f}")
        if history.knn_accuracy and history.knn_accuracy[-1][0] == epoch:
            print(f"  Validation k-NN accuracy: {history.knn_accuracy[-1][1] * 100:.2f}%")

    torch.save({
        "model_state": model.state_dict(),
        "config": asdict(config),
        "history": {
            "epochs": history.epochs,
            "loss": history.loss,
            "knn_accuracy": history.knn_accuracy,
        },
    }, output_dir / "checkpoint.pt")

def main(config: TrainConfig | None = None) -> None:
    """Run the contrastive learner with either a provided or default configuration."""

    effective_config = config if config is not None else TrainConfig()
    train(effective_config)


if __name__ == "__main__":
    # Tweak the settings below instead of passing CLI arguments.
    run_config = TrainConfig(
        # data_dir="./data",
        # output_dir="./outputs",
        epochs=20,
        eval_interval=1,
        latent_plot_images=60,
        cuda=False,
    )
    main(run_config)
