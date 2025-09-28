# using pytorch_env, py 3.10
"""Contrastive learning baseline on MNIST with a tiny 2D projection head."""
from __future__ import annotations

import csv
import random
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from torch import nn
from torch.utils.data import DataLoader

from data_utils import (
    ContrastivePairDataset,
    SingleViewDataset,
    build_dataloaders,
    build_transforms,
    denormalize,
    maybe_subset,
    plot_augmentations,
    prepare_datasets,
)


@dataclass
class TrainConfig:
    """Configuration controlling training and evaluation behaviour."""

    data_dir: str = "./data"
    output_dir: str = "./outputs"
    batch_size: int = 256
    epochs: int = 50
    eval_interval: int = 5
    temperature: float = 1.0
    lr: float = 1e-3
    weight_decay: float = 1e-4
    projection_dim: int = 2
    hidden_dim: int = 128
    knn_k_values: Tuple[int, ...] = (1, 5, 20)
    knn_val_samples: int = 5_000
    latent_plot_samples: int = 1_000
    latent_plot_images: int = 100
    num_workers: int = 0
    seed: int = 13
    train_subset_size: int = 1_000
    normalize_projection: bool = False
    contrastive_weight: float = 1.0
    reconstruction_weight: float = 0.1
    hinge_weight: float = 0.05
    run_name: str | None = None
    cuda: bool = torch.cuda.is_available()


@dataclass
class History:
    """Container tracking key metrics during training."""

    epochs: List[int]
    loss: List[float]
    contrastive: List[float]
    reconstruction: List[float]
    hinge: List[float]
    knn_k_values: Tuple[int, ...]
    knn_accuracy: Dict[int, List[Tuple[int, float]]]

    def __init__(self, knn_k_values: Iterable[int]) -> None:
        self.epochs = []
        self.loss = []
        self.contrastive = []
        self.reconstruction = []
        self.hinge = []
        unique_sorted = tuple(sorted({int(k) for k in knn_k_values}))
        if not unique_sorted:
            raise ValueError("knn_k_values must contain at least one k")
        self.knn_k_values = unique_sorted
        self.knn_accuracy = {k: [] for k in self.knn_k_values}

    def add_loss(self, epoch: int, value: float) -> None:
        self.epochs.append(epoch)
        self.loss.append(value)

    def add_contrastive(self, value: float) -> None:
        self.contrastive.append(value)

    def add_reconstruction(self, value: float) -> None:
        self.reconstruction.append(value)

    def add_hinge(self, value: float) -> None:
        self.hinge.append(value)

    def add_knn_accuracy(self, epoch: int, values: Dict[int, float]) -> None:
        for k, accuracy in values.items():
            if k in self.knn_accuracy:
                self.knn_accuracy[k].append((epoch, accuracy))

    def has_knn(self) -> bool:
        return any(self.knn_accuracy[k] for k in self.knn_k_values)


def export_history_to_csv(history: History, csv_path: Path) -> None:
    """Persist the training history so plots can be regenerated offline."""

    csv_path.parent.mkdir(parents=True, exist_ok=True)

    knn_by_epoch: Dict[int, Dict[int, float]] = {}
    for k_value, records in history.knn_accuracy.items():
        knn_by_epoch[k_value] = {epoch: acc for epoch, acc in records}

    fieldnames = [
        "epoch",
        "loss",
        "contrastive",
        "reconstruction",
        "hinge",
    ] + [f"knn_k_{k}" for k in history.knn_k_values]

    rows: List[Dict[str, float]] = []
    for idx, epoch in enumerate(history.epochs):
        row: Dict[str, float] = {
            "epoch": epoch,
            "loss": history.loss[idx],
            "contrastive": history.contrastive[idx] if idx < len(history.contrastive) else float("nan"),
            "reconstruction": history.reconstruction[idx] if idx < len(history.reconstruction) else float("nan"),
            "hinge": history.hinge[idx] if idx < len(history.hinge) else float("nan"),
        }
        for k in history.knn_k_values:
            row[f"knn_k_{k}"] = knn_by_epoch.get(k, {}).get(epoch, float("nan"))
        rows.append(row)

    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TinyMNISTProjector(nn.Module):
    """Very small MLP projecting 28x28 digits into a 2D latent space."""

    def __init__(
        self,
        projection_dim: int = 2,
        hidden_dim: int = 128,
        normalize_output: bool = False,
    ) -> None:
        super().__init__()
        self.normalize_output = normalize_output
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
        if self.normalize_output:
            return F.normalize(z, dim=1)
        return z


class TinyMNISTDecoder(nn.Module):
    """Mirrors the projector and reconstructs digits from latent codes."""

    def __init__(self, projection_dim: int = 2, hidden_dim: int = 128) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(projection_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 28 * 28),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        recon = self.network(z)
        return recon.view(-1, 1, 28, 28)


def info_nce_loss(
    z_one: torch.Tensor,
    z_two: torch.Tensor,
    temperature: float,
    normalize: bool,
) -> torch.Tensor:
    batch_size = z_one.shape[0]
    representations = torch.cat([z_one, z_two], dim=0)
    if normalize:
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


def hinge_penalty(z: torch.Tensor) -> torch.Tensor:
    norms = z.norm(dim=1)
    overflow = F.relu(norms - 1.0)
    return (overflow ** 2).mean()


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
    k_values: Sequence[int],
) -> Dict[int, float]:
    if train_embeddings.shape[0] == 0 or test_embeddings.shape[0] == 0:
        return {int(k): float("nan") for k in k_values}

    unique_k = sorted({int(k) for k in k_values if int(k) > 0})
    if not unique_k:
        return {}

    max_available = train_embeddings.shape[0]
    unique_k = [k for k in unique_k if k <= max_available]
    if not unique_k:
        return {}

    max_k = unique_k[-1]

    num_test = test_embeddings.shape[0]
    chunk_size = max(1, min(512, num_test))
    predictions: Dict[int, List[torch.Tensor]] = {k: [] for k in unique_k}

    for start in range(0, num_test, chunk_size):
        end = min(start + chunk_size, num_test)
        chunk = test_embeddings[start:end]
        distances = torch.cdist(chunk, train_embeddings)
        knn_indices = distances.topk(k=max_k, largest=False).indices
        votes = train_labels[knn_indices]

        for k in unique_k:
            majority = votes[:, :k].mode(dim=1).values
            predictions[k].append(majority)

    accuracies: Dict[int, float] = {}
    for k, chunks in predictions.items():
        predicted = torch.cat(chunks, dim=0)
        accuracies[k] = (predicted == test_labels).float().mean().item()
    return accuracies


def plot_training_and_knn(history: History, output_path: Path) -> None:
    fig, (ax_loss, ax_knn) = plt.subplots(1, 2, figsize=(12, 4))

    ax_loss.plot(history.epochs, history.loss, marker="o", label="Total")
    if history.contrastive:
        ax_loss.plot(history.epochs, history.contrastive, marker="d", label="Contrastive")
    if history.reconstruction:
        ax_loss.plot(history.epochs, history.reconstruction, marker="s", label="Recon (w)")
    if history.hinge:
        ax_loss.plot(history.epochs, history.hinge, marker="^", label="Hinge (w)")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss value")
    ax_loss.set_title("Training losses")
    ax_loss.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    ax_loss.legend(loc="best")

    has_knn = False
    for k in history.knn_k_values:
        series = history.knn_accuracy.get(k)
        if not series:
            continue
        epochs, accuracies = zip(*series)
        ax_knn.plot(epochs, accuracies, marker="o", label=f"k={k}")
        has_knn = True

    if has_knn:
        ax_knn.set_ylim(0, 1.0)
        ax_knn.legend(loc="best")
    else:
        ax_knn.text(0.5, 0.5, "No k-NN results yet", ha="center", va="center")

    ax_knn.set_xlabel("Epoch")
    ax_knn.set_ylabel("Accuracy")
    ax_knn.set_title("k-NN validation accuracy")
    ax_knn.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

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

    fig, (ax_points, ax_images) = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)

    scatter = ax_points.scatter(
        embeddings_np[:, 0],
        embeddings_np[:, 1],
        c=labels_np,
        cmap="tab10",
        s=6,
        alpha=0.4,
    )
    ax_points.set_xlabel("z[0]")
    ax_points.set_ylabel("z[1]")
    ax_points.set_title("Latent distribution")
    fig.colorbar(scatter, ax=ax_points, fraction=0.046, pad=0.04, label="digit")

    ax_images.set_xlabel("z[0]")
    ax_images.set_ylabel("z[1]")
    ax_images.set_title("Latent thumbnails")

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
            ax_images.add_artist(ab)

    ax_images.set_xlim(ax_points.get_xlim())
    ax_images.set_ylim(ax_points.get_ylim())
    ax_images.set_xticks(np.linspace(*ax_images.get_xlim(), num=5))
    ax_images.set_yticks(np.linspace(*ax_images.get_ylim(), num=5))
    ax_images.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)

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


def train(config: TrainConfig) -> None:
    device = torch.device("cuda" if config.cuda and torch.cuda.is_available() else "cpu")
    base_output_dir = Path(config.output_dir)
    base_output_dir.mkdir(parents=True, exist_ok=True)

    if config.run_name:
        candidate = config.run_name
    else:
        candidate = datetime.now().strftime("run_%Y%m%d_%H%M%S")

    run_output_dir = base_output_dir / candidate
    suffix = 1
    while run_output_dir.exists():
        run_output_dir = base_output_dir / f"{candidate}_{suffix:02d}"
        suffix += 1

    run_output_dir.mkdir(parents=True, exist_ok=False)

    set_seed(config.seed)

    augmentation_transform, eval_transform = build_transforms()
    train_base, test_base = prepare_datasets(Path(config.data_dir))

    train_base = maybe_subset(train_base, config.train_subset_size)

    contrastive_dataset = ContrastivePairDataset(train_base, augmentation_transform)
    eval_train_dataset = SingleViewDataset(train_base, eval_transform)
    eval_test_dataset = SingleViewDataset(test_base, eval_transform)

    eval_test_dataset = maybe_subset(eval_test_dataset, config.knn_val_samples)

    train_loader, eval_train_loader, eval_test_loader = build_dataloaders(
        contrastive_dataset,
        eval_train_dataset,
        eval_test_dataset,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
    )

    model = TinyMNISTProjector(
        projection_dim=config.projection_dim,
        hidden_dim=config.hidden_dim,
        normalize_output=config.normalize_projection,
    )
    model.to(device)

    decoder: TinyMNISTDecoder | None = None
    if config.reconstruction_weight > 0:
        decoder = TinyMNISTDecoder(
            projection_dim=config.projection_dim,
            hidden_dim=config.hidden_dim,
        )
        decoder.to(device)

    params: List[torch.nn.Parameter] = list(model.parameters())
    if decoder is not None:
        params += list(decoder.parameters())

    optimizer = torch.optim.Adam(
        params,
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    history = History(config.knn_k_values)

    plot_augmentations(train_base, augmentation_transform, run_output_dir / "augmentation_examples.png")

    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0
        running_contrastive = 0.0
        running_recon = 0.0
        running_hinge = 0.0
        knn_results: Dict[int, float] = {}

        for batch in train_loader:
            x_one, x_two, _ = batch
            x_one = x_one.to(device, non_blocking=True)
            x_two = x_two.to(device, non_blocking=True)

            z_one = model(x_one)
            z_two = model(x_two)

            if decoder is not None:
                recon_one = decoder(z_one)
                recon_two = decoder(z_two)
                reconstruction_loss = 0.5 * (
                    F.mse_loss(recon_one, x_one) + F.mse_loss(recon_two, x_two)
                )
            else:
                reconstruction_loss = torch.tensor(0.0, device=device)

            if config.hinge_weight > 0:
                hinge_loss = hinge_penalty(torch.cat([z_one, z_two], dim=0))
            else:
                hinge_loss = torch.tensor(0.0, device=device)

            if config.contrastive_weight > 0:
                contrastive_loss = info_nce_loss(
                    z_one,
                    z_two,
                    temperature=config.temperature,
                    normalize=config.normalize_projection,
                )
            else:
                contrastive_loss = torch.tensor(0.0, device=device)

            weighted_contrastive = config.contrastive_weight * contrastive_loss
            weighted_recon = config.reconstruction_weight * reconstruction_loss
            weighted_hinge = config.hinge_weight * hinge_loss

            loss = weighted_contrastive + weighted_recon + weighted_hinge

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            running_contrastive += contrastive_loss.item()
            running_recon += reconstruction_loss.item()
            running_hinge += hinge_loss.item()

        epoch_loss = running_loss / len(train_loader)
        history.add_loss(epoch, epoch_loss)
        epoch_contrastive_raw = running_contrastive / len(train_loader)
        epoch_contrastive = config.contrastive_weight * epoch_contrastive_raw
        history.add_contrastive(epoch_contrastive)
        epoch_recon_raw = running_recon / len(train_loader)
        epoch_hinge_raw = running_hinge / len(train_loader)
        epoch_recon = config.reconstruction_weight * epoch_recon_raw
        epoch_hinge = config.hinge_weight * epoch_hinge_raw
        history.add_reconstruction(epoch_recon)
        history.add_hinge(epoch_hinge)

        if epoch == 1 or epoch % config.eval_interval == 0:
            train_embeddings, train_labels, _ = compute_embeddings(model, eval_train_loader, device)
            test_embeddings, test_labels, test_inputs = compute_embeddings(model, eval_test_loader, device)

            knn_results = knn_accuracy(
                train_embeddings,
                train_labels,
                test_embeddings,
                test_labels,
                k_values=config.knn_k_values,
            )
            history.add_knn_accuracy(epoch, knn_results)

            plot_training_and_knn(history, run_output_dir / "training_knn.png")
            export_history_to_csv(history, run_output_dir / "metrics_history.csv")

            plot_latent_space(
                test_embeddings[: config.latent_plot_samples],
                test_labels[: config.latent_plot_samples],
                test_inputs[: config.latent_plot_samples],
                run_output_dir / f"latent_epoch_{epoch:04d}.png",
                max_images=config.latent_plot_images,
            )

            plot_embedding_norms(test_embeddings, run_output_dir / "embedding_norms.png")

        print(
            f"Epoch {epoch:03d}: total={epoch_loss:.4f}, contrastive={epoch_contrastive:.4f} (raw {epoch_contrastive_raw:.4f}), "
            f"recon={epoch_recon:.4f} (raw {epoch_recon_raw:.4f}), "
            f"hinge={epoch_hinge:.4f} (raw {epoch_hinge_raw:.4f})"
        )
        if epoch == 1 or epoch % config.eval_interval == 0:
            if knn_results:
                formatted = "; ".join(
                    f"k={k}: {acc * 100:.2f}%" for k, acc in sorted(knn_results.items())
                )
                print(f"  Validation k-NN accuracy -> {formatted}")

    torch.save({
        "model_state": model.state_dict(),
        "decoder_state": decoder.state_dict() if decoder is not None else None,
        "config": asdict(config),
        "history": {
            "epochs": history.epochs,
            "loss": history.loss,
            "contrastive": history.contrastive,
            "reconstruction": history.reconstruction,
            "hinge": history.hinge,
            "knn_k_values": list(history.knn_k_values),
            "knn_accuracy": {k: v for k, v in history.knn_accuracy.items()},
        },
    }, run_output_dir / "checkpoint.pt")

    print(f"Artifacts for this run stored in {run_output_dir}")


def main(config: TrainConfig | None = None) -> None:
    """Run the contrastive learner with either a provided or default configuration."""

    effective_config = config if config is not None else TrainConfig()
    train(effective_config)


if __name__ == "__main__":
    # Tweak the settings below instead of passing CLI arguments.
    run_config = TrainConfig(
        # data_dir="./data",
        # output_dir="./outputs",
        train_subset_size=5_000,
        lr=1e-3,
        epochs=50,
        eval_interval=5,
        contrastive_weight=1,
        reconstruction_weight=0,
        hinge_weight=1, 
        temperature=.2
    )
    main(run_config)
