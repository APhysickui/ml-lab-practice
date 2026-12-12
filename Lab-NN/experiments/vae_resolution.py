"""Train two flower VAEs and compare them on the same validation images."""

import argparse
import copy
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from Autoencoder import Decoder
from VarAutoencoder import VAE_ENCODING_DIM, VarAutoencoder
from utils.scheduler import exponential_decay


class ResolutionDecoder(Decoder):
    def __init__(self, size):
        super().__init__(VAE_ENCODING_DIM)
        self.side = size // 4
        self.fc = nn.Linear(VAE_ENCODING_DIM, 128 * self.side**2)

    def forward(self, z):
        features = self.fc(z).relu().reshape(z.size(0), 128, self.side, self.side)
        return self.up(features)


def create_model(size):
    model = VarAutoencoder(VAE_ENCODING_DIM)
    if size == 48:
        features = 128 * (size // 4)**2
        model.encoder.mu_layer = nn.Linear(features, VAE_ENCODING_DIM)
        model.encoder.log_var_layer = nn.Linear(features, VAE_ENCODING_DIM)
        model.decoder.net = ResolutionDecoder(size)
    return model


def loss_terms(output, images):
    reconstructed, mu, log_var = output
    mse = F.mse_loss(reconstructed, images)
    kl = (0.5 * (mu.square() + log_var.exp() - 1 - log_var)).sum() / images.size(0)
    # Match the course objective at 24px and keep the same MSE/KL scaling at 48px.
    loss = 3 * 24**2 * mse + kl
    return loss, mse, kl


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    generator = torch.Generator().manual_seed(17)
    totals = dict(loss=0.0, mse=0.0, kl=0.0)
    for images, _ in loader:
        images = images.to(device)
        mu, log_var = model.encoder(images)
        noise = torch.randn(mu.shape, generator=generator).to(device)
        reconstruction = model.decoder(mu + (log_var * 0.5).exp() * noise)
        for key, value in zip(totals, loss_terms((reconstruction, mu, log_var), images)):
            totals[key] += value.item() * len(images)
    return {key: value / len(loader.dataset) for key, value in totals.items()}


def fit(size, dataset, train_indices, valid_indices, device, epochs):
    torch.manual_seed(0)
    model = create_model(size).to(device)
    training = DataLoader(
        Subset(dataset, train_indices), batch_size=16, shuffle=True,
        generator=torch.Generator().manual_seed(23),
    )
    validation = DataLoader(Subset(dataset, valid_indices), batch_size=16)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    schedule = exponential_decay(1e-3, 0.9, 5)
    history = []
    best = float("inf")
    for epoch in range(epochs):
        model.train()
        for group in optimizer.param_groups:
            group["lr"] = schedule(epoch)
        for images, _ in training:
            images = images.to(device)
            optimizer.zero_grad()
            loss, _, _ = loss_terms(model(images), images)
            loss.backward()
            optimizer.step()
        metrics = validate(model, validation, device)
        history.append({"epoch": epoch + 1, **metrics})
        if metrics["loss"] < best:
            best = metrics["loss"]
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
        print(f"{size}px epoch {epoch + 1:2d}  validation MSE {metrics['mse']:.6f}", flush=True)
    model.load_state_dict(best_state)
    result = {
        "parameters": sum(p.numel() for p in model.parameters()),
        "best_epoch": best_epoch,
        "history": history,
    }
    return model.eval(), result


def plot_rows(rows, path):
    count = len(rows[0][1])
    fig, axes = plt.subplots(len(rows), count, figsize=(2 + count * 1.15, len(rows) * 1.2))
    for (label, batch), row in zip(rows, axes):
        row[0].set_ylabel(label, rotation=0, ha="right", va="center", labelpad=6)
        for ax, sample in zip(row, batch):
            ax.imshow(sample.permute(1, 2, 0), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
    fig.subplots_adjust(left=0.13, right=0.99, bottom=0.025, top=0.975, wspace=0.06, hspace=0.12)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


@torch.inference_mode()
def compare(models, datasets_by_size, valid_indices, device, output):
    paired = []
    reconstructions = {size: [] for size in models}
    originals = []
    for indices in torch.tensor(valid_indices).split(32):
        target = torch.stack([datasets_by_size[48][i][0] for i in indices.tolist()])
        originals.append(target)
        images_by_size = {
            24: torch.stack([datasets_by_size[24][i][0] for i in indices.tolist()]),
            48: target,
        }
        for size, model in models.items():
            mu, _ = model.encoder(images_by_size[size].to(device))
            decoded = model.decoder(mu).cpu()
            reconstructions[size].append(decoded)
    target = torch.cat(originals)
    errors = {}
    paired.append(("Original 48 px", target[:8]))
    for size, batches in reconstructions.items():
        decoded = torch.cat(batches)
        on_common_grid = F.interpolate(decoded, size=(48, 48), mode="bilinear", align_corners=False)
        errors[size] = F.mse_loss(on_common_grid, target).item()
        paired.append((f"{size} px VAE", decoded[:8]))
    plot_rows(paired, output / "reconstructions.png")

    latents = torch.randn(8, VAE_ENCODING_DIM, generator=torch.Generator().manual_seed(53)).to(device)
    samples = [(f"{size} px VAE", model.decoder(latents).cpu()) for size, model in models.items()]
    plot_rows(samples, output / "fixed_noise_samples.png")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flowers", type=Path, default=Path("flowers"))
    parser.add_argument("--output", type=Path, default=Path("experiments/vae_resolution_results"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    data = {}
    for size in (24, 48):
        transform = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor()])
        data[size] = list(datasets.ImageFolder(args.flowers, transform=transform))
    indices = torch.randperm(len(data[24]), generator=torch.Generator().manual_seed(11)).tolist()
    boundary = int(0.8 * len(indices))
    training, validation = indices[:boundary], indices[boundary:]
    metadata = {
        "train_count": len(training), "validation_count": len(validation),
        "split_seed": 11, "sample_seed": 53, "latent_dim": VAE_ENCODING_DIM,
        "epochs": args.epochs, "device": args.device,
        "common_grid_resampling": "bilinear 24px to 48px",
        "common_grid_decoder_input": "posterior mean",
    }
    models, results = {}, {}
    for size in (24, 48):
        models[size], results[size] = fit(size, data[size], training, validation, args.device, args.epochs)
    errors = compare(models, data, validation, args.device, args.output)
    for size, mse in errors.items():
        results[size]["common_grid_reconstruction_mse"] = mse
    (args.output / "metrics.json").write_text(json.dumps({"settings": metadata, "results": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
