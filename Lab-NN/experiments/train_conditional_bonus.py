"""Train and evaluate the flower-conditioned DDPM for the bonus experiment."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

import diffusion_conditional as ddpm


@torch.no_grad()
def validation_losses(model, images, labels, num_classes):
    model.eval()
    generator = torch.Generator().manual_seed(43)
    t = torch.randint(ddpm.num_steps, (len(images),), generator=generator).to(images.device)
    noise = torch.randn(images.shape, generator=generator).to(images.device)
    noisy = (
        ddpm.alphas_bar_sqrt[t, None, None, None] * images
        + ddpm.one_minus_alphas_bar_sqrt[t, None, None, None] * noise
    )
    losses = []
    for offset in range(num_classes):
        predicted = torch.cat([
            model(x, step, (y + offset) % num_classes)
            for x, step, y in zip(noisy.split(64), t.split(64), labels.split(64))
        ])
        losses.append((predicted - noise).square().mean().item())
    return losses[0], sum(losses[1:]) / len(losses[1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(0)
    device = torch.device(ddpm.device)

    training, validation = ddpm.create_flower_dataloaders(32, ddpm.data_root, 24, 24)
    train_data, valid_data = training.dataset, validation.dataset
    dataset = train_data.dataset
    class_to_idx = dataset.class_to_idx
    # Materialize each resized image once. The original dataset ordering and split are retained.
    images = torch.stack([image for image, _ in dataset]).to(device).mul_(2).sub_(1)
    labels = torch.tensor(dataset.targets, device=device)
    train_indices = torch.tensor(train_data.indices, device=device)
    valid_images = images[valid_data.indices]
    valid_labels = labels[valid_data.indices]

    model = ddpm.Diffuser(n_steps=ddpm.num_steps, num_classes=len(class_to_idx)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = torch.Generator().manual_seed(19)
    checkpoint = args.output / "Bestmodel_diffusion_conditional.pkl"
    best_loss = float("inf")
    history = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = train_indices[torch.randperm(len(train_indices), generator=rng).to(device)]
        losses = []
        for indices in order.split(training.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = ddpm.diffusion_loss_fn(model, images[indices], labels[indices])
            loss.backward()
            optimizer.step()
            losses.append(loss.detach() * len(indices))
        train_loss = (torch.stack(losses).sum() / len(train_indices)).item()
        print(f"Epoch {epoch}/{args.epochs} train MSE {train_loss:.5f}", flush=True)
        record = {"epoch": epoch, "train_mse": train_loss}
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            correct, wrong = validation_losses(model, valid_images, valid_labels, len(class_to_idx))
            record.update(validation_mse=correct, wrong_label_mse=wrong)
            print(f"Validation epoch {epoch} correct {correct:.5f} wrong {wrong:.5f}", flush=True)
            if correct < best_loss:
                best_loss = correct
                best_epoch = epoch
                pending = checkpoint.with_suffix(".tmp")
                torch.save(model.state_dict(), pending)
                pending.replace(checkpoint)
        history.append(record)
        with (args.output / "history.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(record) + "\n")
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = perf_counter() - started
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    for flower, label in class_to_idx.items():
        torch.manual_seed(7)
        ddpm.visualize_sampling(
            model, (1, 3, 24, 24), ddpm.num_steps,
            torch.tensor([label], device=device), args.output / f"denoising_{flower}.png",
        )
    settings = {
        "device": str(device),
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "batch_size": training.batch_size,
        "train_images": len(train_data),
        "validation_images": len(valid_data),
        "class_to_idx": class_to_idx,
        "diffusion_steps": ddpm.num_steps,
        "learning_rate": 1e-3,
        "train_seconds": elapsed,
        "peak_cuda_mib": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None,
        "best_epoch": best_epoch,
        "history": history,
    }
    (args.output / "training_metrics.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(f"Best checkpoint epoch {best_epoch}, training took {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
