"""Train higher-capacity flower diffusion models and keep comparable validation records."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import datasets, transforms

import diffusion_conditional as ddpm


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, channels):
        super().__init__()
        self.first = nn.Sequential(
            nn.GroupNorm(8, in_channels), nn.SiLU(),
            nn.Conv2d(in_channels, channels, 3, padding=1),
        )
        self.norm = nn.GroupNorm(8, channels)
        self.condition = nn.Linear(128, 2 * channels)
        self.last = nn.Conv2d(channels, channels, 3, padding=1)
        self.skip = nn.Identity() if in_channels == channels else nn.Conv2d(in_channels, channels, 1)

    def forward(self, x, condition):
        scale, shift = self.condition(condition)[:, :, None, None].chunk(2, dim=1)
        h = self.norm(self.first(x)) * (1 + scale) + shift
        return self.skip(x) + self.last(F.silu(h))


class FlowerUNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.null_label = num_classes
        self.time = nn.Embedding(ddpm.num_steps, 128)
        self.flower = nn.Embedding(num_classes + 1, 128)
        self.condition = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 128))
        self.input = nn.Conv2d(3, 32, 3, padding=1)
        self.high = ResidualBlock(32, 32)
        self.down_high = nn.Conv2d(32, 64, 4, stride=2, padding=1)
        self.low = ResidualBlock(64, 64)
        self.down_low = nn.Conv2d(64, 96, 4, stride=2, padding=1)
        self.middle = ResidualBlock(96, 96)
        self.up_low = ResidualBlock(96 + 64, 64)
        self.up_high = ResidualBlock(64 + 32, 32)
        self.output = nn.Sequential(nn.GroupNorm(8, 32), nn.SiLU(), nn.Conv2d(32, 3, 3, padding=1))

    def forward(self, x, t, labels):
        condition = self.condition(self.time(t) + self.flower(labels))
        high = self.high(self.input(x), condition)
        low = self.low(self.down_high(high), condition)
        middle = self.middle(self.down_low(low), condition)
        up_low = self.up_low(torch.cat((F.interpolate(middle, scale_factor=2), low), dim=1), condition)
        up_high = self.up_high(torch.cat((F.interpolate(up_low, scale_factor=2), high), dim=1), condition)
        return self.output(up_high)


def dataset_and_split(size, data_root=ddpm.data_root):
    pipeline = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor()])
    dataset = datasets.ImageFolder(data_root, transform=pipeline)
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(0)).tolist()
    boundary = int(0.8 * len(dataset))
    training = order[:boundary]
    training_hashes = {
        hashlib.sha256(Path(dataset.samples[i][0]).read_bytes()).digest() for i in training
    }
    validation = []
    seen = set(training_hashes)
    for i in order[boundary:]:
        digest = hashlib.sha256(Path(dataset.samples[i][0]).read_bytes()).digest()
        if digest not in seen:
            validation.append(i)
            seen.add(digest)
    return dataset, training, validation


def add_noise(images, times, noise):
    signal = ddpm.alphas_bar_sqrt[times, None, None, None]
    noise_scale = ddpm.one_minus_alphas_bar_sqrt[times, None, None, None]
    return signal * images + noise_scale * noise


def validation_batch(images):
    generator = torch.Generator().manual_seed(43)
    times = torch.randint(ddpm.num_steps, (len(images),), generator=generator).to(images.device)
    noise = torch.randn(images.shape, generator=generator).to(images.device)
    return add_noise(images, times, noise), times, noise


@torch.inference_mode()
def denoising_mse(model, inputs, labels):
    noisy, times, noise = inputs
    losses = [
        (model(x, t, y) - target).square().sum()
        for x, t, y, target in zip(noisy.split(32), times.split(32), labels.split(32), noise.split(32))
    ]
    return (torch.stack(losses).sum() / noise.numel()).item()


def build_model(kind, num_classes):
    if kind == "compact":
        return ddpm.Diffuser(ddpm.num_steps, num_classes)
    return FlowerUNet(num_classes)


def load_model(path, kind, num_classes, device):
    model = build_model(kind, num_classes).to(device, memory_format=torch.channels_last).eval()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=["compact", "unet"], required=True)
    parser.add_argument("--size", type=int, choices=[24, 48], required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path(ddpm.data_root),
                        help="ImageFolder directory containing one subdirectory per flower species.")
    parser.add_argument("--initial", type=Path)
    args = parser.parse_args()
    if args.steps < 1 or (args.kind == "compact" and args.size != 24):
        parser.error("Use positive training steps and 24px for the compact model.")
    torch.manual_seed(17)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device(ddpm.device)
    dataset, training, validation = dataset_and_split(args.size, args.data_root)
    classes = len(dataset.classes)
    images = torch.stack([image for image, _ in dataset]).to(device, memory_format=torch.channels_last)
    images.mul_(2).sub_(1)
    labels = torch.tensor(dataset.targets, device=device)
    train_ids = torch.tensor(training, device=device)
    valid_ids = torch.tensor(validation, device=device)
    valid_inputs = validation_batch(images[valid_ids])
    valid_labels = labels[valid_ids]

    model = build_model(args.kind, classes).to(device, memory_format=torch.channels_last)
    if args.initial:
        model.load_state_dict(torch.load(args.initial, map_location="cpu", weights_only=True))
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    model_parameters = list(model.parameters())
    ema_parameters = list(ema.parameters())
    lr = 3e-4 if args.initial else 8e-4
    optimizer = torch.optim.AdamW(model_parameters, lr=lr, fused=device.type == "cuda")
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    batch_size = 32
    args.output.mkdir(parents=True, exist_ok=False)
    history = []
    best = float("inf")
    started = perf_counter()
    for step in range(1, args.steps + 1):
        if (step - 1) % ((len(training) + batch_size - 1) // batch_size) == 0:
            batches = iter(train_ids[torch.randperm(len(training), device=device)].split(batch_size))
        ids = next(batches)
        clean, flower = images[ids], labels[ids]
        if args.kind == "unet":
            flip = torch.rand(len(clean), 1, 1, 1, device=device) < 0.5
            clean = torch.where(flip, clean.flip(3), clean)
            flower = torch.where(torch.rand(len(flower), device=device) < 0.15, classes, flower)
        times = torch.randint(ddpm.num_steps, (len(clean),), device=device)
        noise = torch.randn_like(clean)
        noisy = add_noise(clean, times, noise).contiguous(memory_format=torch.channels_last)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            predicted = model(noisy, times, flower)
        loss = F.mse_loss(predicted.float(), noise)
        loss.backward()
        nn.utils.clip_grad_norm_(model_parameters, 1.0)
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema_parameters, model_parameters, max(0.001, 1 / (step + 1)))
        if step == 1 or step % 1000 == 0 or step == args.steps:
            validation_mse = denoising_mse(ema, valid_inputs, valid_labels)
            record = {"step": step, "validation_mse": validation_mse}
            history.append(record)
            print(f"{args.kind} {args.size}px {step}/{args.steps}: validation {validation_mse:.5f}", flush=True)
            if validation_mse < best:
                best = validation_mse
                best_step = step
                torch.save(ema.state_dict(), args.output / "ema.pth")
    metadata = {
        "kind": args.kind, "size": args.size, "steps": args.steps, "batch_size": batch_size,
        "data_root": str(args.data_root), "diffusion_steps": ddpm.num_steps,
        "learning_rate": lr, "device": str(device), "bf16": amp,
        "train_images": len(training), "validation_images": len(validation),
        "classes": dataset.class_to_idx, "best_step": best_step, "best_validation_mse": best,
        "parameters": sum(p.numel() for p in model_parameters),
        "seconds": perf_counter() - started, "history": history,
        "initial": args.initial.name if args.initial else None,
    }
    (args.output / "metrics.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
