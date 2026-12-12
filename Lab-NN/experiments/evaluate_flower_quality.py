"""Evaluate flower generation on matched seeds and sweep classifier-free guidance."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F

from experiments import flower_diffusion_quality as quality


class FlowerClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        layers = []
        for inputs, outputs in ((3, 24), (24, 48), (48, 64)):
            layers += [nn.Conv2d(inputs, outputs, 3, padding=1), nn.GroupNorm(4, outputs),
                       nn.SiLU(), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(2), nn.Flatten())
        self.head = nn.Linear(256, num_classes)

    def forward(self, x):
        return self.head(self.features(x))


def train_classifier(images, labels, indices, num_classes):
    torch.manual_seed(61)
    model = FlowerClassifier(num_classes).to(images.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    for _ in range(25):
        for batch in indices[torch.randperm(len(indices), device=images.device)].split(64):
            x = images[batch]
            flip = torch.rand(len(x), 1, 1, 1, device=x.device) < 0.5
            x = torch.where(flip, x.flip(3), x)
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(model(x), labels[batch]).backward()
            optimizer.step()
    return model.eval()


@torch.inference_mode()
def sample_ddim(model, noise, labels, guidance, steps):
    schedule = quality.ddpm.alphas_bar
    times = torch.linspace(len(schedule) - 1, 0, steps).round().long().tolist()
    image = noise.clone()
    for t, prev in zip(times, times[1:] + [-1]):
        batch_time = torch.full_like(labels, t)
        if guidance == 1:
            predicted = model(image, batch_time, labels)
        else:
            paired = model(
                torch.cat((image, image)), torch.cat((batch_time, batch_time)),
                torch.cat((torch.full_like(labels, model.null_label), labels)),
            )
            uncond, cond = paired.chunk(2)
            predicted = uncond + guidance * (cond - uncond)
        alpha = schedule[t]
        previous = schedule[prev] if prev >= 0 else torch.ones_like(alpha)
        clean = (image - (1 - alpha).sqrt() * predicted) / alpha.sqrt()
        image = previous.sqrt() * clean + (1 - previous).sqrt() * predicted
    return image


@torch.inference_mode()
def features(model, images):
    resized = F.interpolate(images, size=(24, 24), mode="bilinear", align_corners=False, antialias=True)
    return torch.cat([model.features(batch) for batch in resized.split(64)])


def feature_mmd(first, second):
    xx = (1 + first @ first.T).pow(3).mean()
    yy = (1 + second @ second.T).pow(3).mean()
    xy = (1 + first @ second.T).pow(3).mean()
    return (xx + yy - 2 * xy).item()


@torch.inference_mode()
def evaluate(classifier, samples, labels, real_features, real_labels):
    embedded = features(classifier, samples)
    predictions = classifier.head(embedded).argmax(dim=1)
    normalized = F.normalize(embedded)
    records = []
    for label in labels.unique():
        selected = labels == label
        generated = normalized[selected]
        reference = real_features[real_labels == label]
        records.append({
            "label": int(label),
            "target_accuracy": (predictions[selected] == label).float().mean().item(),
            "feature_mmd": feature_mmd(generated, reference),
            "diversity": torch.pdist(generated).mean().item(),
        })
    return {key: sum(row[key] for row in records) / len(records)
            for key in ("target_accuracy", "feature_mmd", "diversity")} | {"per_class": records}


def save_grid(rows, classes, path):
    fig, axes = plt.subplots(len(rows), 6, figsize=(10, 1.38 * len(rows)), squeeze=False)
    for row_index, (name, images) in enumerate(rows):
        for column, ax in enumerate(axes[row_index]):
            pixels = (images[column].clamp(-1, 1).permute(1, 2, 0).cpu() + 1) / 2
            ax.imshow(pixels, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row_index == 0 and column % 2 == 0:
                ax.set_title(classes[column // 2], fontsize=11, loc="left")
            if column == 0:
                ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=10)
    fig.subplots_adjust(left=0.18, right=0.99, bottom=0.02, top=0.94, wspace=0.09, hspace=0.14)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--continued", action="store_true")
    args = parser.parse_args()
    device = torch.device(quality.ddpm.device)
    torch.set_num_threads(2)
    dataset, training, validation = quality.dataset_and_split(24)
    images = torch.stack([x for x, _ in dataset]).to(device).mul_(2).sub_(1)
    labels = torch.tensor(dataset.targets, device=device)
    training = torch.tensor(training, device=device)
    validation = torch.tensor(validation, device=device)
    classes = len(dataset.classes)
    classifier = train_classifier(images, labels, training, classes)
    valid = images[validation]
    valid_labels = labels[validation]
    with torch.inference_mode():
        raw_features = features(classifier, valid)
        predictions = classifier.head(raw_features).argmax(dim=1)
        classifier_accuracy = (predictions == valid_labels).float().mean().item()
        reference = F.normalize(raw_features)
        real_diversity = [torch.pdist(reference[valid_labels == i]).mean().item() for i in range(classes)]
    print(f"Classifier held-out accuracy: {classifier_accuracy:.4f}", flush=True)

    per_class = 32
    targets = torch.arange(classes, device=device).repeat_interleave(per_class)
    selected = [i * per_class + j for i in range(classes) for j in (0, 1)]
    inputs = quality.validation_batch(valid)
    results = []
    galleries = {}
    candidates = (
        ("Compact 150 epochs", "compact", 24, args.baseline),
        ("Compact continued", "compact", 24, args.root / "compact24/ema.pth"),
        ("U-Net 24px", "unet", 24, args.root / "unet24/ema.pth"),
        ("U-Net 48px", "unet", 48, args.root / "unet48/ema.pth"),
    )
    suffix = ""
    if args.continued:
        candidates = tuple(
            (f"U-Net {size}px", "unet", size, args.root / f"unet{size}_continued/ema.pth")
            for size in (24, 48)
        )
        suffix = "_continued"
    for tag, kind, size, path in candidates:
        model = quality.load_model(path, kind, classes, device)
        options = (1.0,) if kind == "compact" else (1.0, 1.5, 2.5, 4.0)
        generator = torch.Generator().manual_seed(83)
        noise = torch.randn((per_class, 3, size, size), generator=generator).to(device)
        noise = noise.repeat(classes, 1, 1, 1)
        mse = quality.denoising_mse(model, inputs, valid_labels) if size == 24 else None
        for guidance in options:
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = perf_counter()
            images_out = torch.cat([
                sample_ddim(model, x, y, guidance, 50)
                for x, y in zip(noise.split(16), targets.split(16))
            ])
            assert torch.isfinite(images_out).all()
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = perf_counter() - start
            images_out = images_out.clamp(-1, 1)
            metrics = evaluate(classifier, images_out, targets, reference, valid_labels)
            label = tag if guidance == 1 else f"{tag}, CFG {guidance:g}"
            results.append({"name": label, "model": tag, "guidance": guidance,
                            "denoising_mse_24px": mse, "sampling_seconds": elapsed, **metrics})
            galleries[label] = images_out[selected].cpu()
            print(label, {k: round(metrics[k], 5) for k in ('target_accuracy', 'feature_mmd', 'diversity')}, flush=True)
    baseline_rows = [(name, galleries[name]) for name, *_ in candidates]
    save_grid(baseline_rows, dataset.classes, args.root / f"models{suffix}.png")
    for size in (24, 48):
        prefix = f"U-Net {size}px"
        save_grid([(name, gallery) for name, gallery in galleries.items() if name.startswith(prefix)],
                  dataset.classes, args.root / f"guidance_{size}{suffix}.png")
    report = {"classifier_validation_accuracy": classifier_accuracy,
              "validation_images": len(validation), "real_feature_diversity": real_diversity,
              "samples_per_class": per_class, "ddim_steps": 50, "results": results}
    (args.root / f"evaluation{suffix}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
