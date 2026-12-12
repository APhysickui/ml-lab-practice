"""Compare class-conditioned samples and deterministic DDIM step counts."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import matplotlib.pyplot as plt
import torch

import diffusion as baseline
import diffusion_conditional as conditional


@torch.inference_mode()
def ddim_sample(model, noise, labels, steps):
    times = torch.linspace(conditional.num_steps - 1, 0, steps).round().long().tolist()
    image = noise.clone()
    for time, previous in zip(times, times[1:] + [-1]):
        t = torch.full((len(image),), time, dtype=torch.long, device=image.device)
        predicted = model(image, t, labels)
        alpha_bar = conditional.alphas_bar[time]
        previous_alpha_bar = (
            conditional.alphas_bar[previous] if previous >= 0 else torch.ones_like(alpha_bar)
        )
        clean = (image - (1 - alpha_bar).sqrt() * predicted) / alpha_bar.sqrt()
        image = previous_alpha_bar.sqrt() * clean + (1 - previous_alpha_bar).sqrt() * predicted
    return image


def save_grid(rows, columns, path):
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(len(columns) * 1.4 + 1, len(rows) * 1.4))
    for index, (name, images) in enumerate(rows):
        for column, image in enumerate(images):
            ax = axes[index, column]
            pixels = (image.clamp(-1, 1).cpu().permute(1, 2, 0) + 1) / 2
            ax.imshow(pixels, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if index == 0:
                ax.set_title(columns[column])
            if column == 0:
                ax.set_ylabel(name, rotation=0, ha="right", va="center", labelpad=9)
    fig.subplots_adjust(left=0.18, right=0.99, bottom=0.02, top=0.93, wspace=0.10, hspace=0.12)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device(conditional.device)
    metrics = json.loads((args.results / "training_metrics.json").read_text(encoding="utf-8"))
    classes = metrics["class_to_idx"]
    shape = (1, 3, 24, 24)
    model = conditional.Diffuser(conditional.num_steps, len(classes)).to(device).eval()
    model.load_state_dict(torch.load(
        args.results / "Bestmodel_diffusion_conditional.pkl", map_location="cpu", weights_only=True
    ))
    unconditional = baseline.Diffuser(baseline.num_steps).to(device).eval()
    unconditional.load_state_dict(torch.load(
        baseline.model_save_path, map_location="cpu", weights_only=True
    ))

    seeds = (7, 19, 31, 43, 59, 73)
    rows = []
    for name, label in [("Unconditional", None), *classes.items()]:
        samples = []
        for seed in seeds:
            torch.manual_seed(seed)
            if label is None:
                trace = unconditional.sample(shape, baseline.num_steps)
            else:
                trace = model.sample(shape, conditional.num_steps, torch.tensor([label], device=device))
            samples.append(trace[-1][0])
        assert torch.stack(samples).isfinite().all()
        rows.append((name, samples))
    save_grid(rows, [f"Seed {seed}" for seed in seeds], args.results / "matched_seed_classes.png")

    labels = torch.tensor(list(classes.values()), device=device)
    noise = torch.randn(shape, generator=torch.Generator().manual_seed(7)).to(device).expand(len(labels), -1, -1, -1)
    rows = []
    timings = {}
    for steps in (300, 100, 50, 25):
        reference = ddim_sample(model, noise, labels, steps)
        durations = []
        for _ in range(3):
            start = perf_counter()
            sampled = ddim_sample(model, noise, labels, steps)
            if device.type == "cuda":
                torch.cuda.synchronize()
            durations.append(perf_counter() - start)
        torch.testing.assert_close(reference, sampled)
        assert sampled.isfinite().all()
        timings[steps] = median(durations)
        rows.append((f"{steps} steps", sampled))
    save_grid(rows, list(classes), args.results / "ddim_steps.png")
    measurement = {"matched_ddpm_seeds": seeds, "ddim_seed": 7, "device": str(device),
                   "ddim_batch_size": len(labels), "ddim_median_seconds": timings}
    (args.results / "sampling_metrics.json").write_text(json.dumps(measurement, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(measurement, indent=2))


if __name__ == "__main__":
    main()
