"""Generate flowers from a saved conditional model using DDIM."""

import argparse
import json
import math
import re
from pathlib import Path
from tempfile import mkdtemp

from PIL import Image
import torch

from experiments.evaluate_flower_quality import sample_ddim
from experiments.flower_diffusion_quality import ddpm, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir", type=Path, default=Path("experiments/diffusion_quality/unet48_continued"),
        help="Path to the training output containing ema.pth and metrics.json.",
    )
    parser.add_argument("--list-classes", action="store_true")
    parser.add_argument("--flower", help="Flower name printed by --list-classes.")
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float)
    parser.add_argument("--output", type=Path, default=Path("experiments/flower_samples"))
    args = parser.parse_args()

    metadata_path = args.model_dir / "metrics.json"
    if not metadata_path.is_file():
        parser.error(f"Cannot find training metadata at {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    classes = metadata["classes"]
    if args.list_classes:
        for flower, index in sorted(classes.items(), key=lambda pair: pair[1]):
            print(f"{index}: {flower}")
        return
    if args.flower not in classes:
        parser.error(f"Choose --flower from: {', '.join(classes)}")
    if args.count < 1 or not 2 <= args.steps <= ddpm.num_steps:
        parser.error(f"Use a positive --count and --steps between 2 and {ddpm.num_steps}.")
    if metadata.get("diffusion_steps", ddpm.num_steps) != ddpm.num_steps:
        parser.error("The checkpoint needs a different diffusion schedule.")
    default_guidance = 2.5 if metadata["kind"] == "unet" else 1.0
    guidance = args.guidance if args.guidance is not None else default_guidance
    if not math.isfinite(guidance) or guidance < 0 or (metadata["kind"] == "compact" and guidance != 1):
        parser.error("Use finite, non-negative guidance. The compact model only supports 1.")

    torch.set_num_threads(2)
    device = torch.device(ddpm.device)
    model = load_model(args.model_dir / "ema.pth", metadata["kind"], len(classes), device)
    size = metadata["size"]
    generator = torch.Generator().manual_seed(args.seed)
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", args.flower).strip("_") or "flower"
    args.output.mkdir(parents=True, exist_ok=True)
    # Create new files for each invocation, including repeated tests with the same seed.
    run = Path(mkdtemp(prefix=f"{stem}_{args.seed}_", dir=args.output))
    for start in range(0, args.count, 8):
        batch = min(8, args.count - start)
        noise = torch.randn((batch, 3, size, size), generator=generator).to(device)
        labels = torch.full((batch,), classes[args.flower], dtype=torch.long, device=device)
        samples = sample_ddim(model, noise, labels, guidance, args.steps)
        if not torch.isfinite(samples).all():
            raise RuntimeError("Sampling produced non-finite pixels. Try lower guidance.")
        pixels = ((samples.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
        for offset, sample in enumerate(pixels.permute(0, 2, 3, 1).cpu().numpy()):
            Image.fromarray(sample).save(run / f"{start + offset + 1:03d}.png")
    settings = {
        "model_dir": str(args.model_dir), "flower": args.flower, "resolution": size,
        "count": args.count, "seed": args.seed, "ddim_steps": args.steps,
        "guidance": guidance, "device": str(device),
    }
    (run / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.count} {args.flower} samples to {run.resolve()}")


if __name__ == "__main__":
    main()
