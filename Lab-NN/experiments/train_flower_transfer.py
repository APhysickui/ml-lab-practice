"""Fit cross-attention LoRA to one complete Flower16 training split."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from safetensors.torch import save_file

from experiments.flower_diffusion_quality import dataset_and_split
from experiments.flower_transfer import FLOWERS, caption, insert_adapters, text_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=8)
    args = parser.parse_args()
    torch.manual_seed(47)
    torch.set_num_threads(2)
    device = torch.device('cuda')
    dtype = torch.bfloat16
    dataset, train_ids, valid_ids = dataset_and_split(256, args.data_root)
    if set(dataset.classes) != set(FLOWERS):
        raise ValueError('Expected all Flower16 class directories.')
    dataset.transform = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(256), transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])
    prompts = [caption(name) for name in dataset.classes]
    context = text_features(args.base, prompts, device).to(dtype)
    vae = AutoencoderKL.from_pretrained(args.base / 'vae', use_safetensors=False, low_cpu_mem_usage=False).eval().requires_grad_(False).to(device, dtype)
    unet = UNet2DConditionModel.from_pretrained(args.base / 'unet', use_safetensors=False, low_cpu_mem_usage=False).requires_grad_(False).to(dtype)
    insert_adapters(unet)
    unet.to(device)
    params = {n: p for n, p in unet.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(params.values(), lr=0.00012)
    scheduler = DDPMScheduler.from_pretrained(args.base / 'scheduler')
    args.output.mkdir(parents=True, exist_ok=False)
    train = DataLoader(Subset(dataset, train_ids), batch_size=args.batch, shuffle=True, num_workers=0)

    @torch.no_grad()
    def encode(batch):
        return vae.encode(batch.to(device, dtype)).latent_dist.mode() * vae.config.scaling_factor

    valid = []
    counts = [0] * len(dataset.classes)
    for i in valid_ids:
        label = dataset.targets[i]
        if counts[label] < 8:
            valid.append(i)
            counts[label] += 1
        if min(counts) == 8:
            break
    validation = []
    for images, labels in DataLoader(Subset(dataset, valid), batch_size=args.batch):
        z = encode(images)
        noise = torch.randn_like(z)
        t = torch.randint(0, scheduler.config.num_train_timesteps, (len(z),), device=device)
        validation.append((scheduler.add_noise(z, noise, t), t, context[labels], noise))

    @torch.no_grad()
    def measure():
        total = 0.
        for z, t, cond, target in validation:
            pred = unet(z, t, cond).sample
            total += F.mse_loss(pred.float(), target.float()).item() * len(z)
        return total / len(valid)

    started = perf_counter()
    initial = measure()
    print(f'Baseline validation {initial:.6f}, {len(train_ids)} training images', flush=True)
    best = float('inf')
    history = []
    for step, (images, labels) in enumerate(train, 1):
        z = encode(images)
        noise = torch.randn_like(z)
        t = torch.randint(0, scheduler.config.num_train_timesteps, (len(z),), device=device)
        noisy = scheduler.add_noise(z, noise, t)
        optimizer.zero_grad(set_to_none=True)
        pred = unet(noisy, t, context[labels]).sample
        loss = F.mse_loss(pred.float(), noise.float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params.values(), 1.)
        optimizer.step()
        if step % 100 == 0 or step == 1:
            print(f'{step}/{len(train)} loss {loss.item():.5f}', flush=True)
        if step % 400 == 0 or step == len(train):
            score = measure()
            history.append({'step': step, 'validation_mse': score})
            if score < best:
                best = score
                best_step = step
                save_file({n:p.detach().cpu().contiguous() for n,p in params.items()},
                          str(args.output / 'adapter.safetensors'))
    metrics = dict(base='segmind/tiny-sd', revision='cad0bd7495fa6c4bcca01b19a723dc91627fe84f',
                   rank=4, lr=0.00012, batch=args.batch, train_images=len(train_ids), steps=step,
                   training_size=256, sampling_size=512, validation_images=len(valid),
                   validation_per_class=counts, pretrained_mse=initial, best_validation_mse=best,
                   best_step=best_step, history=history, trainable_parameters=sum(p.numel() for p in params.values()),
                   classes=dataset.class_to_idx, seconds=perf_counter()-started)
    (args.output/'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
