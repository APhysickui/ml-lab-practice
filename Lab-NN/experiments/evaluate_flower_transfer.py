"""Compare improved pixel DDIM, the pretrained base, and Flower16 LoRA on matched seeds."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.models import mobilenet_v3_small
from PIL import Image, ImageDraw, ImageFont

from experiments.flower_transfer import FLOWERS, FlowerGenerator, merge_adapter
from experiments.flower_diffusion_quality import dataset_and_split, ddpm, load_model


@torch.inference_mode()
def old_samples(model, labels, seed):
    """50-step clipped DDIM, CFG 2.5, eta 0.5. Share all noise across labels."""
    device = labels.device
    rng = torch.Generator().manual_seed(seed)
    image = torch.randn(1, 3, 48, 48, generator=rng).to(device).expand(len(labels), -1, -1, -1)
    trajectory_rng = torch.Generator().manual_seed(seed + 308)
    times = torch.linspace(len(ddpm.alphas_bar) - 1, 0, 50).round().long().tolist()
    for t, prev in zip(times, times[1:] + [-1]):
        a = ddpm.alphas_bar[t]
        b = ddpm.alphas_bar[prev] if prev >= 0 else torch.ones_like(a)
        both = torch.cat((image, image))
        classes = torch.cat((torch.full_like(labels, model.null_label), labels))
        uncond, cond = model(both, torch.full_like(classes, t), classes).chunk(2)
        eps = uncond + 2.5 * (cond - uncond)
        clean = ((image - (1-a).sqrt()*eps) / a.sqrt()).clamp(-1, 1)
        eps = (image - a.sqrt()*clean) / (1-a).sqrt()
        sigma = 0.5 * (((1-b)/(1-a))*(1-a/b)).clamp_min(0).sqrt()
        image = b.sqrt()*clean + (1-b-sigma.square()).clamp_min(0).sqrt()*eps
        if prev >= 0:
            image = image + sigma * torch.randn(1, 3, 48, 48, generator=trajectory_rng).to(device)
    pixels = ((image.clamp(-1,1) + 1)*127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    return [Image.fromarray(row) for row in pixels]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('base', 'data-root', 'old-model', 'output', 'classifier-weights'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    root = args.output
    torch.set_num_threads(2)
    names = sorted(FLOWERS)
    seeds = (7, 23, 41)
    methods = ('pixel_ddim', 'base', 'lora')
    # All three systems use the same published integer seeds. Latent shapes differ.
    paths = {}
    def save(method, name, seed, im):
        path = root / 'samples' / method / f'{name}_{seed}.png'
        path.parent.mkdir(parents=True, exist_ok=True)
        im.save(path)
        paths[method, name, seed] = path

    device = torch.device(ddpm.device)
    meta = json.loads((args.old_model/'metrics.json').read_text())
    old = load_model(args.old_model/'ema.pth', 'unet', len(names), device)
    labels = torch.tensor([meta['classes'][n] for n in names], device=device)
    for seed in seeds:
        for name, im in zip(names, old_samples(old, labels, seed)):
            save('pixel_ddim', name, seed, im)
    del old
    new = FlowerGenerator(args.base)
    for method in ('base', 'lora'):
        if method == 'lora':
            merge_adapter(new.unet, root/'adapter.safetensors')
        for seed in seeds:
            for name in names:
                save(method, name, seed, new.sample(name, seed))
            print(f'Generated {method} seed {seed}', flush=True)
    del new
    torch.cuda.empty_cache()

    ds, train_ids, valid_ids = dataset_and_split(160, args.data_root)
    transform = transforms.Compose([transforms.Resize((160, 160)), transforms.ToTensor(),
                                    transforms.Normalize([.485,.456,.406], [.229,.224,.225])])
    ds.transform = transform
    net = mobilenet_v3_small()
    net.load_state_dict(torch.load(args.classifier_weights, map_location='cpu', weights_only=True))
    net.classifier = torch.nn.Identity()
    net.eval().to(device)
    @torch.no_grad()
    def collect(ids):
        xs, ys = [], []
        for x,y in DataLoader(Subset(ds, ids), batch_size=64):
            xs.append(net(x.to(device)))
            ys.append(y.to(device))
        return torch.cat(xs), torch.cat(ys)

    x,y = collect(train_ids)
    mean, scale = x.mean(0), x.std(0).clamp_min(.01)
    def norm(x):
        return F.normalize((x-mean)/scale, dim=1)
    x = norm(x)
    targets = F.one_hot(y, len(names)).float()
    prior = targets.mean(0)
    weights = torch.linalg.solve(x.T @ x + torch.eye(x.shape[1], device=device), x.T @ (targets-prior))
    def predict(x):
        return (norm(x) @ weights + prior).argmax(1)
    x,y = collect(valid_ids)
    scores = {'seeds':seeds, 'real_validation_total':len(y), 'real_validation_correct':int((predict(x)==y).sum()),
              'generated_per_method':len(seeds)*len(names), 'methods':{}}
    for method in methods:
        counts = {}
        for name in names:
            images = torch.stack([transform(Image.open(paths[method,name,s]).convert('RGB')) for s in seeds])
            with torch.no_grad():
                pred = predict(net(images.to(device)))
            counts[name] = int((pred == ds.class_to_idx[name]).sum())
        scores['methods'][method] = {'correct':sum(counts.values()), 'per_class':counts}
    (root/'recognition.json').write_text(json.dumps(scores,indent=2), encoding='utf-8')

    font = ImageFont.load_default(size=18)
    def sheet(filename, rows, columns, cell, label_width):
        canvas=Image.new('RGB',(label_width+len(columns)*(cell+6)+6,34+len(rows)*(cell+6)), '#faf9f5')
        draw=ImageDraw.Draw(canvas)
        for idx, name in enumerate(columns):
            draw.text((label_width+idx*(cell+6),7),name.replace('_',' '),fill='black',font=font)
        for i,(label,method,seed) in enumerate(rows):
            draw.text((4,34+i*(cell+6)+cell//2),label,fill='black',font=font)
            for j,name in enumerate(columns):
                im=Image.open(paths[method,name,seed])
                canvas.paste(im.resize((cell,cell),Image.Resampling.LANCZOS),
                             (label_width+j*(cell+6),34+i*(cell+6)))
        canvas.save(root/filename)
    sheet('comparison.jpg', [('48px DDIM','pixel_ddim',7),('Tiny-SD','base',7),('Flower16 LoRA','lora',7)],
          ['sunflower','tulip','common_daisy','bellflower'],200,145)
    canvas = Image.new('RGB',(4*214,4*234),'#faf9f5')
    draw = ImageDraw.Draw(canvas)
    for i,name in enumerate(names):
        x,y=(i%4)*214,(i//4)*234
        draw.text((x+4,y+3),name.replace('_',' '),fill='black',font=font)
        canvas.paste(Image.open(paths['lora',name,7]).resize((208,208),Image.Resampling.LANCZOS),(x+3,y+24))
    canvas.save(root/'all_classes.jpg',quality=92)
    print(json.dumps(scores),flush=True)

if __name__ == '__main__':
    main()
