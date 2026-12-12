"""Sample the Flower16 latent diffusion adapter or its pretrained control."""
import argparse
from pathlib import Path
from tempfile import mkdtemp

import torch
from torch import nn
from PIL import Image
from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer
from safetensors.torch import load_file

BASE = Path('../../pretrained/tiny-sd')
RESULTS = Path('experiments/diffusion_quality/tinysd_flower16')
FLOWERS = {
    'astilbe': 'astilbe with feathery plumes of tiny flowers',
    'bellflower': 'campanula bellflowers with violet bell-shaped blossoms',
    'black_eyed_susan': 'black-eyed Susan with yellow rays and a dark brown center',
    'calendula': 'calendula pot marigold with layered orange petals',
    'california_poppy': 'California poppy with silky cup-shaped orange petals',
    'carnation': 'carnation flower with ruffled petals',
    'common_daisy': 'common daisy with small white rays around a yellow disc',
    'coreopsis': 'coreopsis tickseed flower with notched yellow rays',
    'daffodil': 'daffodil flower with a central trumpet',
    'dandelion': 'yellow dandelion flower head with many narrow florets',
    'iris': 'bearded iris flower with upright standards and drooping petals',
    'magnolia': 'magnolia blossom with broad waxy petals on a woody branch',
    'rose': 'garden rose with spiral layers of petals',
    'sunflower': 'sunflower with golden yellow rays around a large seed disc',
    'tulip': 'tulip blossom with smooth cup-shaped petals on a green stem',
    'water_lily': 'water lily with radial petals floating on a pond',
}


def caption(flower):
    return f'A close-up botanical photograph of {FLOWERS[flower]}, in bloom, natural light, detailed petals, in sharp focus.'


def text_features(base, prompts, device):
    tokenizer = CLIPTokenizer.from_pretrained(base / 'tokenizer')
    encoder = CLIPTextModel.from_pretrained(base / 'text_encoder').eval().to(device)
    tokens = tokenizer(prompts, padding='max_length', max_length=tokenizer.model_max_length,
                       truncation=True, return_tensors='pt')
    with torch.no_grad():
        return encoder(tokens.input_ids.to(device)).last_hidden_state.detach()


class LowRankLinear(nn.Module):
    def __init__(self, original, rank=4):
        super().__init__()
        self.original = original
        self.down = nn.Linear(original.in_features, rank, bias=False)
        self.up = nn.Linear(rank, original.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.original(x) + self.up(self.down(x.float())).to(x.dtype)


def insert_adapters(unet):
    for name, block in list(unet.named_modules()):
        if name.endswith('.attn2'):
            for key in ('to_k', 'to_v'):
                setattr(block, key, LowRankLinear(getattr(block, key)))


def merge_adapter(unet, path):
    weights = load_file(str(path))
    used = set()
    with torch.no_grad():
        for name, layer in unet.named_modules():
            if name.endswith(('.attn2.to_k', '.attn2.to_v')):
                up, down = name + '.up.weight', name + '.down.weight'
                layer.weight.add_((weights[up] @ weights[down]).to(layer.weight))
                used.update([up, down])
    if used != set(weights):
        raise ValueError('Adapter and base architecture differ.')


class FlowerGenerator:
    def __init__(self, base, adapter=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else
                                   'mps' if torch.backends.mps.is_available() else 'cpu')
        self.dtype = torch.float16 if self.device.type == 'cuda' else torch.float32
        self.names = list(FLOWERS)
        self.conditions = text_features(base, [''] + [caption(f) for f in self.names], self.device).to(self.dtype)
        self.unet = UNet2DConditionModel.from_pretrained(base / 'unet', use_safetensors=False, low_cpu_mem_usage=False).eval()
        if adapter is not None:
            merge_adapter(self.unet, adapter)
        self.unet.to(self.device, self.dtype)
        self.vae = AutoencoderKL.from_pretrained(base / 'vae', use_safetensors=False, low_cpu_mem_usage=False).eval().to(self.device)
        self.scheduler = DPMSolverMultistepScheduler.from_pretrained(base / 'scheduler')

    @torch.inference_mode()
    def sample(self, flower, seed, steps=25, guidance=7.0):
        self.scheduler.set_timesteps(steps, device=self.device)
        rng = torch.Generator().manual_seed(seed)
        z = torch.randn(1, 4, 64, 64, generator=rng).to(self.device, self.dtype)
        z = z * self.scheduler.init_noise_sigma
        context = self.conditions[[0, self.names.index(flower) + 1]]
        for t in self.scheduler.timesteps:
            scaled = self.scheduler.scale_model_input(torch.cat((z, z)), t)
            uncond, cond = self.unet(scaled, t, context).sample.chunk(2)
            prediction = uncond + guidance * (cond - uncond)
            z = self.scheduler.step(prediction, t, z).prev_sample
        pixels = self.vae.decode(z.float() / self.vae.config.scaling_factor).sample
        if not torch.isfinite(pixels).all():
            raise RuntimeError('Non-finite output from the image decoder.')
        rgb = ((pixels[0].clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0)
        return Image.fromarray(rgb.cpu().numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--flower', choices=sorted(FLOWERS), default='sunflower')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--steps', type=int, default=25)
    parser.add_argument('--count', type=int, default=1)
    parser.add_argument('--base', type=Path, default=BASE)
    parser.add_argument('--adapter', type=Path, default=RESULTS / 'adapter.safetensors')
    parser.add_argument('--base-only', action='store_true')
    parser.add_argument('--list-classes', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('experiments/flower_samples'))
    args = parser.parse_args()
    if args.list_classes:
        print(', '.join(FLOWERS))
        return
    if args.count < 1 or not 2 <= args.steps <= 1000:
        parser.error('Use a positive count and between 2 and 1000 sampling steps.')
    torch.set_num_threads(4)
    model = FlowerGenerator(args.base, None if args.base_only else args.adapter)
    args.output.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix=f'{args.flower}_{args.seed}_', dir=args.output))
    for i in range(args.count):
        model.sample(args.flower, args.seed + i, args.steps).save(folder / f'{i + 1:03d}.png')
    print(folder.resolve())


if __name__ == '__main__':
    main()
