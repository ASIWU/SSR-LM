"""Strict loading of the four SSR-LM inference checkpoints."""
from pathlib import Path

import torch

from .encoder import ModelArgs, Transformer
from .head import SecondaryStructurePredictor

WEIGHTS = Path(__file__).resolve().parents[1] / 'weights'
MODELS = {
    '8m': 'base_8m.pt', '150m': 'base_150m.pt', '650m': 'base_650m.pt',
    'pdb2023': 'pdb2023.pt',
}
CONTACT_MODELS = {'pdb2023'}


def load_model(name, device, weights_dir=None):
    path = Path(weights_dir or WEIGHTS) / MODELS[name]
    if not path.is_file():
        raise FileNotFoundError(
            f'Missing {path.name}. Place the checkpoint in weights/ or use --weights-dir.'
        )
    checkpoint = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    config = dict(checkpoint['model_args'])
    config.pop('dropout', None)  # Legacy metadata has no effect on inference.
    args = ModelArgs(**config)
    model = Transformer(args)
    prefix = ''
    if name in CONTACT_MODELS:
        model = SecondaryStructurePredictor(model, args.dim)
        prefix = 'extractor.'
    state = dict(checkpoint['model'])
    # The unused vocabulary projection is tied to the input embedding in these files.
    output_weight = state.pop(prefix + 'output.weight')
    if not torch.equal(output_weight, state[prefix + 'tok_embeddings.weight']):
        raise ValueError('Checkpoint has inconsistent tied embedding weights')
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False), args
