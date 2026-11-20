"""Character tokenization with the checkpoint vocabulary IDs."""
from pathlib import Path
import torch

class Tokenizer:
    def __init__(self):
        root = Path(__file__).parent / 'vocab'
        self.tokens = (root/'vocab.txt').read_text().splitlines()
        self.ids = {token: i for i, token in enumerate(self.tokens)}

    def encode_batch(self, sequences, device='cpu'):
        length = max(map(len, sequences)) + 1
        ids = torch.full((len(sequences), length), self.ids['<pad>'], dtype=torch.long, device=device)
        for i, seq in enumerate(sequences):
            values = [self.ids.get(c, self.ids['<unk>']) for c in seq] + [self.ids['<eos>']]
            ids[i, :len(values)] = torch.tensor(values, device=device)
        return {'input_ids': ids, 'attention_mask': (ids != self.ids['<pad>']).long()}


def normalize_sequence(seq):
    seq = ''.join(seq.split()).upper().replace('U', 'T')
    if not seq or any(c not in 'ATGCNRYWMKSHDVBX' for c in seq):
        raise ValueError('Expected a nonempty RNA/DNA sequence with IUPAC bases')
    return seq
