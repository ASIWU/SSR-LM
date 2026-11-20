#!/usr/bin/env python3
"""Extract SSR-LM embeddings or predict RNA contact probabilities from FASTA."""
import argparse
import json
from pathlib import Path
import re


def read_fasta(path):
    records, name, sequence = [], None, []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith('>'):
            if name is not None:
                records.append((name, ''.join(sequence)))
            name, sequence = line[1:].strip(), []
            if not re.fullmatch(r'[A-Za-z0-9_.-]+', name) or name in ('.', '..'):
                raise ValueError('FASTA IDs must use letters, digits, underscores, periods or hyphens')
        else:
            if name is None:
                raise ValueError('FASTA must start with >identifier')
            sequence.append(line)
    if name is not None:
        records.append((name, ''.join(sequence)))
    if not records:
        raise ValueError('No FASTA records found')
    if len({name for name, _ in records}) != len(records):
        raise ValueError('FASTA IDs must be unique')
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['8m', '150m', '650m', 'pdb2023'], required=True)
    parser.add_argument('--input', required=True, help='FASTA file')
    parser.add_argument('--output', required=True, help='New or empty output directory')
    parser.add_argument('--weights-dir', help='Directory containing the checkpoint files')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=1)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    records = read_fasta(args.input)
    out = Path(args.output)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error('--output must be a new or empty directory')

    import numpy as np
    import torch
    from ssr_lm.loading import CONTACT_MODELS, load_model
    from ssr_lm.tokenizer import Tokenizer, normalize_sequence

    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable; use a GPU session or --device cpu')
    records = [(name, normalize_sequence(seq)) for name, seq in records]
    model, config = load_model(args.model, device, args.weights_dir)
    if any(len(seq) + 1 > config.max_seq_len for _, seq in records):
        parser.error(f'Sequences must fit within {config.max_seq_len - 1} nucleotides')
    tokenizer = Tokenizer()
    contacts = args.model in CONTACT_MODELS
    kind = 'probabilities' if contacts else 'embeddings'
    out.mkdir(parents=True, exist_ok=True)
    files = []
    with torch.inference_mode():
        for offset in range(0, len(records), args.batch_size):
            batch = records[offset:offset + args.batch_size]
            inputs = tokenizer.encode_batch([seq for _, seq in batch], device)
            result = model(inputs['input_ids'], inputs['attention_mask'])
            if contacts:
                result = torch.sigmoid(result)
            for (name, seq), prediction in zip(batch, result.float().cpu().numpy()):
                length = len(seq)
                prediction = prediction[:length, :length] if contacts else prediction[:length]
                filename = f'{name}.{kind}.npy'
                np.save(out / filename, prediction, allow_pickle=False)
                files.append({'id': name, 'length': length, 'file': filename})
    summary = {'model': args.model, 'output_type': kind, 'batch_size': args.batch_size, 'files': files}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
