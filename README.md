# SSR-LM inference

## Setup

Use Python 3.10. The verified environment is Python 3.10.12, PyTorch 2.5.1+cu124, and NumPy 1.26.4. For GPU inference, install the CUDA-enabled PyTorch 2.5.1 build suitable for your GPU.

```bash
python -m pip install -r requirements.txt
```

Download the checkpoints from [Google Drive](https://drive.google.com/drive/folders/1Hw8V-K0bb1joZcJxxqM502fWZGj9XOHr?usp=drive_link).

Place the `.pt` files directly in `weights/` without renaming them. If downloaded as an archive, extract it first. To use another checkpoint directory, pass `--weights-dir` when running inference.

| Model (`--model`) | Checkpoint | Output |
| --- | --- | --- |
| `8m` | `base_8m.pt` | Nucleotide embeddings |
| `150m` | `base_150m.pt` | Nucleotide embeddings |
| `650m` | `base_650m.pt` | Nucleotide embeddings |
| `pdb2023` | `pdb2023.pt` | Contact probabilities |

## Dataset

### PDB2023

The complete 602-sequence benchmark is included in [datasets/PDB2023.zip](datasets/PDB2023.zip) (approximately 1.35 MB), with the original 424/61/117 train/validation/test split.

### Other datasets and data sources

The following resources were used in the paper. The links point to the original data sources; filtering, data splits, and evaluation subsets are described in the paper.

| Dataset / resource | Source / download | Reference |
| --- | --- | --- |
| ArchiveII | [Mathews Lab dataset listing](https://rna.urmc.rochester.edu/publications.html); [MXfold2 benchmark distribution](https://github.com/mxfold/mxfold2/releases/download/v0.1.1/archiveII.tar.gz) (alternative download) | Mathews (2019), [How to benchmark RNA secondary structure prediction accuracy](https://doi.org/10.1016/j.ymeth.2019.04.003). |
| bpRNA | [Official bpRNA-1m downloads](https://bprna.cgrb.oregonstate.edu/download.php) | Danaee et al. (2018), [bpRNA: large-scale automated annotation and analysis of RNA secondary structure](https://doi.org/10.1093/nar/gky285). |
| ATOM-1 PDB benchmark | [Author supplementary data](https://www.biorxiv.org/content/10.1101/2023.12.13.571579v1.supplementary-material) for PDB IDs and splits | Boyd et al. (2023), [ATOM-1: A Foundation Model for RNA Structure and Function Built on Chemical Mapping Data](https://doi.org/10.1101/2023.12.13.571579). |
| MARS (pre-training sequences) | [MARS v1.0, OMIX003037](https://ngdc.cncb.ac.cn/omix/release/OMIX003037) | Chen et al. (2024), [MARS and RNAcmap3: The Master Database of All Possible RNA Sequences Integrated with RNAcmap for RNA Homology Search](https://doi.org/10.1093/gpbjnl/qzae018). |

## Run

```bash
python infer.py --model pdb2023 --input examples/example.fasta --output outputs/contacts
python infer.py --model 650m --input examples/example.fasta --output outputs/embeddings
```

The default device is `cuda:0`. Use `--device cpu` for CPU inference. Multiple FASTA records are supported; `--batch-size` defaults to 1. Output directories must be new or empty.

FASTA identifiers must be unique and use letters, digits, underscores, periods, or hyphens. Sequences are uppercased and U is converted to T. IUPAC ambiguity codes and X are accepted. Invalid bases and overlength sequences raise errors. EOS is appended and excluded from saved nucleotide outputs.

Each record produces a float32 NumPy file:

- Base models: `<id>.embeddings.npy`, shape `L x hidden_size`.
- Contact models: `<id>.probabilities.npy`, shape `L x L`.

`summary.json` lists the output files. Contact probabilities are symmetric and are saved without thresholding or structural decoding. The contact CNN processes EOS and padding before cropping to nucleotide length, so batch composition can affect sequence boundaries. Use batch size 2 when comparing with the existing benchmark runs.

## License and attribution

The SSR-LM source code is released under the [MIT License](LICENSE).
The encoder is adapted from [Andrej Karpathy's llama2.c](https://github.com/karpathy/llama2.c).
The upstream copyright notice and MIT license terms are retained; see [Third-party notices](THIRD_PARTY_NOTICES.md) for the adapted component and SSR-LM modifications.
