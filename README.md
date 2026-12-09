# QSecureCBIRNet
Research prototype for protected-domain image retrieval using ViT, attention, a four-qubit simulated circuit, and binary hashing.

## Quick start
Python 3.10+ recommended. Install `pip install -r requirements.txt` and run from repository root.

```bash
python -m pytest -q
python run.py demo --out runs/demo
```
The demo uses generated images and a small transformer, not paper datasets. Its metrics are not manuscript results.

## Real data
Download Caltech-101 (https://data.caltech.edu/records/mzrjq-6wc02), MIRFlickr (https://press.liacs.nl/mirflickr/) or NIH ChestX-ray14 (https://docs.cloud.google.com/healthcare-api/docs/resources/public-datasets/nih-chest). Extract locally. NIH requires Data_Entry_2017 CSV and PNG files; MIRFlickr requires im<number>.jpg and concept annotation text files under an annotations directory. Unannotated MIRFlickr images and Caltech background are excluded. NIH No Finding is treated as a label. Inspect the generated manifest and counts before training. Rare-label stratification falls back to random splitting. NIH groups are patient-disjoint.

```bash
python run.py prepare --root /data/caltech --dataset caltech101 --manifest caltech.csv
python run.py train --manifest caltech.csv --out runs/caltech0 --seed 0
python run.py index --manifest caltech.csv --out runs/caltech0
python run.py evaluate --manifest caltech.csv --out runs/caltech0
```
Use `--no-pretrained` for offline random initialization; `--no-quantum`, `--no-attention`, `--no-protection` for component ablations. Use distinct output folders per seed and variant. `--backend pennylane --shots 1024` selects finite-shot experimental mode; it has not been validated in this environment. Default is a differentiable batched PyTorch exact state-vector simulator. Run `python analyze.py runs/caltech0 runs/caltech1` to aggregate completed runs.

## Authentication demo
Generate a short-lived token locally with `Protection(key).token('researcher', time.time()+300)` using the run's master.key bytes. Run `python run.py retrieve --out runs/caltech0 --query image.jpg --token TOKEN --nonce UNIQUE --timestamp UNIX_SECONDS`. The token is a local research credential, not a production identity service. The encrypted index is opened in trusted process memory; Hamming matching uses protected codes. Keep keys separate from indexes in deployment. Source datasets remain local plaintext; this prototype encrypts the index, not the original dataset files. Audit log is a local hash-linked log, not externally anchored or tamper-proof. Similarity and access patterns leak by design.

## Scope and deviations
The tested core includes synthetic training, exact quantum gradients, AES-GCM index storage, and retrieval metrics. Full datasets, pretrained ViT, PennyLane finite-shot mode and GPU execution have not been tested here. Privacy training uses image brightness as a proxy sensitive attribute, not a validated private annotation. Only horizontal flip augmentation is implemented; validation uses a split of validation embeddings. The default training loop uses fixed learning rates rather than manuscript warmup/cosine scheduling. Optional orthogonal embedding transformation exists but hybrid reranking is not wired into the CLI. Full attack suites, published external baselines, full sensitivity analysis and manuscript figure suite are not implemented. No claimed paper metrics are hardcoded. This is a research prototype, not production cryptographic security or a complete replication of the manuscript.
