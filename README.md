# QSecureCBIRNet

QSecureCBIRNet is an image retrieval system that combines Vision Transformer (ViT) feature extraction, attention-based feature refinement, a four-qubit quantum circuit module, binary hashing, and cryptographic protection for image retrieval.

The system supports dataset preparation, model training, encrypted index creation, retrieval evaluation, and authenticated image queries.

## Key Features

- **Vision Transformer (ViT):** Extracts visual features from input images.
- **Attention-based feature refinement:** Combines multi-level features and applies channel and spatial attention.
- **Quantum feature module:** Uses a four-qubit circuit to transform image features. The default implementation uses a differentiable PyTorch state-vector simulator.
- **Binary hashing:** Converts image representations into compact binary codes.
- **Protected representations:** Applies keyed transformations to image patches, binary codes, and embeddings.
- **Encrypted index storage:** Uses AES-GCM authenticated encryption to protect the retrieval index.
- **Authenticated retrieval:** Verifies signed, time-limited tokens and checks request freshness and nonce reuse.
- **Retrieval evaluation:** Calculates mAP, Precision, Recall, and F1-score at multiple retrieval cutoffs.

## Project Structure

```text
QSecureCBIRNet/
├── qsecure/
│   ├── __init__.py
│   ├── core.py
│   └── data.py
├── tests/
│   └── test_core.py
├── validation/
│   ├── history.json
│   └── metrics.json
├── analyze.py
├── requirements.txt
├── run.py
└── README.md
```

## Requirements

- Python 3.10 or later
- pip
- Git (optional, for cloning the repository)
- CUDA-compatible GPU (optional; CPU execution is supported)

The main Python packages are listed in `requirements.txt`, including PyTorch, timm, PennyLane, NumPy, scikit-learn, SciPy, cryptography, Pillow, Matplotlib, and pytest.

## Installation

### 1. Open the project directory

```bash
cd QSecureCBIRNet
```

### 2. Create a virtual environment

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**Linux / Ubuntu / WSL:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Verify the installation

```bash
python -m pytest -q
```

## Datasets

The data preparation module supports the following datasets:

| Dataset | Dataset identifier | Required files / layout |
|---|---|---|
| Caltech-101 | `caltech101` | Image files organized in class folders. The `BACKGROUND_Google` folder is excluded. |
| MIRFlickr | `mirflickr` | `im<number>.jpg` images and concept annotation `.txt` files inside an `annotations` directory. |
| NIH ChestX-ray14 | `chestxray14` | PNG images and a `Data_Entry_2017*.csv` metadata file containing image names, finding labels, and patient IDs. |

Download the dataset from its official source and extract it into a local directory. Keep the original dataset files unchanged.

### Dataset preparation notes

- Caltech-101 images are labelled using their class-folder names.
- MIRFlickr images are included when matching concept annotations are available.
- NIH ChestX-ray14 labels are read from the metadata CSV. The patient ID is used as the grouping identifier.
- The preparation step creates a CSV manifest with the columns `path`, `labels`, `group`, and `split`.
- The manifest defines the `train`, `val`, `query`, and `gallery` partitions.
- For NIH ChestX-ray14, partitioning is performed by patient group so that images from the same patient remain in the same partition.
- For datasets where stratified splitting cannot be performed, the preparation code uses its fallback partitioning procedure.

## Workflow

The normal workflow consists of four main stages:

1. Prepare the dataset manifest.
2. Train the image retrieval model.
3. Build the protected image index.
4. Evaluate retrieval performance or submit an authenticated image query.

## 1. Prepare the Dataset

Run the preparation command from the project root.

**Caltech-101:**

```bash
python run.py prepare --root /path/to/caltech101 --dataset caltech101 --manifest caltech.csv
```

**MIRFlickr:**

```bash
python run.py prepare --root /path/to/mirflickr --dataset mirflickr --manifest mirflickr.csv
```

**NIH ChestX-ray14:**

```bash
python run.py prepare --root /path/to/nih-chestxray14 --dataset chestxray14 --manifest chestxray14.csv
```

Replace the example paths with the actual locations of the extracted datasets.

After preparation, check that the manifest file exists and contains valid image paths, labels, group identifiers, and split assignments.

## 2. Train the Model

Use the manifest created in the previous step.

```bash
python run.py train --manifest caltech.csv --out runs/caltech --epochs 100 --batch 32 --seed 0
```

For MIRFlickr:

```bash
python run.py train --manifest mirflickr.csv --out runs/mirflickr --epochs 100 --batch 32 --seed 0
```

For NIH ChestX-ray14:

```bash
python run.py train --manifest chestxray14.csv --out runs/chestxray14 --epochs 100 --batch 32 --seed 0
```

During training, the program:

- Loads the training and validation partitions.
- Extracts image features using the selected model configuration.
- Applies feature refinement and the quantum feature module when enabled.
- Learns binary image representations.
- Optimizes the retrieval and privacy-related training objectives.
- Evaluates validation retrieval performance after each epoch.
- Saves the best model checkpoint and training history.

The output directory contains the trained model, key file, and training history.

### Optional training settings

**Use a smaller model configuration:**

```bash
python run.py train --manifest caltech.csv --out runs/caltech_tiny --tiny --epochs 100 --batch 32
```

**Disable pretrained initialization:**

```bash
python run.py train --manifest caltech.csv --out runs/caltech_no_pretrained --no-pretrained
```

**Disable the quantum feature module:**

```bash
python run.py train --manifest caltech.csv --out runs/caltech_no_quantum --no-quantum
```

**Disable attention:**

```bash
python run.py train --manifest caltech.csv --out runs/caltech_no_attention --no-attention
```

**Disable the protection transformations:**

```bash
python run.py train --manifest caltech.csv --out runs/caltech_no_protection --no-protection
```

Use a separate output directory for each model configuration.

## 3. Create the Encrypted Image Index

After successful training, create the image index using the gallery partition.

```bash
python run.py index --manifest caltech.csv --out runs/caltech
```

For other datasets, provide the corresponding manifest and training output directory.

```bash
python run.py index --manifest mirflickr.csv --out runs/mirflickr
```

```bash
python run.py index --manifest chestxray14.csv --out runs/chestxray14
```

The indexing stage:

- Loads the trained model.
- Extracts binary representations from gallery images.
- Applies the configured protection transformation.
- Stores image codes, labels, and image identifiers in an encrypted index file.

The encrypted index is saved as:

```text
runs/<dataset>/index.aes
```

## 4. Evaluate Image Retrieval

Run evaluation using the query and gallery partitions.

```bash
python run.py evaluate --manifest caltech.csv --out runs/caltech
```

The evaluation stage compares query image codes with the encrypted gallery index and calculates retrieval metrics.

The following metrics are reported:

| Metric | Description |
|---|---|
| mAP | Mean Average Precision across query images |
| Precision@K | Proportion of relevant images among the top K retrieved results |
| Recall@K | Proportion of relevant gallery images retrieved in the top K results |
| F1@K | Harmonic mean of Precision@K and Recall@K |

The default retrieval cutoffs are:

```text
K = 1, 5, 10, 20, 50
```

Evaluation results are saved in:

```text
runs/<dataset>/metrics.json
```

## 5. Authenticated Image Retrieval

The retrieval command accepts an image query and requires a valid authentication token, a unique nonce, and a current timestamp.

### Step 1: Create an authentication token

Run the following Python command from the project root. Replace the output directory with the directory used during training.

```bash
python -c "import time; from pathlib import Path; from qsecure.core import Protection; key=Path('runs/caltech/master.key').read_bytes(); print(Protection(key).token('user1', time.time()+300))"
```

Copy the token printed in the terminal.

### Step 2: Submit an image query

```bash
python run.py retrieve --out runs/caltech --query /path/to/query.jpg --token "PASTE_TOKEN_HERE" --nonce "unique-request-001" --timestamp UNIX_TIMESTAMP
```

Replace:

- `/path/to/query.jpg` with the path to the query image.
- `PASTE_TOKEN_HERE` with the token created in Step 1.
- `unique-request-001` with a new, unused nonce for this request.
- `UNIX_TIMESTAMP` with the current Unix timestamp in seconds.

To obtain the current Unix timestamp using Python:

```bash
python -c "import time; print(time.time())"
```

The retrieval process verifies the token, checks the request timestamp, rejects reused nonces, processes the query image, and returns the identifiers of the top 10 matching gallery images.

## Security and Key Management

- The project uses a 32-byte master key stored in `master.key`.
- HKDF with SHA-256 derives separate keys for the protection operations.
- AES-GCM provides authenticated encryption for the stored image index.
- HMAC-SHA256 is used to verify authentication tokens.
- Nonces are recorded in a local SQLite database to prevent reuse.
- Retrieval activity is written to a local hash-linked audit log.

**Important:** Keep `master.key` private and separate from shared index files. Anyone who obtains the key may be able to access protected data. The original dataset images remain in their source locations; the index encryption does not encrypt those original files. The local audit log is not an externally secured audit service.

## Analyze Multiple Training Runs

The `analyze.py` script combines evaluation metrics from multiple completed runs and calculates summary statistics.

Example:

```bash
python analyze.py runs/caltech_seed0 runs/caltech_seed1 runs/caltech_seed2 --out runs/caltech_summary
```

Each input directory must contain a `metrics.json` file.

The summary directory contains:

```text
runs/caltech_summary/
├── summary.json
├── precision.png
└── precision.pdf
```

## Run Tests

Execute the test suite from the project root:

```bash
python -m pytest -q
```

The tests cover:

- Protected binary-code distance calculation.
- AES-GCM index encryption and decryption.
- Quantum module output and gradient flow.

## Output Directory Structure

After completing the workflow, the output directory will contain files similar to the following:

```text
runs/
└── caltech/
    ├── master.key
    ├── model.pt
    ├── history.json
    ├── index.aes
    ├── metrics.json
    ├── replay.db
    └── audit.jsonl
```

The files are created by different stages of the workflow:

| File | Purpose |
|---|---|
| `master.key` | Stores the master key used by the protection module |
| `model.pt` | Stores the trained model checkpoint and configuration |
| `history.json` | Stores epoch-wise training loss and validation mAP |
| `index.aes` | Stores the encrypted gallery index |
| `metrics.json` | Stores image retrieval evaluation metrics |
| `replay.db` | Stores previously used authentication nonces |
| `audit.jsonl` | Stores retrieval activity records |

## Important Notes

- Run commands from the `QSecureCBIRNet` project root.
- Use the same output directory and master key for training, indexing, evaluation, and retrieval for a given model run.
- Do not delete or replace `master.key` after creating the encrypted index. A different key will prevent the existing index from being decrypted.
- Use a new nonce for every authenticated retrieval request.
- Keep dataset manifests and image paths accessible when running training, indexing, and evaluation.
- The default model uses a pretrained ViT configuration. Downloading pretrained weights may require an internet connection on the first run.
- The PyTorch quantum simulator is the default backend. PennyLane can be selected with `--backend pennylane`; finite-shot execution can be configured with `--shots`.
- GPU execution is selected automatically when CUDA is available; otherwise, the program runs on CPU.

## License

Add the applicable license and dataset-specific usage terms before distributing the project.
