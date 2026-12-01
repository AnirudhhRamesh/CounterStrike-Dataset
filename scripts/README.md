# Pipeline Installation & Dataset Generation

This guide covers installing the full toolchain and generating CounterStrike datasets locally or on AWS from raw CS2 `.dem` files.

---

## Installation

Python **3.12** on **Linux x86-64** and [`uv`](https://docs.astral.sh/uv/) are required.

```bash
git clone https://github.com/AnirudhhRamesh/CounterStrike-Dataset.git
cd CounterStrike-Dataset
```

Install only the extras you need:

```bash
# Read released WebDataset shards, inspect rounds in the visualizer, or run preprocessing/QA/packing
uv sync --extra dataset

# Add GPU mask generation (ModernGL)
uv sync --extra dataset --extra masks

# Full local + cloud toolchain (dataset, renderer, masks, AWS workers, Hugging Face upload)
uv sync --extra dataset --extra renderer --extra masks --extra infra --extra upload
```

If you plan to run the full local annotation pipeline (including exporting CS2 game models for masks), run the setup helper, which installs the pinned .NET SDK, builds `tools/annotations/AssetExporter.csproj`, syncs the `dataset` and `masks` extras, and verifies the asset tools:

```bash
./scripts/setup.sh
```

---

## Generating Datasets from CS2 Demos

The pipeline runs five stages in order — **preprocess → render → postprocess → annotate → pack** — followed by **finalize** (and optional **upload** to Hugging Face).

### Host prerequisites for rendering

Rendering executes headless CS2 inside Docker with Vulkan/NVENC frame capture and requires:

- Linux x86-64 with an NVIDIA GPU, NVIDIA driver, Xorg (`Xorg`, `xauth`), Docker, and the NVIDIA Container Toolkit.
- A local Steam + Counter-Strike 2 installation (discovered via `STEAM_ROOT`, defaulting to `~/.steam/debian-installation`).
- The Steam container AppArmor profile and `counterstrike-nvenc` Docker image built from the repository root:

```bash
sudo install -m 644 src/CounterStrike/renderer/docker/apparmor.profile /etc/apparmor.d/counterstrike-steam
sudo apparmor_parser -r /etc/apparmor.d/counterstrike-steam
sudo docker build -t counterstrike-nvenc -f src/CounterStrike/renderer/docker/Dockerfile .
```

### Local execution

Run the full pipeline on a single `.dem` file or a directory of demos:

```bash
.venv/bin/python scripts/generate_dataset.py \
  --executor local \
  --demos /path/to/demos \
  --output /path/to/run \
  --stage all
```

Intermediate working files are saved under `/path/to/run/work/` and the finalized public dataset is written to `/path/to/run/dataset/`. Rerunning with the same `--output` and configuration resumes and reuses completed clips and matches.

Use `generate_dataset.py --stage` to run `preprocess`, `render`, `postprocess`, `annotate`, `pack`, `finalize`, or `upload` individually. Pass the same run directory to each stage.

```bash
# Preprocess demos into filtered clip plans and 64 Hz label tables
.venv/bin/python scripts/generate_dataset.py --stage preprocess --demos /path/to/demos --output /path/to/run

# Render, verify, annotate, and pack the prepared matches
.venv/bin/python scripts/generate_dataset.py --stage render --output /path/to/run
.venv/bin/python scripts/generate_dataset.py --stage postprocess --output /path/to/run
.venv/bin/python scripts/generate_dataset.py --stage annotate --output /path/to/run
.venv/bin/python scripts/generate_dataset.py --stage pack --output /path/to/run
```

For targeted work, `scripts/renderer/render_dataset.py` accepts round and POV filters. The scripts under `scripts/annotations/` can generate boxes or masks independently.

Generate match-disjoint splits and compute normalization statistics for the local training split:

```bash
.venv/bin/python scripts/dataset/generate_splits.py --manifest_path /path/to/run/dataset/metadata/matches.parquet
.venv/bin/python scripts/dataset/compute_normalization_stats.py --dataset /path/to/run/dataset --split /path/to/run/dataset/splits/train.parquet
```

### Cloud execution on AWS

For large batches, `scripts/generate_dataset.py --executor aws` distributes stages across EC2 worker pools via SkyPilot, S3, SQS, and DynamoDB (configured in [configs/infra/aws.yaml](../configs/infra/aws.yaml) and [configs/infra/huggingface.yaml](../configs/infra/huggingface.yaml)):

```bash
.venv/bin/python scripts/generate_dataset.py \
  --executor aws \
  --demos s3://your-bucket/demos/ \
  --output s3://your-bucket/runs/my-run \
  --stage all
```
