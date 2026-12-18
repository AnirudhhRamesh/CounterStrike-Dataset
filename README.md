<p align="center">
  <img src="media/CS-25K-homepage.gif" alt="CounterStrike-25K gameplay preview with ten synchronized player views" width="100%">
</p>

<h1 align="center">CounterStrike-25K</h1>

<p align="center">
  <img src="media/buttons/spacer.svg" alt="" width="54" height="1">Anirudhh Ramesh &nbsp;<a href="https://arnieramesh.com/" title="Website"><picture><source media="(prefers-color-scheme: dark)" srcset="media/buttons/globe-dark.svg"><img src="media/buttons/globe-light.svg" alt="Website" height="13"></picture></a> &nbsp;<a href="https://x.com/arnie_hacker" title="X / Twitter"><picture><source media="(prefers-color-scheme: dark)" srcset="media/buttons/x-dark.svg"><img src="media/buttons/x-light.svg" alt="X" height="12"></picture></a> &nbsp;<a href="mailto:anirudhh.ramesh@gmail.com" title="Email"><picture><source media="(prefers-color-scheme: dark)" srcset="media/buttons/mail-dark.svg"><img src="media/buttons/mail-light.svg" alt="Email" height="13"></picture></a>
  <br>
  <img src="media/buttons/spacer.svg" alt="" width="6" height="1">ETH Zürich<sup>*</sup>
  <br>
  <sub>*Work done while student at ETH Zürich</sub>
</p>

<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="media/buttons/neurips-dark.svg"><img src="media/buttons/neurips-light.svg" alt="NeurIPS 2026 E&amp;D" height="34"></picture>
  &nbsp;
  <a href="https://arnieramesh.com/counterstrike/"><picture><source media="(prefers-color-scheme: dark)" srcset="media/buttons/project-dark.svg"><img src="media/buttons/project-light.svg" alt="Project" height="34"></picture></a>
  &nbsp;
  <a href="https://arxiv.org/abs/2612.01376"><picture><source media="(prefers-color-scheme: dark)" srcset="media/buttons/paper-dark.svg"><img src="media/buttons/paper-light.svg" alt="Paper" height="34"></picture></a>
  &nbsp;
  <a href="https://huggingface.co/datasets/ArnieRamesh/CounterStrike-Dataset"><picture><source media="(prefers-color-scheme: dark)" srcset="media/buttons/dataset-dark.svg"><img src="media/buttons/dataset-light.svg" alt="🤗 Dataset" height="34"></picture></a>
</p>

CounterStrike-25K is a dataset of 25,000+ hours of professional Counter-Strike 2 gameplay across 8 maps with 10 synchronized player views per round. It pairs 720p 32 FPS first-person video and lossless stereo audio with 64 Hz actions, game states, events, 2D bounding boxes, pixel masks, 3D poses, and camera matrices for multi-agent imitation learning and world modeling.

<img src="media/CS-25K-features.png" alt="CounterStrike-25K features" width="100%">

---

## Quickstart

Check out [notebooks/quickstart.ipynb](notebooks/quickstart.ipynb) for single-POV and 10-POV loading, visualization, and MP4 export, and [notebooks/filtering.ipynb](notebooks/filtering.ipynb) for remote DuckDB event queries and PyTorch batching.

Install the dataset reader (Python 3.12 + [`uv`](https://docs.astral.sh/uv/)):

```bash
git clone https://github.com/AnirudhhRamesh/CounterStrike-Dataset.git
cd CounterStrike-Dataset
uv sync --extra dataset
```

Stream directly from Hugging Face — indexes load first and media shards are cached on demand:

```python
from dataset.cs2_dataset import CounterStrikeDataset

dataset = CounterStrikeDataset.from_hub(
    "ArnieRamesh/CounterStrike-Dataset",
    release="10k",  # uploaded Hub releases: "tiny", "0.1k", "1k", "10k" (25k is manifest-only)
    split="train",
    sequence_length=16,
    modalities=("masks",),  # also supports "audio"; RGB, actions, and states are included
)
sample = next(iter(dataset))
print(sample["sample_key"], sample["rgb"].shape)
```

---

## Releases

The dataset family shares a unified 8-map capture, QA, annotation, and WebDataset packing pipeline across **Ancient, Anubis, Cache, Dust II, Inferno, Mirage, Nuke, and Overpass** (`tiny ⊂ 0.1k ⊂ 1k ⊂ 25k`, and `10k` is the Dust II portion of `25k`). A round enters a release only when all 10 POVs pass automated media and label QA.

| Release | Status | Maps | Modalities | Clips | POV-Hours | Sync Hours |
|---|---|---|---|---:|---:|---:|
| **[CounterStrike-Tiny](https://huggingface.co/datasets/ArnieRamesh/CounterStrike-Dataset/tree/main/releases/tiny)** (`tiny`) | ✅ Uploaded | Dust II | RGB, stereo audio, actions, states, optional 0.1K annotations | 730 | 12.48 | 1.70 |
| **CounterStrike-0.1K** (`0.1k`) | ✅ Uploaded | 8 maps | RGB, audio, actions, states, events, cameras, poses, boxes, masks, **depth**<sup>1</sup> | 7,580 | 137.62 | 18.25 |
| **CounterStrike-1K** (`1k`) | ✅ Uploaded | 8 maps | RGB, audio, actions, states, events, cameras, poses, boxes, masks | 65,080 | 1,208.91 | 159.40 |
| **CounterStrike-10K** (`10k`) | ✅ Uploaded | Dust II | RGB, audio, actions, states, events, cameras, boxes, masks<sup>2</sup> | 497,500 | 9,823.97 | 1,269.71 |
| **[CounterStrike-25K](https://huggingface.co/datasets/ArnieRamesh/CounterStrike-Dataset/tree/main/releases/25k)**<sup>3</sup> (`25k`) | 📄 Manifest released (no HF storage grant for full 25K shards; render from HLTV URLs) | 8 maps | RGB, audio, actions, states, events, cameras, boxes, masks<sup>2</sup> | 1,400,740 | 26,972.44 | 3,479.65+ |

<sup>1</sup> Lossless 16-bit depth files are very large on disk, so depth is included only for CounterStrike-0.1K (~100+ POV-hours) and CounterStrike-Tiny.<br>
<sup>2</sup> 3D skeletal poses are not included for CounterStrike-10K and CounterStrike-25K due to storage size constraints, but can be uploaded with community demand and a Hugging Face storage grant increase.<br>
<sup>3</sup> The finalized CounterStrike-25K manifest under [`releases/25k/`](https://huggingface.co/datasets/ArnieRamesh/CounterStrike-Dataset/tree/main/releases/25k) covers `7,077` matches (`26,972.44` POV-hours). `2,804` of those matches are already uploaded on Hugging Face (`1k`/`10k`); the full 25K shards are not hosted on Hugging Face due to storage limits, so you can render the remaining matches from their HLTV source URLs using the local/cloud renderer (see [scripts/README.md](scripts/README.md)).

A **POV-hour** is one hour of single-player footage (all 10 views in a round count separately), while **sync hours** measure shared round time with at least two players recorded simultaneously. The earlier NeurIPS 2026 E&D release of CounterStrike-1K (7 maps, 1,490.82 POV-hours) is still archived on [Hugging Face](https://huggingface.co/datasets/ArnieRamesh/CounterStrike-1K).

---

## Dataset Layout & Schema

A finalized release directory contains only verified public artifacts (private raw captures and intermediate QA diagnostics remain in `work/`):

```text
<release>/
├── release.json                                        # Checksums for finalized metadata and indexes
├── normalization_stats.json                            # Training-split numeric label mean/std/min/max
├── metadata/
│   ├── matches.parquet                                 # Verified match summary (map, counts, demo_sha256, hltv_url)
│   ├── rounds.parquet                                  # Verified 10-POV round summary
│   └── clips.parquet                                   # Verified clip manifest (exact decoded frame & audio counts)
├── indexes/
│   ├── shards.parquet                                  # Shard paths, sample/round/frame counts, and mask/depth shard paths
│   └── members/map=<map>/match=<match_id>/
│       └── members.parquet                             # Per-clip TAR byte offsets for direct HTTP Range reads without downloading full shards
├── splits/
│   ├── train.parquet                                   # Match-disjoint splits (default 80% / 10% / 10%, seed 42)
│   ├── val.parquet
│   └── test.parquet
├── labels/map=<map>/match=<match_id>/
│   ├── actions.parquet                                 # 64 Hz per-tick player actions
│   ├── states.parquet                                  # 64 Hz per-tick player & match state
│   ├── events.parquet                                  # 64 Hz game events (kills, damage, bombs, grenades, rounds)
│   ├── cameras.parquet                                 # Frame-aligned 4×4 view & projection matrices (POV + viewmodel)
│   └── poses.parquet                                   # Frame-aligned 3D skeletal joint transforms (world coordinates)
├── annotations/map=<map>/match=<match_id>/
│   └── visibility.parquet                              # Per-frame 2D player bounding boxes, LOS & smoke flags
└── shards/map=<map>/match=<match_id>/
    ├── 000000.tar                                      # Base WebDataset shard (5 whole rounds by default)
    ├── 000000.masks.tar                                # Lossless mask shard
    └── 000000.depth.tar                                # 16-bit depth shard (CounterStrike-0.1K)
```

### Inside each WebDataset shard

Each clip inside `000000.tar` shares a sample key `match_<match_id>__r<round_idx:03d>_p<pov_idx:02d>`:

| Member | Format | Description |
|---|---|---|
| `<key>.rgb.mp4` | H.264 (`h264_nvenc`, `yuv420p`, CQ 30) | 1280×720 @ 32 FPS, no HUD/UI/panorama, viewmodel enabled |
| `<key>.audio.flac` | Lossless FLAC | Synchronized in-game audio (voice chat disabled) |
| `<key>.actions.npy` | Structured NumPy array | Frame-aligned `tick`, `delta_pitch`, `delta_yaw`, 12-bit `buttons`, `weapon_select` |
| `<key>.states.npy` | Structured NumPy array | Frame-aligned 3D position/velocity, view angles, stance, weapon/ammo/inventory, vitals, economy, scores, kills |
| `<key>.metadata.json` | JSON | `sample_key`, `map`, `match_id`, `round_idx`, `pov_idx`, `player_id`, `team_side`, `frame0_tick`, `frames`, `fps`, `frame_tick_stride`, audio counts |
| `<key>.masks.mkv` *(in `.masks.tar`)* | FFV1 lossless `uint8` (`gray`) | Mutually exclusive label IDs (`0` background, `1` first-person viewmodel, `2–11` player bodies, `12–21` carried weapons, `22` dropped weapons) |
| `<key>.depth.mkv` *(in `.depth.tar`, 0.1K)* | FFV1 lossless `uint16` (`gray16le`) | 16-bit GPU depth buffer (`D16_UNORM` quantized from `D24_UNORM`; divide by `65535`) |

### Direct clip reads (byte-offset index)

Each published match includes an `indexes/members/map=<map>/match=<match_id>/members.parquet` table with `sample_key`, `member`, `shard_path`, `byte_offset`, `byte_length`, and `shard_sha256` across base, `.masks.tar`, and `.depth.tar` shards. This lets you fetch individual clip files directly via HTTP `Range` requests without downloading full WebDataset shards.

---

## Repository Structure

```text
configs/
├── dataset/        # Demo filtering, pipeline, split ratios, and media QA thresholds
├── renderer/       # Resolution, FPS, NVENC/FLAC settings, video settings, CS2 cvars
├── annotations/    # Map version, player bounds, smoke radius, and asset exporter settings
└── infra/          # AWS worker pool resources and Hugging Face upload configuration
notebooks/          # Quickstart and DuckDB filtering walkthrough notebooks
releases/           # Release manifests, quotas, and publishing scripts
scripts/            # Pipeline entry point, standalone tools, setup.sh (see scripts/README.md)
src/CounterStrike/
├── pipeline.py     # Local end-to-end orchestrator
├── dataset/        # Preprocessing, label generation, QA, annotations, packing, splits, reader
├── renderer/       # Docker/CS2 container manager, Vulkan NVENC/pose capture layer, CSDM
├── visualizer/     # Local round viewer and MP4 export
└── infra/          # AWS SQS/DynamoDB/S3 workers, SkyPilot launcher, Hugging Face uploader
tools/
├── annotations/    # .NET ValveResourceFormat asset exporter for CS2 models
└── demoparser2/    # Pinned demoparser2 wheel and build script
```

To generate datasets locally or on AWS from raw CS2 `.dem` files, see [scripts/README.md](scripts/README.md).

---

## Limitations & Bugs

- **Occasional full-screen player bounding boxes:** The 2D player bounding boxes currently uploaded in `annotations/map=<map>/match=<match_id>/visibility.parquet` were generated with an earlier buggy version of the bounding-box code, which occasionally produces full-screen player bounding boxes. The current bounding-box generation code in this repository ([`boxes.py`](src/CounterStrike/dataset/annotations/masks/boxes.py), [`visibility.py`](src/CounterStrike/dataset/annotations/masks/visibility.py), and [`generate_bboxes.py`](scripts/annotations/generate_bboxes.py)) is correct, and we still need to regenerate and re-upload the bounding boxes on the dataset.

---

## Featured Works & Suggestions

Built something with CounterStrike-Dataset? I'm happy to feature and reshare works built on this dataset. I'm also very open to feedback and ideas to improve the dataset — feel free to email me at `anirudhh[dot]ramesh[at]gmail[dot]com`.

---

## Citation

If you use CounterStrike-Dataset or its pipeline in your research, please cite:

```bibtex
@inproceedings{ramesh2026counterstrike25k,
  title         = {CounterStrike-25K: A Large, Multi-View Gameplay Dataset for Multi-Agent Imitation Learning \& Shared World Modeling},
  author        = {Ramesh, Anirudhh},
  booktitle     = {Advances in Neural Information Processing Systems (NeurIPS), Track on Evaluations and Datasets},
  year          = {2026},
  eprint        = {2612.01376},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.01376}
}
```

## Acknowledgements

<p>
  <a href="https://odyssey.systems/" title="Odyssey"><picture><source media="(prefers-color-scheme: dark)" srcset="media/buttons/odyssey-dark.svg"><img src="media/buttons/odyssey-light.svg" alt="Odyssey" height="26"></picture></a>
</p>

- Special thanks to [Oliver Cameron](https://x.com/olivercameron) at [Odyssey](https://odyssey.systems/) for supporting this work with a compute grant.
- Thanks to [Prof. Arthur Gervais](https://arthurgervais.com/) for academic support.
- Thanks to [Chris Wendler](https://wendlerc.github.io/) for his support.
- Thanks to [Tim Pearce](https://teapearce.github.io/) for answering questions about his dataset release.
- Thanks to [Daniel van Strien](https://danielvanstrien.xyz) from Hugging Face for help & storage grant approval.
- Thanks to the maintainers of [CS Demo Manager](https://github.com/akiver/cs-demo-manager), [demoparser2](https://github.com/LaihoE/demoparser), [AWpy](https://github.com/pnxenopoulos/awpy), and [Source 2 Viewer](https://s2v.app/).

## License

Released for non-commercial research under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), to the extent of the authors' rights. Counter-Strike 2, its maps, models, and game assets remain Valve's property; third-party bundled components retain their respective licenses (see `src/CounterStrike/renderer/csdm/LICENSE`, `tools/demoparser2/LICENSE`, and `src/CounterStrike/visualizer/hud/assets/weapons/ATTRIBUTION.md`). Takedown requests can be sent to `anirudhh[dot]ramesh[at]gmail[dot]com`.
