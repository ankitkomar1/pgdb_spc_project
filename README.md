# PGDB-SPC: Physics‑Guided Dual‑Branch Single‑Photon Classifier (Demo Code)

This repository is a clean, runnable PyTorch **reference implementation** of the paper idea:
**“Deep learning‑based classification framework for single‑photon higher‑order spatial mode recognition (PGDB‑SPC)”**.

It includes:
- A **synthetic dataset** with **1,000 rows** (`dataset/metadata.csv`) describing photon‑limited scenarios.
- A working **training and evaluation** pipeline.
- A **physics branch** (LG/HG template projections), a **CNN branch**, and an **attention fusion** + **temperature calibration** module.

> ⚠️ This demo generates photon maps **on‑the‑fly** from metadata (faster and compact). Replace the synthetic generator in `src/data.py` with your camera/SPAD loader to use real data.

## Project Structure
```
pgdb_spc_project/
├── README.md
├── requirements.txt
├── dataset/
│   └── metadata.csv                 # 1,000 rows (one scenario per line)
├── src/
│   ├── config.py                    # Hyperparameters & paths
│   ├── data.py                      # Synthetic photon map generator + Dataset
│   ├── utils.py                     # Losses (CE, focal, consistency), calibration
│   ├── train.py                     # Training loop with curriculum (photon decay)
│   ├── evaluate.py                  # Accuracy, ECE, robustness sweeps
│   └── models/
│       ├── physics_branch.py        # LG/HG templates + projection layer
│       ├── cnn_branch.py            # Sparse‑aware small CNN
│       ├── fusion.py                # Attention fusion + temperature scaling
│       └── pgdb_spc.py              # Full model wrapper
└── tests/
    └── test_shapes.py               # Quick shape sanity test
```

## Dataset Description (`dataset/metadata.csv`)
Each row defines a photon‑limited scenario:
- `sample_id` – unique id
- `mode_family` – `LG` or `HG`
- `mode_params` – JSON list (`[p,l]` for LG; `[m,n]` for HG)
- `class_id` – integer class index (0..C‑1)
- `img_size` – square image size (default 64)
- `mean_photons` – average photons/frame used for **Poisson sampling**
- `turbulence_strength` – [0..1], stronger → more blur/distortion
- `tilt` – radians (small), sign random
- `defocus` – relative defocus magnitude
- `seed` – RNG seed so samples are reproducible

**Why only metadata?** To keep the repository light, photon maps are synthesized on demand in `SyntheticPhotonDataset.__getitem__` using analytical LG/HG fields, then corrupted by turbulence/tilt/defocus and **Poisson noise**.

## Quickstart
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     # macOS/Linux: . .venv/bin/activate
pip install -r requirements.txt

# Train quickly (few steps) to sanity‑check
python -m src.train --epochs 1 --limit 500

# Evaluate calibration & robustness
python -m src.evaluate --limit 500
```

## Notes
- The LG/HG generators here use `numpy.polynomial` bases and simple turbulence/aberration surrogates (blur + affine jitters).
- Replace `SyntheticPhotonDataset` to use real photon maps (SPAD/ICCD).
- Temperature scaling is applied at evaluation; you can re‑fit temperature on a validation split.