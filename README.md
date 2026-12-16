# Flumina for 3D Medical Image Segmentation

Official implementation of **Structure as State, Not Skip: Bridging Semantic Representation and Structural Detail for 3D Medical Image Segmentation**.

---

<div align="center">
  <img src="assets/readme/framework.png" alt="Four feature streams across 12 Transformer blocks and the Flumina architecture from tokenizer to decoder" width="100%">
</div>

***Flumina Overview.** The left panel shows how the four persistent states
evolve across Transformer blocks while retaining distinct structural and
semantic roles. The right panel shows how Flumina maintains these multi-scale
states within the shared ViT backbone.*

---

## Multi-state modeling & modernized Transformer design

<div align="center">
  <img src="assets/readme/transformer-block.png" alt="Dynamic read and write gates, the attention layer, and the feed-forward layer" width="100%">
</div>

***Micro Design of Flumina.** **(a)** A low-rank MLP produces feature-wise read
gates. Averaging the gated, normalized states gives the sublayer input
**y**<sub>t</sub>. **(b)** Token-wise write gates scale the shared update for
each state. **(c)** The attention layer applies 3D RoPE to queries and keys,
with RMSNorm at the input and before the output projection. **(d)** The
feed-forward layer uses SwiGLU with the same placement of RMSNorm.*

## Scaling up Flumina

| Model | Embedding width | Blocks | Attention heads |
| --- | ---: | ---: | ---: |
| [Flumina-S](models/Flumina/Flumina-S) | 288 | 8 | 6 |
| [Flumina-B (Recommended)](models/Flumina/Flumina-B) | 480 | 12 | 10 |
| [Flumina-M](models/Flumina/Flumina-M) | 792 | 12 | 12 |
| [Flumina-L](models/Flumina/Flumina-L) | 864 | 16 | 12 |


## Environment

Training requires CUDA-enabled
PyTorch and Triton.

```bash
conda create -n flumina python=3.14 -y
conda activate flumina
python -m pip install -r requirements.txt
```

## Preprocessing

The [preprocessing scripts](preprocessing/) support **AMOS-2022**,
**BraTS-2025-GLI**, **KiTS-2023**, **LiTS**, and **MAMA-MIA**.
Place raw data under `raw/<dataset>/` and update the matching
[preprocessing configuration](configs/preprocessing/). This example processes
AMOS-2022.

```bash
python preprocessing/amos2022.py --config configs/preprocessing/amos2022.yaml
```

The scripts write images, labels, metadata, and the [fixed dataset splits](splits/)
to `data/<dataset>/`. If you already have processed data, set `DATA_PATH`
to the directory containing the datasets.

## Training

Each dataset has a [training script](scripts/) and a matching
[configuration](configs/training/) for each model size. This example trains
Flumina-S on AMOS-2022.

```bash
GPU_IDS=0 bash scripts/AMOS-2022/train_flumina_s_amos2022.sh
```

New runs use `extensive` training augmentation by default. To use the original
transforms, pass `--augmentation basic` to a training script or set
`"augmentation": "basic"` in the training JSON. Resuming a run keeps its saved
mode. Older runs without an augmentation field use `basic`.

## Inference

To evaluate the last checkpoint from the default AMOS-2022 run, use its
saved configuration and the matching [inference script](scripts/inference/).

```bash
RUN_DIR=runs/AMOS-2022/flumina/s/flumina_s_amos2022
CHECKPOINT="$RUN_DIR/checkpoints/last.pth" \
CONFIG="$RUN_DIR/config.json" \
GPU_IDS=0 bash scripts/inference/AMOS-2022/infer_flumina_s_amos2022.sh
```

Standalone inference writes results to `results/` by default.

## Acknowledgements

We thank the contributors of these projects for sharing their code and ideas.

- [nnU-Net](https://github.com/MIC-DKFZ/nnUNet)
- [MONAI](https://github.com/Project-MONAI/MONAI)
- [mHC-lite](https://github.com/FFTYYY/mhc-lite)
- [surface-distance](https://github.com/google-deepmind/surface-distance)

## License

Flumina is licensed under the [Apache License 2.0](LICENSE).

Third-party components retain their respective licenses and copyright notices.
