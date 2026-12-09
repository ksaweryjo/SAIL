[![XERJ Corpus Hub contributor](https://hub.xerj.org/contributors/ksaweryjo/badge.svg)](https://hub.xerj.org/contributors/ksaweryjo)

# SAIL — Speech Alignment for Image Learning

SAIL learns a shared embedding space for **spoken audio and images**. It supports cross-modal retrieval—finding images from spoken queries or audio from images—without converting speech to text, as well as exploratory zero-shot image classification using spoken class prompts.

- **Weights & Biases:** [SAIL project and sweep results](https://forge.coreweave.com/wandb/hush-ai/Speech-To-Image-SAIL/sweeps/uamajyv4/panel/37ew88swb?nw=nwuserksaweryjo)
- **CIFAR-10 spoken prompts by me:** [Kaggle dataset](https://www.kaggle.com/datasets/ksaweryjzefowski/spoken-cifar-10-prompts)
- **Best model weights:** [Proton drive](https://drive.proton.me/urls/9YTXDB9KFG#SIjE2A5eCG9Q)

## Architecture

The model uses separate audio and visual encoders, followed by projection heads that map their outputs into a shared embedding space:

```text
Spoken audio → HuBERT-family AudioEncoder → projection ─┐
                                                        ├→ normalized embeddings → contrastive objective
Image        → CLIP or DINOv2 VisualEncoder → projection ┘
```

- **Audio encoder** (`models/audio_encoder.py`): Hugging Face HuBERT models. The baseline uses DistilHuBERT (`ntu-spml/distilhubert`); other configs use HuBERT variants.
- **Visual encoder** (`models/visual_encoder.py`): DINOv2-base or CLIP ViT-B/16.
- **Projection heads** (`models/projections.py`): configurable linear or MLP projections into a shared space (512 dimensions by default).
- **Objective** (`training/loss.py`): symmetric audio-to-image and image-to-audio InfoNCE, with an optional multi-positive variant for examples sharing an image. The temperature can be learned.

Audio is sampled at 16 kHz. HuBERT frame-level features are pooled using the audio attention mask before projection. Retrieval uses cosine similarity between normalized embeddings.

## Datasets

| Dataset | Purpose | Data source / expected location |
|---|---|---|
| **SpokenCOCO** | Main COCO-based audio-image training and validation | Place the SpokenCOCO audio, JSON metadata, and COCO 2014 images under `data/spokencoco/` as described below. |
| **Flickr8k Audio** | Alternative training/validation dataset; used by the final fine-tuning run | Loaded from the Hugging Face dataset `deep9539/flickr-audio-image` by `torch_datasets/flickr_audio_image_dataset.py`. |
| **CIFAR-10** | Exploratory zero-shot evaluation using spoken class prompts | Test images are loaded by the notebook; human prompt recordings are available from the linked Kaggle dataset, and TTS prompts are generated in the notebook. |

For SpokenCOCO, the default config expects:

```text
data/spokencoco/
├── train2014/
├── val2014/
├── wavs/
│   ├── train/
│   └── val/
├── SpokenCOCO_train.json
└── SpokenCOCO_val.json
```

Download SpokenCOCO audio and annotations from the dataset authors and the corresponding MS-COCO 2014 images separately. The dataset files are not included in this repository.

## Installation

The project requires **Python 3.13 or newer** and uses `uv` for dependency management:

```bash
uv sync
```

The PyTorch source is configured in `pyproject.toml`: macOS uses CPU wheels, while Linux and Windows use CUDA 13.0 wheels. Check that the selected wheel is compatible with your machine and drivers before training.

## Training

Train the baseline on SpokenCOCO:

```bash
uv run python -m training.train --config baseline_config --dataset coco
```

Train the final fine-tuning configuration on Flickr8k Audio:

```bash
uv run python -m training.train --config final_finetune_config --dataset flickr
```

Resume from a checkpoint using the same model configuration and dataset:

```bash
uv run python -m training.train --config final_finetune_config --dataset flickr --resume checkpoints/final_finetune_model_last.pth
```

The training script writes checkpoints to `checkpoints/`. It saves a latest checkpoint and updates `<config-name>_model_best.pth` when validation loss improves. W&B logging is enabled by default in the configs; authenticate with the project workspace before starting a run.

### Configurations and sweeps

Configs live in `training/configs/`. They cover:

- Baseline and final fine-tuning setups.
- DINOv2/CLIP and HuBERT-family encoder variants.
- Frozen or fine-tuned audio and visual backbones.
- Projection dimensions and types, augmentation, temperature, and standard versus multi-positive InfoNCE ablations.

Run a hyperparameter sweep with the included configuration:

```bash
uv run wandb sweep training/sweeps/baseline_sweep.yaml
uv run wandb agent <sweep-id>
```

The final fine-tuning config uses a frozen CLIP visual backbone, trainable DistilHuBERT audio backbone, 512-dimensional shared embeddings, multi-positive InfoNCE, learnable temperature, and image augmentations. Its tuned hyperparameters are defined in `training/configs/final_finetune_config.py`.

## Evaluation and notebooks

Experiments and analysis are provided as notebooks in `notebooks/`:

| Notebook | Contents |
|---|---|
| `data_exploration.ipynb` | SpokenCOCO data and audio-length exploration |
| `retrieval_analysis.ipynb` | Audio-to-image and image-to-audio retrieval analysis |
| `embedding_visualization.ipynb` | Visualization of the learned embedding space |
| `zero_shot_cifar10_tts.ipynb` | CIFAR-10 zero-shot experiment comparing human and TTS spoken prompts |

The retrieval and visualization notebooks use trained checkpoints. Check their configuration cells and update local data/checkpoint paths if they differ from your setup. The CIFAR-10 notebook evaluates the saved model against audio prompts; it does not train on CIFAR-10 examples.

Profile a configured model with:

```bash
uv run python -m utils.profile_model --config final_finetune_config
```

The profiler reports model parameters, approximate FLOPs, and memory use. Hardware-dependent measurements may differ.

## Results

### Flickr8k Audio validation

The final fine-tuning run achieved the following retrieval metrics in its W&B validation summary:

| Direction | Recall@1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|
| Audio → image (A2I) | 17.8% | 43.4% | 57.1% |
| Image → audio (I2A) | 28.0% | 57.9% | 71.3% |

The mean of the two Recall@1 values is **22.9%**. These values are from the run summaries; candidate sets and validation protocols can differ between runs, so compare them only alongside their dataset and evaluation setup.

### Generalization to SpokenCOCO

The final fine-tuning checkpoint, trained on Flickr8k Audio, was evaluated on a 512-pair test subset of SpokenCOCO. Images with the same ID were consolidated for retrieval:

| Direction | Recall@1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|
| Audio → image | 14.45% | 29.30% | 41.41% |
| Image → audio | 12.40% | 29.67% | 40.65% |

This is a subset evaluation, not a full-dataset benchmark.

### Zero-shot CIFAR-10 with spoken prompts

On the 10,000-image CIFAR-10 test set, one human-recorded and one TTS-generated prompt per class produced:

| Prompt audio | Accuracy |
|---|---:|
| Human-recorded | **40.3%** |
| Synthetic (TTS) | **32.3%** |

This is an exploratory result based on a single prompt per class and should not be interpreted as evidence that human speech is generally better than TTS. Accuracy varied substantially by class and prompt. The recordings are available from the [Kaggle dataset](https://www.kaggle.com/datasets/ksaweryjzefowski/spoken-cifar-10-prompts). The notebook uses the `facebook/mms-tts-eng` model for speech synthesis; review its model-card license before use.

### Model parameters and compute

The following profiler results are for a single audio-image pair in BF16. GFLOPs are for one forward pass, estimated with `fvcore` from a synthetic input; unsupported operators may not be counted. Parameter totals cover the model encoders and projection heads, not the learnable temperature in the loss.

| Configuration | Total params (M) | Trainable params (M) | Frozen params (M) | GFLOPs |
|---|---:|---:|---:|---:|
| `baseline` | 110.86 | 0.79 | 110.07 | 54.99 |
| `unfrozen_audio` | 110.86 | 24.28 | 86.58 | 54.99 |
| `unfrozen_both` | 110.86 | 110.86 | 0.00 | 54.99 |
| `final_model` | 110.34 | 24.15 | 86.19 | 49.89 |

These are inference-profile measurements, not training-memory estimates; training additionally requires memory for activations, gradients, and optimizer state.

## Repository layout

```text
SAIL/
├── models/          # Audio/visual encoders, projections, contrastive model
├── torch_datasets/  # SpokenCOCO and Flickr8k Audio datasets and transforms
├── training/        # Training loop, losses, metrics, configs, sweeps
├── notebooks/       # Data exploration, retrieval, visualization, CIFAR-10
├── utils/           # Embedding export and model profiling
├── tests/           # Automated tests
├── checkpoints/     # Local model checkpoints (not included)
└── data/            # Local datasets (not included)
```

## References

- Hsu, W.-N., et al. (2021). *HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units*. [arXiv:2106.07447](https://arxiv.org/abs/2106.07447)
- Oquab, M., et al. (2023). *DINOv2: Learning Robust Visual Features without Supervision*. [arXiv:2304.07193](https://arxiv.org/abs/2304.07193)
- Radford, A., et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision*. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
- Lin, T.-Y., et al. (2014). *Microsoft COCO: Common Objects in Context*. [arXiv:1405.0312](https://arxiv.org/abs/1405.0312)
- Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. [Technical report](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf)

## License

MIT — see [LICENSE](LICENSE).
