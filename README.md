# EnCodec Compression Training

> Train a neural audio codec that compresses audio into discrete tokens and reconstructs it with high fidelity, serving as the foundational tokenizer for music and audio generation models.

## Overview

### What is this?

EnCodec is a neural audio compression model that learns to convert audio waveforms into compact sequences of discrete tokens and back. Think of it as a learned audio "vocabulary" -- the model learns which sound patterns are most important to preserve, then represents them as short codes that can be decoded back into natural-sounding audio. This is the same approach used by speech codecs like Opus, but learned end-to-end with neural networks.

### Why use this?

Audio generation models (like MusicGen, AudioGen, MAGNeT) need a way to represent audio as discrete tokens so that language models can generate them. Training your own EnCodec gives you:

- **Custom sample rates** -- train a codec at 16kHz, 24kHz, 32kHz, or 48kHz to match your application
- **Domain-specific quality** -- a codec trained on speech will compress speech better than one trained on music, and vice versa
- **Controlled bitrate** -- adjust the number of codebooks and codebook sizes to trade off quality vs. compression ratio
- **Foundation for generation** -- the resulting tokenizer feeds directly into autoregressive or masked language models for audio generation

### When to use this?

Use this workflow when you need to:

- Train an audio tokenizer for a new domain (speech, music, environmental sounds, etc.)
- Support a sample rate not covered by existing pretrained models
- Improve compression quality for a specific type of audio
- Build the tokenizer component of an audio generation pipeline

**Example use cases:**
- Training a 32kHz codec for use with MusicGen on a custom music dataset
- Building a 16kHz speech codec for a voice synthesis pipeline
- Creating a high-quality 48kHz codec for professional audio processing

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.1+ with CUDA support (GPU recommended)
- At least 16GB GPU memory for default configuration

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-facebookresearch-audiocraft-encodec-compression-training.git
cd workflow-facebookresearch-audiocraft-encodec-compression-training
pip install -r requirements.txt
```

### Basic Usage

**1. Prepare your data manifest:**

```bash
python scripts/prepare_manifest.py \
    --audio-dir /path/to/your/audio \
    --output data/train.jsonl
```

**2. Train the model:**

```bash
python scripts/train.py \
    --config config/default.yaml \
    --train-manifest data/train.jsonl \
    --output-dir outputs/my_encodec
```

**3. Export for inference:**

```bash
python scripts/export.py \
    --checkpoint outputs/my_encodec/best.pt \
    --output exported/encodec_32khz.pt \
    --verify
```

---

## Project Structure

```
workflow-facebookresearch-audiocraft-encodec-compression-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml                # Training configuration with all hyperparameters
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py              # Audio dataset with JSONL manifest loading
│   ├── models/
│   │   ├── __init__.py
│   │   └── encodec.py              # EnCodec model combining encoder + quantizer + decoder
│   ├── modules/
│   │   ├── __init__.py
│   │   └── seanet.py               # SEANet encoder/decoder with strided convolutions
│   ├── quantization/
│   │   ├── __init__.py
│   │   ├── core_vq.py              # EMA codebook, k-means init, dead code replacement
│   │   └── vq.py                   # Residual Vector Quantizer with bandwidth tracking
│   ├── losses/
│   │   ├── __init__.py
│   │   ├── balancer.py             # Gradient-based multi-loss balancer
│   │   ├── stft_loss.py            # Multi-resolution STFT spectral losses
│   │   ├── spectral_loss.py        # Multi-scale mel spectrogram losses
│   │   └── sisnr.py                # Scale-invariant signal-to-noise ratio
│   ├── adversarial/
│   │   ├── __init__.py
│   │   ├── losses.py               # GAN loss functions (hinge, MSE) + feature matching
│   │   └── discriminators/
│   │       ├── __init__.py
│   │       └── msstftd.py          # Multi-Scale STFT Discriminator
│   ├── training/
│   │   ├── __init__.py
│   │   └── compression_solver.py   # Training loop with balanced losses + EMA
│   └── utils/
│       ├── __init__.py
│       ├── checkpoint.py           # Checkpoint save/load
│       └── export.py               # Export to lightweight inference format
├── scripts/
│   ├── train.py                    # Main training entry point
│   ├── evaluate.py                 # Evaluate reconstruction quality
│   ├── export.py                   # Export trained model
│   └── prepare_manifest.py         # Create dataset manifest from audio files
└── tests/
    ├── __init__.py
    └── test_model.py               # Unit tests for model and components
```

**Why this structure?** The code is organized by responsibility following ML training conventions: model architecture (`models/`, `modules/`, `quantization/`), training objectives (`losses/`, `adversarial/`), the training loop (`training/`), and operational scripts (`scripts/`). This separation makes it straightforward to modify any component (e.g., swap the discriminator, change a loss function, adjust the quantizer) without touching unrelated code.

---

## Configuration

All training parameters are defined in `config/default.yaml`. Override any parameter via CLI flags or by creating a custom YAML file.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.sample_rate` | Audio sample rate in Hz | `32000` |
| `model.channels` | Audio channels (1=mono, 2=stereo) | `1` |
| `model.seanet.dimension` | Latent representation dimension | `128` |
| `model.seanet.ratios` | Downsampling ratios (product = hop length) | `[8, 5, 4, 2]` |
| `model.rvq.n_q` | Number of codebooks | `8` |
| `model.rvq.bins` | Codebook vocabulary size | `1024` |
| `training.epochs` | Number of training epochs | `200` |
| `training.batch_size` | Batch size | `64` |
| `training.lr` | Learning rate | `3e-4` |
| `training.segment_duration` | Audio segment length in seconds | `1.0` |
| `losses.weights.l1` | L1 reconstruction loss weight | `0.1` |
| `losses.weights.msspec` | Multi-scale mel spectrogram weight | `2.0` |
| `losses.weights.adv` | Adversarial loss weight | `4.0` |
| `losses.weights.feat` | Feature matching loss weight | `4.0` |

### Architecture Variants

The default configuration targets a 32kHz mono codec with 8 codebooks and a total stride of 320 (giving 100 latent frames/second). Common variants:

| Variant | Sample Rate | Codebooks | Stride | Use Case |
|---------|-------------|-----------|--------|----------|
| Default | 32kHz | 8 | 320 | MusicGen tokenizer |
| Large nq4 | 32kHz | 4 | 320 | Low-bitrate music codec |
| High compression | 32kHz | 4 | 640 | Very low bitrate |
| Speech | 16kHz | 8 | 320 | Speech synthesis |

To adjust, modify `model.sample_rate`, `model.rvq.n_q`, and `model.seanet.ratios` in the config.

---

## Detailed Usage

### Step 1: Prepare Your Dataset

Create a JSONL manifest file listing your audio files:

```bash
python scripts/prepare_manifest.py \
    --audio-dir /path/to/training/audio \
    --output data/train.jsonl \
    --min-duration 1.0

python scripts/prepare_manifest.py \
    --audio-dir /path/to/validation/audio \
    --output data/valid.jsonl \
    --min-duration 1.0
```

Each manifest line is a JSON object:
```json
{"path": "/absolute/path/to/audio.wav", "duration": 30.5, "sample_rate": 44100}
```

### Step 2: Configure Training

Either use the defaults or create a custom config:

```bash
# Use defaults (32kHz mono, 8 codebooks)
python scripts/train.py --config config/default.yaml \
    --train-manifest data/train.jsonl \
    --valid-manifest data/valid.jsonl

# Override specific parameters
python scripts/train.py --config config/default.yaml \
    --train-manifest data/train.jsonl \
    --epochs 100 --lr 1e-4 --batch-size 32
```

### Step 3: Monitor Training

Training logs metrics every 10 steps including:
- `l1`: Time-domain L1 reconstruction loss
- `msspec`: Multi-scale mel spectrogram loss
- `adv_msstftd`: Adversarial loss from discriminator
- `feat_msstftd`: Feature matching loss
- `bandwidth`: Current bandwidth in kbps
- `penalty`: VQ commitment loss

### Step 4: Evaluate

```bash
python scripts/evaluate.py \
    --checkpoint outputs/my_encodec/best.pt \
    --data data/valid.jsonl

# Generate audio samples for listening comparison
python scripts/evaluate.py \
    --checkpoint outputs/my_encodec/best.pt \
    --data data/valid.jsonl \
    --generate-samples --samples-dir samples/
```

### Step 5: Export

```bash
python scripts/export.py \
    --checkpoint outputs/my_encodec/best.pt \
    --output exported/encodec_32khz.pt \
    --verify
```

The exported file contains only the model weights and config (~30MB vs ~200MB for the full checkpoint). It can be loaded for inference:

```python
from src.utils.export import load_exported_model
from src.models.encodec import build_encodec_model

state_dict, cfg = load_exported_model("exported/encodec_32khz.pt")
model = build_encodec_model(cfg)
model.load_state_dict(state_dict)
model.eval()
```

### Advanced: Resume Training

```bash
python scripts/train.py \
    --config config/default.yaml \
    --train-manifest data/train.jsonl \
    --resume outputs/my_encodec/epoch_0099.pt
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

This project follows standard Python conventions with type hints on all function signatures.

---

## How It Works

The EnCodec training pipeline has five key components:

1. **SEANet Encoder**: Downsamples audio through strided convolutions (total stride = product of ratios, default 320x). Each stage has residual blocks with exponential dilations, followed by an optional LSTM for capturing long-range dependencies.

2. **Residual Vector Quantizer (RVQ)**: Quantizes the continuous latent into discrete codes using a cascade of codebooks. Each codebook quantizes the residual from the previous one, progressively refining the representation. Codebooks are updated via EMA with k-means initialization.

3. **SEANet Decoder**: Mirrors the encoder with transposed convolutions for upsampling, reconstructing the audio waveform from the quantized latent.

4. **Multi-Scale Adversarial Training**: A Multi-Scale STFT Discriminator provides adversarial feedback at multiple time-frequency resolutions, encouraging the decoder to produce perceptually natural audio.

5. **Gradient Balancer**: Normalizes gradients from multiple loss components (L1, mel spectrogram, adversarial, feature matching) so each contributes proportionally to its configured weight, preventing any single loss from dominating.

---

## References

- [AudioCraft Repository](https://github.com/facebookresearch/audiocraft) -- Original implementation
- [High Fidelity Neural Audio Compression (EnCodec Paper)](https://arxiv.org/abs/2210.13438) -- Defossez et al., 2022
- [AudioCraft Documentation](https://facebookresearch.github.io/audiocraft/) -- API docs and training guides

---

## License

This workflow implementation is provided as-is for educational and research purposes. The original EnCodec model and AudioCraft framework are developed by Meta AI Research. See the [AudioCraft repository](https://github.com/facebookresearch/audiocraft) for the original license terms.
