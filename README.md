# A-ImageTC

Code for [**Token Communication for Multimodal Large Language Model**](https://ieeexplore.ieee.org/abstract/document/11793629/), IEEE JSTSP, 2026.<br>

**Abstract**
With the broad success of the Transformer architecture, token is becoming a new basic information processing unit. This trend is especially evident in multimodal large language models (MLLMs), where both visual and textual information are represented and processed as tokens. With the rapid deployment of MLLMs, the efficient transmission of tokens has become increasingly important. This paper investigates how to reduce the amount of transmitted data during interactions with MLLMs while preserving their multimodal understanding performance. To address this problem, we propose a token communication framework tailored to MLLMs. In the proposed framework, a neural codec is integrated into the vision tokenizer to control the number of transmitted bits. At the receiver, the decoded latents are processed through two paths. The decoder reconstructs the image as a reconstruction prior, while the adapter converts latents into visual tokens and injects them into an intermediate layer of the vision tokenizer. To make the injected tokens suitable for MLLMs, we further design a two-stage vision-language semantic alignment training scheme. The adapter is first warmed up by a distillation loss and then aligned with textual semantics through an alignment loss. An adaptive adapter is also introduced through feature-wise linear modulation, allowing one adapter to support multiple codec rates. Extensive simulations on various MLLM benchmarks show that, under the same amount of transmitted data, the proposed scheme achieves better task performance than other image processing schemes for MLLMs.

## Installation

Run from the repository root with Python 3.12 and CUDA 12.6.

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

## Models

Download [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) to `pretrained/Qwen3-VL-8B-Instruct/`.

### A-ImageTC weights (8B)

Download the files you need from [Google Drive](https://drive.google.com/drive/folders/1wgRJ-NA5hGpkE7nHpnQm7of14iKr2BLY?usp=sharing). The default demo uses `rt.safetensors` and `rt_fixed_qp2.safetensors`.

All files are in one Drive folder. Save them at the paths below, relative to the repository root. `{q}` is the adapter's training QP.

| Model | Save as | QP |
| --- | --- | --- |
| RGB DCVC-RT | `checkpoints/rt.safetensors` | 0–4, shared |
| A-ImageTC (DCVC-RT) | `checkpoints/8b/rt_fixed_qp{q}.safetensors` | 0–4 |
| A-ImageTC (Adaptive) | `checkpoints/8b/rt_adaptive.safetensors` | 0–4, shared |
| A-ImageTC (ELIC) | `checkpoints/8b/elic_fixed_qp{q}.safetensors` | 1–4 |
| Bridge | `checkpoints/8b/rt_bridge_qp{q}.safetensors` | 0–4 |

To verify all 16 weights, save `SHA256SUMS` from Google Drive to `checkpoints/` and run `(cd checkpoints && sha256sum --check SHA256SUMS)`.

### ELIC codec weights

For ELIC, use the adapter from Google Drive and download the **codec weights** separately from [BridgingCompressionMLLM](https://github.com/NYCU-MAPL/BridgingCompressionMLLM). Save the `.pth.tar` files in `checkpoints/elic/` **without extracting them**.

| QP | Download | Save as |
| --- | --- | --- |
| 1 | [d1_1.pth.tar](https://github.com/NYCU-MAPL/BridgingCompressionMLLM/releases/download/v1.0/d1_1.pth.tar) | `checkpoints/elic/d1_1.pth.tar` |
| 2 | [d1_2.pth.tar](https://github.com/NYCU-MAPL/BridgingCompressionMLLM/releases/download/v1.0/d1_2.pth.tar) | `checkpoints/elic/d1_2.pth.tar` |
| 3 | [d1_3.pth.tar](https://github.com/NYCU-MAPL/BridgingCompressionMLLM/releases/download/v1.0/d1_3.pth.tar) | `checkpoints/elic/d1_3.pth.tar` |
| 4 | [d1_4.pth.tar](https://github.com/NYCU-MAPL/BridgingCompressionMLLM/releases/download/v1.0/d1_4.pth.tar) | `checkpoints/elic/d1_4.pth.tar` |

You only need the file for the QP you use. Training selects it from `--train-qp`. In `demo.py` and `evaluate.py`, match `--codec-path` to the test `--qp`, even if the adapter was trained at a different QP.

## Single-image inference

```bash
python demo.py --image example.jpg --prompt "What is happening in the picture?"
python demo.py --image example.jpg --adapter-type uncompressed
```

The first command uses DCVC-RT and a fixed adapter at QP 2. The second needs only Qwen3-VL. Both use a 256 × 256 center crop after resizing.

By default we estimate bits per pixel. For real DCVC-RT bitstreams, run `python -m pip install ./models/codecs/dcvc_rt/cpp` with a C++17 compiler and add `--bitstream` to the demo.

## Evaluation

Choose a [benchmark](configs/eval) and prepare its files under `data/` or set `--data-root`.

| Config | Files under `data/` | Metric |
| --- | --- | --- |
| `mme.yaml` | `MME_Benchmark/` with all 14 tasks | Total score |
| `pope.yaml` | `POPE/coco_pope_popular.json` and `COCO/val2014/` | Accuracy |
| `seedbench.yaml` | `SeedBench/SEED-Bench.json` and `SeedBench/SEED-Bench-image/` | Accuracy |
| `coco.yaml` | `COCO/val2014/`, `COCO/annotations/captions_val2014.json` and `COCO/dataset_coco.json` (Karpathy split) | CIDEr (requires Java) |

The demo and evaluator share model options. **`--qp` controls the codec at test time.** To switch fixed or Bridge adapters, set `--train-qp` and `--adapter-path` together.

```bash
# Same fixed adapter, two test QPs
python evaluate.py --config configs/eval/mme.yaml --qp 2 --output outputs/fixed2-at2
python evaluate.py --config configs/eval/mme.yaml --qp 0 --output outputs/fixed2-at0

# Adaptive DCVC-RT
python evaluate.py --config configs/eval/pope.yaml --qp 4 --adapter-type adaptive \
  --adapter-path checkpoints/8b/rt_adaptive.safetensors --output outputs/adaptive4

# ELIC d1 must match the test QP
python evaluate.py --config configs/eval/coco.yaml --codec elic --qp 1 --train-qp 1 \
  --codec-path checkpoints/elic/d1_1.pth.tar \
  --adapter-path checkpoints/8b/elic_fixed_qp1.safetensors --output outputs/elic1

# Bridge baseline
python evaluate.py --config configs/eval/seedbench.yaml --adapter-type bridge --qp 2 --train-qp 2 \
  --adapter-path checkpoints/8b/rt_bridge_qp2.safetensors --output outputs/bridge2
```

Use `--adapter-type recon` for reconstruction alone or `uncompressed` for the original image. Give each run a separate `--output` directory for settings, predictions and metrics. Add `--limit 4` for a quick check or `--resume` to continue the same run.

## Training

Arrange ImageNet-1K as `data/imagenet/{train,val}/<wnid>/`. Download [SigLIP2](https://huggingface.co/google/siglip2-so400m-patch16-naflex) into `pretrained/siglip2-so400m-patch16-naflex/`. Prepare the vision tower, pooling head and class embeddings once, then choose a [training config](configs/train).

```bash
python tools/prepare_models.py --qwen-path pretrained/Qwen3-VL-8B-Instruct \
  --vision-dir assets/8b/vision --siglip2-path pretrained/siglip2-so400m-patch16-naflex
python tools/prepare_text_embeddings.py --siglip2-path pretrained/siglip2-so400m-patch16-naflex

python train.py --config configs/train/dcvc_rt_fixed.yaml --train-qp 2
python train.py --config configs/train/dcvc_rt_adaptive.yaml
python train.py --config configs/train/elic_fixed.yaml --train-qp 1
python train.py --config configs/train/bridge.yaml --train-qp 2
```

- Train fixed QP 2 first. Adaptive training loads `outputs/train/8b/rt_qp2/checkpoint_epoch_40.pt` and samples QP 0–4 per image.
- ELIC uses `last_adapter.pt`. For QPs 2 and 3, pass `--epochs 82` to include epoch 81. The default covers epochs 0–80 for QPs 1 and 4.
- **Train your own adapters for 32B.** Extract the [32B vision tower](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct) and set `--qwen-path`, `--qwen-vision-path` and a new `--output-dir`. To transfer from 8B, use your full training `.pt` with `--init-checkpoint` and extend `--epochs`. The adapters on Google Drive contain inference weights only.
- Evaluate a trained `.pt` file directly with `--adapter-path` or export inference weights with [export_weights.py](tools/export_weights.py).
- The training code sums the SigLIP pair losses without the batch-size division in Eq. (44). ELIC also ramps up a pre-merger feature loss over epochs 40–50.

## Citation

```bibtex
@article{ying2026aimagetc,
  author  = {Ying, Jingkai and Qin, Zhijin and Shen, Yuan and Letaief, Khaled B.},
  title   = {Token Communication for Multimodal Large Language Model},
  journal = {IEEE Journal of Selected Topics in Signal Processing},
  year    = {2026},
  pages   = {1--15},
  doi     = {10.1109/JSTSP.2026.3753086},
  url     = {https://ieeexplore.ieee.org/abstract/document/11793629/}
}
```

## Acknowledgements

We thank the [DCVC](https://github.com/microsoft/DCVC) and [CompressAI](https://github.com/InterDigitalInc/CompressAI) teams for their image compression code and the [BridgingCompressionMLLM](https://github.com/NYCU-MAPL/BridgingCompressionMLLM) authors for their training and testing codes. Our Qwen3-VL and SigLIP2 components build on [Hugging Face Transformers](https://github.com/huggingface/transformers).

We also thank OpenAI Codex for helping us organize and test this code for release.

A-ImageTC is available under the [MIT License](LICENSE). See the [third-party notices](models/codecs/dcvc_rt/cpp/NOTICE) for bundled components. Models and datasets retain their respective licenses.
