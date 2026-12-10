# SignFlow-SLT

**English** | [Русский](README_RU.md)

Official repository for SignFlow-SLT, a gloss-free model that translates continuous Russian Sign Language (RSL) and Signed Russian (SR) from RGB video into written Russian. Both signing varieties go through the same model, which also translates fingerspelling inside RSL and Signed Russian utterances. The code in this repository runs inference only: the training corpus and training code are not included.

Paper: [*SignFlow-SLT: Towards Practical Continuous Russian Sign Language Translation Through Data, Architecture, and Training*](https://arxiv.org/abs/2612.13984).

![SignFlow-SLT demo](data/demo.webp)

## Models

| Model | Language model | Chunking | LLM score (1–5) | Fingerspelling 1−CER, % | Link |
| ----- | -------------- | -------- | --------------: | -------------: | ---- |
| SLT2  | mBART-50       | no       |            4.04 |           91.5 | [Download](https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru:443/datasets/SignFlow-SLT/model_V18_134819.tar) |
| Gemma | T5Gemma 2 1B–1B | yes    |            4.22 |            94.0 | coming soon |

The LLM score is a calibrated judgment of semantic agreement with a reference translation, on a scale from 1 to 5. A score of 1 means the sentences share no meaning, a score of 5 means the meaning is fully preserved (paraphrasing without loss of meaning is acceptable). The values are mean scores on the Free test: RSL utterances freely formulated by native signers. Professional interpreters score 4.48 under the same protocol.

CER (Character Error Rate) is a metric that accounts for the number of insertions, deletions, and substitutions in the recognition of fingerspelling (manual alphabet). It is evaluated using the [Znaki dataset](https://aclanthology.org/2026.wslp-1.20). 

## Requirements

NVIDIA GPU with compute capability 7.0 (Volta) or higher (Tesla V100, GTX 1660, RTX 2060 or newer), driver 570.26 or newer, CUDA 12.8.
At least 6 GB of GPU memory is required; 11 GB or more is recommended.

GPU memory depends on the maximum video length to be processed (`sequence_max_length`) and the dtype used by the model (`torch_dtype`).

Approximate GPU memory for **SLT2 (mBART-50, no chunking)**, GB:

| max. 30fps video length, frames | float32 | float16 \| bf16   |
|--------------------------------:|--------:|------------------:|
|                             200 |     9.3 |               5.1 |
|                             300 |    11.8 |               6.3 |
|                             400 |    15.4 |               8.2 |
|                             600 |    31.2 |              12.6 |
|                            1000 |    70.8 |              35.9 |
|                            1300 |         |              57.3 |

Recommended `torch_dtype` for the GPU:

| GPU                                                              | Compute capability | Recommended `torch_dtype` |
| ---------------------------------------------------------------- | ------------------ | ------------------------- |
| Volta and Turing (Tesla V100, T4, RTX 20-series, GTX 16-series)  | 7.0–7.5            | `fp16` (default)          |
| Ampere and newer (A100, RTX 30-series and newer, H100)           | 8.0 and higher     | `bf16` (recommended for newer GPUs) |

Ampere and newer run bfloat16 in hardware. Volta and Turing have no native bfloat16, so `bf16` is much slower there.

## Installation and running

### 1. Prepare an environment

```bash
conda create -n SignFlow-SLT python=3.11.18
conda activate SignFlow-SLT
git clone https://github.com/ai-forever/SignFlow-SLT.git
cd SignFlow-SLT
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

`torch` is installed from the PyTorch CUDA 12.8 index so the wheel matches the driver and CUDA versions above. `requirements.txt` pins the same version.

### 2. Download and unpack the model and sample video
```bash
wget  -O data/model_V18_SLT2.tar https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru:443/datasets/SignFlow-SLT/model_V18_134819.tar
tar -xvf data/model_V18_SLT2.tar -C data
wget  -O data/demo_video_RSL.mp4 https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru:443/datasets/SignFlow-SLT/demo_video_RSL.mp4
```

### 3. Running on a test video

```bash
cd src
python main.py video_file=../data/demo_video_RSL.mp4
```

The model prints the translation: `Компьютер переводит жестовый язык.`

## Method

SignFlow-SLT maps an RGB signing video to written Russian without glosses.

![Overall architecture of SignFlow-SLT](docs/signflow-architecture.png)

- Source video at 30 fps is subsampled to 15 fps. FaceCrop, based on YuNet, sets the crop from the signer’s face so that the hands, head, and torso stay in the frame. The encoder reads RGB frames, not body keypoints.
- The video encoder is a two-level MViT v2: 14 local spatiotemporal blocks operating on temporal groups of 3, then 2 global blocks. Spatial max-pooling and a linear projector yield about 7.5 video tokens per second. The video encoder is about 38M parameters.
- SLT2 uses mBART-50 (about 650M parameters in total). Gemma keeps the same video encoder and replaces the language model with T5Gemma 2 1B–1B (about 2B parameters in total). Overlapping temporal chunking in Gemma is what makes long videos practical.
- Training was performed in stages: isolated-sign pretraining on Logos, then translation with a lightweight language model (SLT1), then full mBART (SLT2), then T5Gemma 2 (Gemma). RSL and Signed Russian were trained jointly. SLT2 and Gemma were trained on corpus version V18: 1.633 million videos (4,307 hours), 516 thousand unique sentences, and 530 signers. The training split is 80.5% of the videos and 422 thousand unique sentences. Of the videos, 44% are RSL and 56% are Signed Russian.

![Training scheme for SLT1 and SLT2](docs/signflow-training.png)

## Configuration

Parameters can be changed in `src/config.yaml` or overridden on the command line (`key=value`). Command-line values take precedence over the file.

```bash
cd src
python main.py video_file=../data/demo_video_RSL.mp4 sequence_max_length=200 torch_dtype=bf16
```

| Parameter                         | Default                      | Description                                                                                                          |
| --------------------------------- | ---------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `video_file`                      | `../data/demo_video_RSL.mp4` | Input video path                                                                                                     |
| `model_root`                      | `../data/model_V18_SLT2`   | Directory with the model config and weights                                                                          |
| `model_config`                    | `config.yaml`                | Model config file name inside `model_root`                                                                           |
| `model_weights`                   | `checkpoint.pth`             | Checkpoint file name inside `model_root`                                                                             |
| `sequence_max_length`             | 500                          | Max number of sampled frames passed to the model                                                                     |
| `detector_max_resolution`         | 1920                         | Max frame side for YuNet; `0` disables downscaling                                                                   |
| `max_resize_workers`              | 8                            | Threads for batch crop/resize                                                                                        |
| `device`                          | `cuda`                       | Inference device                                                                                                     |
| `torch_dtype`                     | `fp16`                       | Weight and activation dtype: `bf16` \| `fp16` \| `fp32` (aliases `bfloat16`, `float16`, `float32` are also accepted) |
| `max_new_tokens`                  | 150                          | Limit on newly generated tokens                                                                                      |
| `num_beams`                       | 4                            | Beam search width                                                                                                    |
| `regen`                           | `false`                      | Diverse beam search                                                                                                  |
| `regen_diversity_penalty`         | 0.8                          | Diversity penalty when `regen=true`                                                                                  |
| `loop_regen_enabled`              | `true`                       | Regenerate when a consecutive phrase loop is detected                                                                |
| `loop_min_repeats`                | 3                            | Minimum number of consecutive phrase repeats                                                                         |
| `loop_regen_no_repeat_ngram_size` | 4                            | `no_repeat_ngram_size` applied only during loop regeneration                                                         |

`regen` turns on diverse beam search. With `loop_regen_enabled`, a consecutive repeated phrase is detected and that hypothesis is regenerated once with `no_repeat_ngram_size`.

## Input and limitations

The model expects an RGB video of one signer whose face can be detected. The output is written Russian. SLT2 has no chunking, so the number of frames it can take is set by `sequence_max_length` and by the GPU memory in Requirements. If a video is longer than `sequence_max_length`, it is temporally downsampled.

Translation quality is uneven across topics, utterance types, and recording conditions. FaceCrop normalizes the signer’s position and scale. Hand occlusion, low resolution, an unusual camera angle, or hands and body outside the frame remain failure cases.

The fingerspelling 1−CER in the models table is measured on the Znaki benchmark and covers isolated fingerspelled sequences, not fingerspelling inside continuous signing. A high mean score also leaves room for errors in negation, numbers, proper names, and logical relations.

## Authors and Credits

* [Ilya Ovodov](https://github.com/IlyaOvodov)
* [Petr Surovtsev](https://www.linkedin.com/in/petros000)
* [Marina Bessmertnaia](https://github.com/Marinacko)
* [Ilia Mistiurin](https://github.com/MrIlyaneX)
* [Maxim Kashirin](https://github.com/Vole1)
* [Mars Karamov](https://github.com/mk-auml)
* [Alexander Kapitanov](https://www.linkedin.com/in/hukenovs)
* [Alexander Nagaev](https://www.linkedin.com/in/nagadit)


## Citation

```bibtex
@misc{ovodov2026signflowslt,
    title = "{SignFlow-SLT}: Towards Practical Continuous {Russian} {Sign} {Language} Translation Through Data, Architecture, and Training",
    author = "Ovodov, Ilya  and
      Surovtsev, Petr  and
      Bessmertnaia, Marina  and
      Mistiurin, Ilia  and
      Kashirin, Maxim  and
      Karamov, Mars  and
      Kapitanov, Alexander  and
      Nagaev, Alexander",
    year = "2026",
    eprint = "2612.13984",
    archivePrefix = "arXiv",
    primaryClass = "cs.CL",
    url = "https://arxiv.org/abs/2612.13984"
}
```


## License

The original code in this repository is licensed under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0)](LICENSE.txt).

You are free to copy, distribute, and adapt that code under the following terms:
* **Attribution** — You must give appropriate credit, provide a link to the license, and indicate if changes were made.
* **NonCommercial** — You may not use the material for commercial purposes.
* **ShareAlike** — If you remix, transform, or build upon the material, you must distribute your contributions under the same license as the original.

The released SLT2 checkpoint, including the fine-tuned mBART-50 weights, is distributed under the same [CC BY-NC-SA 4.0](LICENSE.txt) license. The original mBART-50 components ([facebook/mbart-large-50](https://huggingface.co/facebook/mbart-large-50)) remain under the MIT License, Copyright (c) Facebook, Inc. and its affiliates.

Third-party components keep their own licenses:

* `src/model/mvit/` is derived from [mmaction2](https://github.com/open-mmlab/mmaction2) (Copyright (c) OpenMMLab) and remains under the [Apache License 2.0](THIRD_PARTY_LICENSES/Apache-2.0.txt). The files are modified: temporal-axis handling and grouping of the initial layers were added, and the mmaction/mmcv/mmengine runtime dependencies were removed.
* `src/utils/face_detection_yunet_2023mar.onnx` is the YuNet face detector from [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), [MIT License](THIRD_PARTY_LICENSES/YuNet-MIT.txt), Copyright (c) 2020 Shiqi Yu.
