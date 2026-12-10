import runpy
from pathlib import Path
from typing import Any, Dict

import torch
import yaml
import torch.nn as nn
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from utils.config import resolve_config_relative_path

from .global_tokens import *
from .mvit import MViT


def lengths_to_attention_mask(lengths: Tensor):
    """
    Converts list of lengths (1D tensor of token counts) to attention mask
    (2D tensor len(lengths) x max(lengths)).
    """
    mask_gen = []
    for i in lengths.tolist() if torch.is_tensor(lengths) else lengths:
        tmp = torch.ones([int(i)]) + 7
        mask_gen.append(tmp)
    mask_gen = pad_sequence(mask_gen, padding_value=PAD_IDX, batch_first=True)
    img_padding_mask = (mask_gen != PAD_IDX).long()
    return img_padding_mask


def _load_feature_extractor_cfg(feature_extractor_cfg: str | Path) -> Dict[str, Any]:
    """Load mmaction-style *.py config without mmengine, or the same layout from yaml."""
    suffix = Path(feature_extractor_cfg).suffix.lower()
    if suffix == ".py":
        cfg_dict = runpy.run_path(feature_extractor_cfg)
    elif suffix in (".yaml", ".yml"):
        with open(feature_extractor_cfg) as f:
            cfg_dict = yaml.safe_load(f)
    else:
        raise ValueError(
            f"Unsupported feature extractor config {feature_extractor_cfg!r}: expected .py or .yaml"
        )
    res = {
        "model": {
            "backbone": cfg_dict['model']['backbone']
        },
    }
    return res


class _MViTFeatModel(nn.Module):
    """Thin wrapper so checkpoint keys stay ``model.backbone.*``."""

    def __init__(self, backbone: MViT):
        super().__init__()
        self.backbone = backbone

    def extract_feat(self, inputs: Tensor, data_samples=None, **kwargs):
        # [N, num_crops, C, T, H, W] -> [N * num_crops, C, T, H, W]
        inputs = inputs.view((-1,) + inputs.shape[2:])
        return self.backbone(inputs), {}


class FeatureExtracter(nn.Module):
    def __init__(self, config):
        super(FeatureExtracter, self).__init__()
        self.config = config
        feature_extractor_cfg = resolve_config_relative_path(
            self.config.model.model_video.feature_extractor_cfg,
            self.config.config_path,
        )
        self.cfg_dict = _load_feature_extractor_cfg(feature_extractor_cfg)
        backbone_cfg = self.cfg_dict["model"]["backbone"]
        self.kernel_size = backbone_cfg["patch_cfg"]["kernel_size"][0]
        self.stride = backbone_cfg["patch_cfg"]["stride"][0]
        self.init_mvit()

    def get_attention_mask(self, lengths: Tensor):
        return lengths_to_attention_mask(self.calculate_target_lengths_mvit(lengths))

    def calculate_target_lengths_mvit(self, lengths: Tensor):
        """
        Length calculation for MViT.

        ``lengths`` are in model-input frames (already temporally subsampled).
        """
        # dilation and padding are not used
        new_src_lengths = (((lengths - (self.kernel_size - 1) - 1) / self.stride) + 1).long()
        new_src_lengths = (
            new_src_lengths / self.model.backbone.sequencing_samples
        ).long() * self.model.backbone.sequencing_samples
        return new_src_lengths

    def init_mvit(self, hidden_size=1024):
        self.sampler_frame_interval = self.config.data.frame_interval
        assert self.sampler_frame_interval, "frame_interval is not set in model config"
        backbone_cfg = dict(self.cfg_dict["model"]["backbone"])
        # Drop mmaction registry / pretrain download keys; weights come from checkpoint.
        backbone_cfg.pop("type", None)
        backbone_cfg.pop("pretrained", None)
        backbone_cfg.pop("pretrained_type", None)
        backbone = MViT(**backbone_cfg)
        self.model = _MViTFeatModel(backbone)

        out_features_size = backbone.blocks[-1].mlp.fc2.out_features
        self.fc = nn.Linear(out_features_size, hidden_size)
        # Short clips can yield T_patch < sequencing_samples in MViT (reshape with 0 elements).
        # Pad temporal dim in forward_mvit to at least this many frames (sampling is done in preprocess).
        seq_s = backbone.sequencing_samples
        self._mvit_min_temporal_after_sample = max(16, seq_s * max(2, self.kernel_size) * 2)

    def forward(self, src: Tensor, src_length_batch):
        return self.forward_mvit(src, src_length_batch)

    def forward_mvit(self, src: Tensor, src_length_batch: Tensor):
        x_batch = []
        start = 0
        src_length_batch = [int(item) for item in src_length_batch.tolist()]
        for length in src_length_batch:
            end = start + length
            x_batch.append(src[start:end])
            start = end
        inputs = pad_sequence(
            x_batch, padding_value=PAD_IDX, batch_first=True
        )  # B T C H W
        # Temporal sampling is done in preprocess; only truncate here as a safety cap.
        inputs = inputs[
            :, : self.config.sequence_max_length, :
        ]
        min_tf = self._mvit_min_temporal_after_sample
        # if we use small chunks or have a very short tail chunk, we need to pad it
        # to meet the minimum temporal length
        if inputs.shape[1] < min_tf:
            last = inputs[:, -1:, :, :, :].contiguous()
            pad = last.expand(-1, min_tf - inputs.shape[1], -1, -1, -1).contiguous()
            inputs = torch.cat([inputs, pad], dim=1)
        frames_len = inputs.shape[1]
        inputs = inputs.unsqueeze(1).transpose(2, 3)  # -> B Clips=1 C T H W
        feats, _loss_kwargs = self.model.extract_feat(inputs=inputs)
        feats = feats[-1]  # outputs from different layers are packed, use the last
        if isinstance(feats, list):  # with_cls_token: output is [tokens, cls_token]
            assert len(feats) == 2
            feats = feats[0]  # B C T H' W'
        B, C, T, Hmap, Wmap = feats.shape
        feats = feats.view(B, C, T, -1).max(dim=3)[0]  # -> B, C, T
        feats = feats.transpose(1, 2)  # B T C
        B, T, C = feats.shape
        res = self.fc(feats.reshape(B * T, C))
        return res.view(B, T, -1), frames_len
