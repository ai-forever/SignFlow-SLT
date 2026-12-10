from accelerate import init_empty_weights
from einops import repeat
import json
from loguru import logger
from pathlib import Path
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import MBartConfig, MBartForConditionalGeneration, MBartTokenizer, MBart50Tokenizer

from model.model_video import FeatureExtracter, lengths_to_attention_mask
from utils.config import resolve_config_relative_path

class SLTModel2(nn.Module):
    def __init__(
        self,
        config: str,
        video_embed_dim=1024,
        lm_embed_dim=1024,
        lang="ru_RU",
        device="cuda:0",
        torch_dtype: torch.dtype = torch.bfloat16,
    ):
        super(SLTModel2, self).__init__()
        self.config = config

        self.lang = lang
        self.device = device
        self.torch_dtype = torch_dtype
        self.video_encoder = FeatureExtracter(self.config)
        if self.config.model.model_video.sign_proj:
            self.video_sign_emb = V_encoder(feature_size=video_embed_dim,emb_size=lm_embed_dim)
        else:
            self.video_sign_emb = nn.Identity()
        self.video_cls_token = nn.Parameter(torch.randn(1, 1, lm_embed_dim))
        self.video_cls_lang_tokens = nn.ParameterDict()
        for signlang in (self.config.model.model_video.cls_token_signlangs or []):
            self.video_cls_lang_tokens[signlang] = nn.Parameter(torch.randn(1, 1, lm_embed_dim))
        self.language_model, self.tokenizer = self.create_language_model()

    def load_weights(self, checkpoint_path: str):
        logger.info(f"Start loading {type(self).__name__} weights..")
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        ret = self.load_state_dict(state_dict['model'], strict=False, assign=True)
        assert not ret.missing_keys, "Missing keys found in the checkpoint"
        self.eval()

    def detect_mbart_tokenizer_class(self, tokenizer_path):
        tokenizer_dir = Path(tokenizer_path)
        tokenizer_config_path = tokenizer_dir / "tokenizer_config.json"
        if tokenizer_config_path.is_file():
            with open(tokenizer_config_path, "r") as f:
                tok_cfg = json.load(f)
            tokenizer_class = tok_cfg.get("tokenizer_class", "")
            if "MBart50" in tokenizer_class or tok_cfg.get("language_codes") == "ML50":
                return MBart50Tokenizer
            if tokenizer_class == "MBartTokenizer":
                return MBartTokenizer
        else:
            raise ValueError(f"Tokenizer config not found at {tokenizer_config_path}")

    def create_language_model(self):
        lm_cfg = resolve_config_relative_path(
            self.config.model.language_model.transformer,
            self.config.config_path,
        )
        tokenizer_cfg = resolve_config_relative_path(
            self.config.model.tokenizer,
            self.config.config_path,
        )
        logger.info(f"Loading mBART torch_dtype={self.torch_dtype}")
        # Create LM without weights download and initialization
        mbart_config = MBartConfig.from_pretrained(lm_cfg)
        with init_empty_weights():
            lm = MBartForConditionalGeneration(mbart_config)
        tokenizer_class = self.detect_mbart_tokenizer_class(tokenizer_cfg)
        logger.info(f"Tokenizer class: {tokenizer_class.__name__}")
        tokenizer = tokenizer_class.from_pretrained(
            tokenizer_cfg, src_lang=self.lang, tgt_lang=self.lang
        )
        return lm, tokenizer
    
    def encoder_forward(self, src: Tensor, src_length_batch: Tensor):
        """
        Args:
            src: packed frames (sum(lengths), C, H, W) — same layout as FeatureExtracter.
            src_length_batch: (B,) lengths in model-input (already sampled) frames.

        Returns:
            feats (B, T, C), valid_lengths (B,) long — token counts per sample.
        """
        if torch.is_tensor(src_length_batch):
            lengths = src_length_batch.tolist()
        else:
            lengths = list(src_length_batch)

        length_t = torch.as_tensor(lengths, dtype=torch.long, device=src.device)
        feats, _frames_len = self.video_encoder(src, length_t)
        # Token lengths from real frame counts (not min_t pad inside forward_mvit).
        valid = self.video_encoder.calculate_target_lengths_mvit(length_t).to(
            device=feats.device, dtype=torch.long
        )
        valid = torch.clamp(valid, min=1, max=feats.shape[1])
        return feats, valid

    def share_forward(self, src_input):
        input_ids = src_input["input_ids"].to(
            device=self.device, dtype=self.torch_dtype, non_blocking=True
        )
        src_length_batch = src_input["src_length_batch"]
        raw_video_features, valid_lengths = self.encoder_forward(
            input_ids, src_length_batch
        )  # [b, n, c], [b]
        attention_mask = lengths_to_attention_mask(valid_lengths).to(
            raw_video_features.device
        )
        attention_mask = attention_mask[:, : raw_video_features.shape[1]]
        raw_video_features = raw_video_features[:, : attention_mask.shape[1]]
        src_input["raw_video_features"] = raw_video_features
        src_input["raw_video_attention_mask"] = attention_mask
        video_embeddings = self.video_sign_emb(raw_video_features)
        (
            src_input["lm_input_embeddings"],
            src_input["lm_input_embeddings_attention_mask"],
        ) = self.lm_request(video_embeddings, attention_mask, src_input)
        return src_input

    def lm_request(self, video_embeddings, attention_mask, src_input):
        B, T_vid, _ = video_embeddings.shape
        use_cls = self.config.model.model_video.use_cls_token
        if use_cls:
            if self.config.model.model_video.cls_token_signlangs:
                signlangs = [a['signlang'] for a in src_input['attrs_batch']]
                assert all(signlang in self.video_cls_lang_tokens for signlang in signlangs), f"signlangs={signlangs} not in config.model.model_video.cls_token_signlangs:{self.video_cls_lang_tokens.keys()}"
                cls_token = torch.cat([self.video_cls_lang_tokens[signlang] for signlang in signlangs], dim=0)
            else:
                cls_token = repeat(self.video_cls_token, '() n d -> b n d', b=B)
            cls_token = cls_token.to(
                device=video_embeddings.device, dtype=video_embeddings.dtype
            )
            video_embeddings = torch.cat((cls_token, video_embeddings), dim=1)
            attention_mask = F.pad(attention_mask.flatten(1), (1, 0), value=1.)  # [b, 64] --> [b, 65]
        if video_embeddings.shape[1] > attention_mask.shape[1]:
            attention_mask = F.pad(
                attention_mask,
                (0, video_embeddings.shape[1] - attention_mask.shape[1]),
                value=0,
            )
        return video_embeddings, attention_mask

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def generate(self, src_input, max_new_tokens, num_beams, **kwargs):
        if "lm_input_embeddings" not in src_input:
            src_input = self.share_forward(src_input)
        lm_input_embeddings, attention_mask = (
            src_input["lm_input_embeddings"],
            src_input["lm_input_embeddings_attention_mask"],
        )
        lang_id = self.tokenizer.lang_code_to_id[self.lang]
        if isinstance(self.tokenizer, MBartTokenizer):
            kwargs["decoder_start_token_id"] = lang_id
        else:
            kwargs["forced_bos_token_id"] = lang_id
            kwargs.pop("decoder_start_token_id", None)
        out = self.language_model.generate(
            inputs_embeds=lm_input_embeddings.to(dtype=self.torch_dtype),
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            **kwargs,
        )
        return out


class V_encoder(nn.Module):
    def __init__(
        self,
        feature_size: int,
        emb_size: int,
    ):
        super(V_encoder, self).__init__()
        self.src_emb = nn.Linear(feature_size, emb_size)
        modules = []
        modules.append(nn.BatchNorm1d(emb_size))
        modules.append(nn.ReLU(inplace=True))
        self.bn_ac = nn.Sequential(*modules)

    def forward(self, src: Tensor):
        src = self.src_emb(src)
        src = self.bn_ac(src.permute(0, 2, 1)).permute(0, 2, 1)
        return src
