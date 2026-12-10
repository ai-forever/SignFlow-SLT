from loguru import logger
from pathlib import Path
import re
import torch
from typing import Dict, Any

from model.model import SLTModel2
from utils.load_video import get_frames
from utils.face_crop import FaceCrop

_DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "half": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
    "float": torch.float32,
}

def resolve_torch_dtype(name: str | torch.dtype) -> torch.dtype:
    if isinstance(name, torch.dtype):
        return name
    key = str(name).strip().lower()
    if key not in _DTYPE_MAP:
        raise ValueError(
            f"Unknown torch_dtype={name!r}. Expected one of {sorted(_DTYPE_MAP)}"
        )
    return _DTYPE_MAP[key]


class SLTTranslator:
    def __init__(self, config):
        self.config = config
        self.model_weights = Path(self.config.model_root, self.config.model_weights)
        
        self.face_crop = FaceCrop(self.config)
        self.model = self._load_slt_model(
            self.config,
            self.model_weights,
        )
        
    def _reinit_model(self):
        self.model = self._load_slt_model(
            self.config,
            self.model_weights,
        )

    def _load_slt_model(self, config, resources_path: str) -> SLTModel2:
        dtype = resolve_torch_dtype(config.torch_dtype)
        logger.info(
            f"Start model initializing.. path={resources_path} "
        )
        try:
            model = SLTModel2(
                config=config,
                device=config.device,
                torch_dtype=dtype,
            )
            model.load_weights(self.model_weights)
        except Exception as e:
            logger.exception(
                f"Failed to initialize model instance! path={self.config.config_path} Error: {e}"
            )
            raise

        model.to(device=config.device, dtype=dtype)
        model.eval()
        logger.info(
            f"Model is successfully loaded from {resources_path} "
        )
        return model


    def _decode_generate(self,
        src_input: Dict[str, Any],
        gen_kwargs: Dict[str, Any],
    ) -> str:
        output = self.model.generate(
            src_input,
            max_new_tokens=self.config.max_new_tokens,
            **gen_kwargs,
        )[0]
        return self.model.tokenizer.decode(output, skip_special_tokens=True)

    def basic_sanity_check(self, translation: str) -> bool:
        translation = translation.strip()
        if len(translation) == 0:
            return False
        words = translation.split(" ")
        n_words = len(words)
        total_chars = sum(len(w) for w in words)
        char_word_ratio = total_chars / n_words
        if char_word_ratio > 15:
            return False
        return True

    def _normalize_words_for_loop_check(self,translation: str) -> list[str]:
        text = translation.lower().replace("ё", "е")
        text = re.sub(r"[^\w\s\-]+", " ", text, flags=re.UNICODE)
        return text.split()


    def has_consecutive_loop(self,
        translation: str,
        *,
        min_repeats: int = 3,
        ngram_sizes: tuple[int, ...] = range(2, 9),
    ) -> bool:
        """Detect consecutive phrase loops (same word n-gram repeated back-to-back).

        Thresholds: short bigrams need ``min_repeats`` (default 3); longer phrases
        (n>=3) trigger already at 2 consecutive copies.
        """
        words = self._normalize_words_for_loop_check(translation)
        if len(words) < 4:
            return False

        for n in ngram_sizes:
            needed_reps = min_repeats if n <= 2 else max(2, min_repeats - 1)
            if len(words) < n * needed_reps:
                continue
            i = 0
            while i + n * needed_reps <= len(words):
                gram = words[i : i + n]
                reps = 1
                j = i + n
                while j + n <= len(words) and words[j : j + n] == gram:
                    reps += 1
                    j += n
                # Truncated final copy of the same phrase.
                rem = len(words) - j
                if (
                    rem > 0
                    and rem < n
                    and rem >= max(2, (n + 1) // 2)
                    and words[j:] == gram[:rem]
                ):
                    reps += 1
                if reps >= needed_reps:
                    return True
                i = j if reps > 1 else i + 1
        return False

    def translate(self, video_fn: str):
        if not Path(video_fn).is_file():
            logger.error(f"Video file not found: {video_fn}")
            return None
        try:
            frames, crop = get_frames(video_fn, self.face_crop, self.model.video_encoder.sampler_frame_interval, self.config.sequence_max_length)
            if frames is None:
                logger.error(f"No frames found at {video_fn}.")
                return None
            # BGR→RGB, normalization, convert to tensor in model dtype
            input_ids = self.face_crop.frames_to_tensor(
                frames,
                device=self.config.device,
                dtype=self.model.torch_dtype,
            )
            src_input = {
                "input_ids": input_ids,
                "src_length_batch": torch.tensor([input_ids.shape[0]]),  # BS = 1
                "attrs_batch": [{"signlang": "ru_RSL"}],
            }
            gen_kwargs = {
                "do_sample": False,
                "num_beams": self.config.num_beams,
            }
            if self.config.regen:
                gen_kwargs.update(
                    {
                        "num_beam_groups": self.config.num_beams,
                        "diversity_penalty": self.config.regen_diversity_penalty,
                    }
                )
            with torch.inference_mode():
                result = self._decode_generate(src_input, gen_kwargs)
                if not self.basic_sanity_check(result):
                    return None

                # Auto loop-regen: no_repeat_ngram_size only on the second pass.
                if self.config.loop_regen_enabled and self.has_consecutive_loop(
                    result, min_repeats=self.config.loop_min_repeats
                ):
                    ngram = int(self.config.loop_regen_no_repeat_ngram_size)
                    logger.warning(
                        f"Consecutive loop detected, regenerating "
                        f"with no_repeat_ngram_size={ngram}. "
                        f"First pred: {result!r}"
                    )
                    loop_kwargs = {
                        "do_sample": False,
                        "num_beams": self.config.num_beams,
                        "no_repeat_ngram_size": ngram,
                    }
                    result = self._decode_generate(src_input, loop_kwargs)
                    logger.info(
                        f"Task: loop-regen result "
                        f"(still_loop={self.has_consecutive_loop(result, min_repeats=self.config.loop_min_repeats)}): "
                        f"{result!r}"
                    )
                    if not self.basic_sanity_check(result):
                        return None
                    # Return regen output even if it still loops.
                    return result

            return result
        except Exception as e:
            logger.exception(f"Task wasn't processed successfully.\n{e}")
            if "out of memory" in str(e).lower():
                self._reinit_model()
            return None
