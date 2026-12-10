from typing import Dict, List, Tuple, Union

import numpy as np
import cv2
from loguru import logger
from utils.face_crop import FaceCrop

# frame_interval in the model config is defined for this source rate.
_NOMINAL_FPS = 30.0


def _fps_adjusted_interval(frame_interval: int, fps: float) -> int:
    """Scale a 30 fps frame_interval to the video's real fps and keep it an int.

    ``round(frame_interval * fps / 30)``, at least 1. A value of 1 keeps every frame.
    """
    scaled = frame_interval * (fps / _NOMINAL_FPS)
    return max(1, int(round(scaled)))


def _read_sampled_frames(
    cap: cv2.VideoCapture,
    frame_interval: int,
    max_keep: int,
) -> List[np.ndarray]:
    """
    Decode with temporal sampling.

    Keeps every `frame_interval`-th frame until `max_keep`.

    Returns sampled_fullres_frames.
    """
    frames: List[np.ndarray] = []
    raw_idx = 0
    try:
        while len(frames) < max_keep:
            take = raw_idx % frame_interval == 0
            if take:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
            elif not cap.grab():
                break
            raw_idx += 1
    finally:
        cap.release()
    if raw_idx <= 0:
        return []
    return frames

def get_frames(
    video_fn: str,
    face_crop: FaceCrop,
    frame_interval: int,
    sequence_max_length: int,
) -> Tuple[np.ndarray | None, Tuple[int, int, int, int]]:
    """
    Decode with temporal sampling and return FaceCrop OUT_SHAPE frames.

    `frame_interval` is for 30 fps and is rescaled to the video fps before sampling.
    Samples frames at that spacing, runs YuNet on sampled reference frames,
    then batch-crops kept frames to face_crop.OUT_SHAPE.

    Returns (cropped_frames NxHxWx3 uint8 BGR, crop_ltrb).
    If no frames are found, returns (None, (0, 0, 0, 0)).
    """

    cap = cv2.VideoCapture(video_fn)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = _NOMINAL_FPS
    effective_interval = _fps_adjusted_interval(frame_interval, fps)
    raw_frames = _read_sampled_frames(
        cap,
        frame_interval=effective_interval,
        max_keep=sequence_max_length,
    )
    if not raw_frames:
        return None, (0, 0, 0, 0)
    crop = face_crop.find_crop_rectangle(raw_frames)
    frames = face_crop.process_frames(raw_frames, crop)

    logger.info(
        f"Input video fps: {fps}, frame_interval {frame_interval}" + (f" -> {effective_interval}, " if effective_interval != frame_interval else ", ") +
        f"sampled frames: {len(frames)} " +
        f"cropped to {face_crop.out_shape[1]}x{face_crop.out_shape[0]}. "
    )
    return frames, crop