from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple, Sequence, Tuple, Union
import os

import cv2
import numpy as np
import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)



class CropResizeArgs(NamedTuple):
    """Precomputed window for crop→pad→resize."""
    y0: int
    y1: int
    x0: int
    x1: int
    pad_top: int
    pad_bottom: int
    pad_left: int
    pad_right: int
    needs_pad: bool
    out_h: int
    out_w: int


class FaceCrop:
    DETECTOR_NAME = "face_detection_yunet_2023mar.onnx"


    def __init__(self, config):
        # Legacy FaceCrop resized the window to 300×300, then CenterCrop(224).
        # Direct resize→224 uses scaled margins / a center keep-fraction of 224/300.
        self.out_shape = (config.input_size, config.input_size)  # (224, 224)
        self.center_keep = config.input_size / config.resize  # for whole frame crop
        self.reference_frames = config.data.face_crop.reference_frames
        # Margins scaled for direct resize→224. Legacy: [1.85, 0.85, 2.85]. Fixed for direct resize→224: [1.2547, 0.2547, 2.2547]
        original_side_up_bottom_margin = config.data.face_crop.margins
        margin_shrink = (original_side_up_bottom_margin[0] + 0.5)*(1 - self.center_keep)
        self.side_up_bottom_margin = [x - margin_shrink for x in original_side_up_bottom_margin]
        self.detector_max_side = config.detector_max_resolution
        self.max_resize_workers = min(config.max_resize_workers, max(1, (os.cpu_count() or 4)))
        self.detector = cv2.FaceDetectorYN.create(
            str(Path(__file__).parent / self.DETECTOR_NAME),
            "",
            input_size=(0, 0),
            top_k=1,
        )

    def __call__(
        self, imgs: Sequence[np.ndarray], device: str | torch.device = "cpu"
    ) -> torch.Tensor:
        crop = self.find_crop_rectangle(imgs)
        resized = self.process_frames(imgs, crop)
        return self.frames_to_tensor(resized, device)

    def find_faces(
        self, imgs, det_h: int, det_w: int, scale_x: float, scale_y: float
    ):
        self.detector.setInputSize((det_w, det_h))
        return [
            self.find_single_face(img, det_h, det_w, scale_x, scale_y) for img in imgs
        ]

    def find_single_face(
        self, img, det_h: int, det_w: int, scale_x: float, scale_y: float
    ):
        det_img = self._prepare_detect_image(img, det_h, det_w)
        _, faces = self.detector.detect(det_img)
        if faces is None or len(faces) == 0:
            return None, None, None, None
        if len(faces) > 1:
            faces = sorted(faces.tolist(), key=lambda f: max(f[2], f[3]), reverse=True)
        x, y, w, h = faces[0][:4]
        # YuNet coords are in detect-image space; map back to original resolution.
        x, y, w, h = x * scale_x, y * scale_y, w * scale_x, h * scale_y
        sz = max(w, h)
        return x + (w - sz) / 2, y + (h - sz) / 2, sz, sz

    def median_box(self, faces):
        np_f = np.asarray([f for f in faces if f[0] is not None])
        if len(np_f) >= 1:
            med_f = np.median(np_f, axis=0)
            return med_f
        else:
            return None, None, None, None

    def face_to_crop(self, x, y, w, h):
        """
        return l, t, r, b for image crop based on largest face or None*4 if no face found
        """
        if x is None:
            return None, None, None, None
        l, t, r, b = (
            round(x - w * self.side_up_bottom_margin[0]),
            round(y - h * self.side_up_bottom_margin[1]),
            round(x + w + w * self.side_up_bottom_margin[0]),
            round(y + h + h * self.side_up_bottom_margin[2]),
        )
        return l, t, r, b

    def whole_frame_crop(self, shape):
        """Letterbox to square, then keep center (to match legacy resize+CenterCrop)."""
        h, w = shape[0], shape[1]
        if w > h:
            pad = w - h
            pad_top = pad // 2
            left, top, right, bottom = 0, -pad_top, w, h + pad - pad_top
            side = w
        elif h > w:
            pad = h - w
            pad_left = pad // 2
            left, top, right, bottom = -pad_left, 0, w + pad - pad_left, h
            side = h
        else:
            left, top, right, bottom = 0, 0, w, h
            side = w
        # Legacy: square → resize 300 → center-crop 224 = keep center (224/300)*side.
        trim = side * (1.0 - self.center_keep) / 2.0
        return (
            round(left + trim),
            round(top + trim),
            round(right - trim),
            round(bottom - trim),
        )

    def make_crop_resize_args(
        self, crop: Tuple[int, int, int, int], frame_h: int, frame_w: int
    ) -> CropResizeArgs:
        left, top, right, bottom = (int(x) for x in crop)
        y0, y1 = max(0, top), min(frame_h, bottom)
        x0, x1 = max(0, left), min(frame_w, right)
        pad_top = y0 - top
        pad_left = x0 - left
        pad_bottom = bottom - y1
        pad_right = right - x1
        out_h, out_w = self.out_shape
        return CropResizeArgs(
            y0=y0,
            y1=y1,
            x0=x0,
            x1=x1,
            pad_top=pad_top,
            pad_bottom=pad_bottom,
            pad_left=pad_left,
            pad_right=pad_right,
            needs_pad=bool(pad_top or pad_bottom or pad_left or pad_right),
            out_h=out_h,
            out_w=out_w,
        )

    @staticmethod
    def crop_resize_one(img: np.ndarray, args: CropResizeArgs) -> np.ndarray:
        """Crop → pad → INTER_LINEAR resize for a single BGR frame."""
        if args.y1 > args.y0 and args.x1 > args.x0:
            patch = img[args.y0 : args.y1, args.x0 : args.x1]
        else:
            patch = np.empty((0, 0, 3), dtype=img.dtype)
        if args.needs_pad:
            patch = cv2.copyMakeBorder(
                patch,
                args.pad_top,
                args.pad_bottom,
                args.pad_left,
                args.pad_right,
                cv2.BORDER_CONSTANT,
                value=114,
            )
        return cv2.resize(
            patch, (args.out_w, args.out_h), interpolation=cv2.INTER_LINEAR
        )

    def process_img(self, img: np.ndarray, crop: Tuple[int, int, int, int]) -> np.ndarray:
        args = self.make_crop_resize_args(crop, img.shape[0], img.shape[1])
        return self.crop_resize_one(img, args)

    def process_frames(
        self,
        imgs: Union[Sequence[np.ndarray], np.ndarray],
        crop: Tuple[int, int, int, int],
    ) -> np.ndarray:
        """
        Shared crop window → resize to OUT_SHAPE for every frame.

        Resize uses a thread pool.
        Returns uint8 (N, H, W, 3) BGR with H, W = OUT_SHAPE.
        """
        if isinstance(imgs, np.ndarray) and imgs.ndim == 4:
            n, frame_h, frame_w = imgs.shape[0], imgs.shape[1], imgs.shape[2]
            imgs_list = [imgs[i] for i in range(n)]
        else:
            n = len(imgs)
            frame_h, frame_w = imgs[0].shape[:2]
            imgs_list = list(imgs)

        args = self.make_crop_resize_args(crop, frame_h, frame_w)
        out = np.empty((n, args.out_h, args.out_w, 3), dtype=np.uint8)

        if n == 1:
            out[0] = self.crop_resize_one(imgs_list[0], args)
            return out

        n_workers = min(self.max_resize_workers, n)

        def _resize(im: np.ndarray) -> np.ndarray:
            return FaceCrop.crop_resize_one(im, args)

        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for i, resized in enumerate(pool.map(_resize, imgs_list)):
                out[i] = resized
        return out

    def find_crop_rectangle(
        self, frames: Sequence[np.ndarray]
    ) -> Tuple[int, int, int, int]:
        """Run YuNet on the given reference frames and return median (l, t, r, b)."""
        ref_indices = [int((len(frames) - 1) * rf) for rf in self.reference_frames]
        ref_imgs = [frames[i] for i in ref_indices]
        
        orig_h, orig_w = ref_imgs[0].shape[:2]
        det_h, det_w, scale_x, scale_y = self._detect_hw(orig_h, orig_w)
        faces = self.find_faces(ref_imgs, det_h, det_w, scale_x, scale_y)
        face = self.median_box(faces)
        if face[0] is not None:
            return self.face_to_crop(*face)
        return self.whole_frame_crop(ref_imgs[0].shape)

    def frames_to_tensor(
        self,
        imgs: Union[Sequence[np.ndarray], np.ndarray],
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """BGR→RGB, ImageNet-normalize. Expects OUT_SHAPE (224×224) frames.

        Normalization is done in float32 for stability, then cast to ``dtype``
        (e.g. bfloat16) for the model forward.
        """
        out_h, out_w = self.out_shape
        if isinstance(imgs, np.ndarray) and imgs.ndim == 4:
            resized = imgs
        else:
            resized = np.empty((len(imgs), out_h, out_w, 3), dtype=np.uint8)
            for i, img in enumerate(imgs):
                resized[i] = img

        x = torch.from_numpy(np.ascontiguousarray(resized))
        x = x.to(device=device, non_blocking=True)
        x = x.flip(-1).permute(0, 3, 1, 2).to(dtype=torch.float32).div_(255.0)
        mean = x.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = x.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
        x = x.sub_(mean).div_(std)
        if dtype != torch.float32:
            x = x.to(dtype=dtype)
        return x

    def _detect_hw(self, orig_h: int, orig_w: int) -> Tuple[int, int, float, float]:
        """Return detect HxW and factors that map detect coords -> original coords."""
        if self.detector_max_side <= 0:
            return orig_h, orig_w, 1.0, 1.0
        current_max = max(orig_h, orig_w)
        if current_max > self.detector_max_side:
            ratio = self.detector_max_side / current_max
            det_h = max(1, round(orig_h * ratio))
            det_w = max(1, round(orig_w * ratio))
            return det_h, det_w, orig_w / det_w, orig_h / det_h
        return orig_h, orig_w, 1.0, 1.0

    def _prepare_detect_image(self, img: np.ndarray, det_h: int, det_w: int) -> np.ndarray:
        orig_h, orig_w = img.shape[:2]
        if det_h == orig_h and det_w == orig_w:
            return img
        return cv2.resize(img, (det_w, det_h), interpolation=cv2.INTER_AREA)
