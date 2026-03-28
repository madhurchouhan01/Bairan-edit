"""
Background Replacement Video Effect — SAM2 Edition (Gradio UI)
==============================================================
Drop-in Gradio wrapper around bairan.py.
All core classes (SAM2PersonSegmenter, BackgroundManager, etc.) are unchanged.

Install deps in Colab:
    !pip install gradio
    !pip install git+https://github.com/facebookresearch/sam2.git
    !pip install moviepy opencv-python numpy torch torchvision ultralytics

Run:
    python bairan_gradio.py
    # or in Colab:
    # !python bairan_gradio.py
"""

# ─────────────────────────────────────────────
#  ALL ORIGINAL IMPORTS  (unchanged)
# ─────────────────────────────────────────────
from ultralytics import YOLO
import sys
import cv2
import numpy as np
import torch
from pathlib import Path
from moviepy.editor import VideoFileClip, AudioFileClip, vfx

# ─────────────────────────────────────────────
#  NEW: Gradio + stdlib imports
# ─────────────────────────────────────────────
import gradio as gr
import tempfile
import os
import traceback


# ══════════════════════════════════════════════
# ALL ORIGINAL CLASSES  (100% unchanged)
# ══════════════════════════════════════════════

class SAM2PersonSegmenter:
    def __init__(self, checkpoint_path: str, device: str = "auto"):
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        print(f"[SAM2] Loading checkpoint: {checkpoint_path}  (device={self.device})")
        self._load_model(checkpoint_path)
        print("[YOLO] Loading person detector...")
        self.detector = YOLO("yolov8n.pt")

    def _load_model(self, checkpoint_path: str):
        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError:
            sys.exit(
                "[ERROR] SAM2 not installed.\n"
                "  pip install git+https://github.com/facebookresearch/sam2.git"
            )

        ckpt_name = Path(checkpoint_path).stem
        config_map = {
            "sam2_hiera_tiny":      "sam2_hiera_t.yaml",
            "sam2_hiera_small":     "sam2_hiera_s.yaml",
            "sam2_hiera_base_plus": "sam2_hiera_b+.yaml",
            "sam2_hiera_large":     "sam2_hiera_l.yaml",
        }
        config = config_map.get(ckpt_name)
        if config is None:
            print(f"[SAM2] Unknown checkpoint '{ckpt_name}', defaulting to large config.")
            config = "sam2_hiera_l.yaml"

        sam2_model = build_sam2(config, checkpoint_path, device=self.device)
        self.predictor = SAM2ImagePredictor(sam2_model)

    def detect_person_bbox(self, frame_bgr):
        results = self.detector(frame_bgr, verbose=False)[0]
        boxes = []
        for box, cls, conf in zip(results.boxes.xyxy, results.boxes.cls, results.boxes.conf):
            if int(cls) == 0 and conf > 0.5:
                boxes.append(box.cpu().numpy())
        return boxes

    def segment_person(self, frame_bgr, border_kernel_size=10):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w = frame_bgr.shape[:2]

        self.predictor.set_image(frame_rgb)

        boxes = self.detect_person_bbox(frame_bgr)
        if len(boxes) == 0:
            print("[WARN] No person detected → using center fallback")
            boxes = [np.array([w*0.3, h*0.1, w*0.7, h*0.9])]

        best_mask = None
        best_area = 0

        for box in boxes:
            masks, scores, _ = self.predictor.predict(
                box=box.reshape(1, 4),
                multimask_output=False
            )
            mask = masks[0]
            area = mask.sum()
            if area > best_area:
                best_area = area
                best_mask = mask

        mask = best_mask.astype(bool)

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = mask.astype(bool)

        kernel = np.ones((border_kernel_size, border_kernel_size), np.uint8)
        dilated = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)
        border_mask = (dilated - mask.astype(np.uint8)).astype(bool)

        return mask, border_mask

    @staticmethod
    def _build_center_weighted_grid(h: int, w: int):
        pts, labels = [], []
        for ry in [0.25, 0.35, 0.50, 0.65, 0.80]:
            for rx in [0.35, 0.50, 0.65]:
                pts.append([int(rx * w), int(ry * h)])
                labels.append(1)
        return np.array(pts, dtype=np.float32), np.array(labels, dtype=np.int32)

    @staticmethod
    def _clean_mask(mask: np.ndarray) -> np.ndarray:
        uint_mask = mask.astype(np.uint8) * 255
        num_labels, label_map, stats, _ = cv2.connectedComponentsWithStats(uint_mask)
        if num_labels <= 1:
            return mask
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest = int(np.argmax(areas)) + 1
        clean = (label_map == largest)
        return clean


def zoom_effect(image: np.ndarray, zoom_ratio: float) -> np.ndarray:
    h, w = image.shape[:2]
    new_h, new_w = int(h * zoom_ratio), int(w * zoom_ratio)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    start_y = (new_h - h) // 2
    start_x = (new_w - w) // 2
    return resized[start_y: start_y + h, start_x: start_x + w]


def composite_frame(frame, bg_frame, mask, border_mask, reveal_fraction=1.0):
    h, w = frame.shape[:2]
    if bg_frame.shape[:2] != (h, w):
        bg_frame = cv2.resize(bg_frame, (w, h))

    half_h = h // 2
    shift  = int(half_h * reveal_fraction)

    curtain = np.zeros_like(frame)
    top_part = frame[:half_h, :]
    curtain[max(0, 0 - shift):half_h - shift if shift < half_h else 0, :] = top_part[max(0, shift):, :]
    bottom_part = frame[half_h:, :]
    curtain[half_h + shift:h, :] = bottom_part[:h - (half_h + shift), :]

    reveal_mask = np.zeros((h, w), dtype=bool)
    reveal_mask[half_h - shift:half_h + shift, :] = True
    reveal3 = reveal_mask[..., None]

    m3 = mask[..., None]
    b3 = border_mask[..., None]

    fg         = np.where(m3, frame, 0)
    border_px  = np.where(b3, [255, 255, 255], 0)
    bg_vis     = np.where(reveal3 & ~m3 & ~b3, bg_frame, 0)
    curtain_vis = np.where(~reveal3 & ~m3 & ~b3, curtain, 0)

    return (fg + border_px + bg_vis + curtain_vis).clip(0, 255).astype(np.uint8)


def apply_shake(frame, t, intensity=8.0, freq=6.0):
    h, w = frame.shape[:2]
    dx = int(intensity * np.sin(2 * np.pi * freq * t)) + np.random.randint(-2, 3)
    dy = int(intensity * np.cos(2 * np.pi * freq * t)) + np.random.randint(-2, 3)
    M  = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)


class CurtainReveal:
    def __init__(self, effect_start, curtain_duration):
        self.start    = effect_start
        self.end      = effect_start + curtain_duration
        self.duration = curtain_duration

    def fraction(self, t):
        if t < self.start:  return 0.0
        if t >= self.end:   return 1.0
        return (t - self.start) / self.duration


class BackgroundManager:
    def __init__(self, image_paths, frame_size, effect_start, interval=0.5,
                 ken_burns=True, ken_burns_max_zoom=1.08, grayscale_from_index=2):
        self.w, self.h     = frame_size
        self.effect_start  = effect_start
        self.interval      = interval
        self.ken_burns     = ken_burns
        self.max_zoom      = ken_burns_max_zoom
        self.grayscale_idx = grayscale_from_index
        self.images        = []

        for idx, path in enumerate(image_paths):
            img = cv2.imread(path)
            if img is None:
                raise FileNotFoundError(f"Cannot load background image: {path}")
            scale = self.h / img.shape[0]
            new_w = int(img.shape[1] * scale)
            img   = cv2.resize(img, (new_w, self.h))
            if new_w >= self.w:
                x0  = (new_w - self.w) // 2
                img = img[:, x0: x0 + self.w]
            else:
                pad = self.w - new_w
                img = cv2.copyMakeBorder(img, 0, 0, pad // 2, pad - pad // 2,
                                         cv2.BORDER_REFLECT)
            if idx >= self.grayscale_idx:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                img  = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            self.images.append(img)

    def get_frame(self, t):
        elapsed    = max(0.0, t - self.effect_start)
        idx        = int(elapsed / self.interval) % len(self.images)
        img        = self.images[idx].copy()
        if self.ken_burns:
            slot_t     = (elapsed % self.interval) / self.interval
            zoom_ratio = 1.0 + (self.max_zoom - 1.0) * slot_t
            img        = zoom_effect(img, zoom_ratio)
        return img


def build_processor(freeze_start, bg_manager, curtain, segmenter, border_kernel):
    _cache: dict = {}

    def process_frame(get_frame, t):
        frame = get_frame(t)
        if t < freeze_start:
            return frame

        if "mask" not in _cache:
            print("\n[SAM2] Running segmentation on frozen frame (once only)...")
            mask, border_mask = segmenter.segment_person(frame, border_kernel)
            _cache["mask"]        = mask
            _cache["border_mask"] = border_mask
            coverage = mask.sum() / mask.size * 100
            print(f"[SAM2] Mask coverage: {coverage:.1f}% of frame")

        mask        = _cache["mask"]
        border_mask = _cache["border_mask"]
        bg_frame    = bg_manager.get_frame(t)
        reveal      = curtain.fraction(t)
        output      = composite_frame(frame, bg_frame, mask, border_mask, reveal)
        output      = apply_shake(output, t - freeze_start, intensity=8, freq=6)
        return output

    return process_frame


# ══════════════════════════════════════════════
# NEW: GRADIO PROCESSING FUNCTION
# ══════════════════════════════════════════════

def run_pipeline(
    input_video,        # str  — temp path from Gradio file upload
    audio_file,         # str  — temp path
    bg_images,          # list[str] — temp paths
    checkpoint_file,    # str  — temp path
    freeze_start,       # float
    curtain_dur,        # float
    interval,           # float
    border_kernel,      # int
    fps,                # int
    ken_burns,          # bool
    max_zoom,           # float
    grayscale_from,     # int
    device_choice,      # str
):
    logs = []

    def log(msg):
        print(msg)
        logs.append(msg)

    try:
        # ── Validate ──────────────────────────────────────────────────────
        if input_video is None:
            return None, "❌ Please upload an input video."
        if audio_file is None:
            return None, "❌ Please upload an audio file."
        if not bg_images:
            return None, "❌ Please upload at least one background image."
        if checkpoint_file is None:
            return None, "❌ Please upload the SAM2 checkpoint (.pt) file."

        # Gradio returns a single path string for single-file upload
        # and a list for multi-file — normalise here
        if isinstance(bg_images, str):
            bg_images = [bg_images]

        log(f"[INFO] Input video   : {input_video}")
        log(f"[INFO] Audio file    : {audio_file}")
        log(f"[INFO] BG images     : {bg_images}")
        log(f"[INFO] Checkpoint    : {checkpoint_file}")

        # ── Load assets ────────────────────────────────────────────────────
        video = VideoFileClip(input_video)
        log(f"[INFO] Video loaded  : {video.duration:.2f}s  {video.w}×{video.h}  {video.fps:.1f}fps")

        audio_clip     = AudioFileClip(audio_file)
        audio_duration = audio_clip.duration
        log(f"[INFO] Audio duration: {audio_duration:.2f}s")

        # ── Freeze ─────────────────────────────────────────────────────────
        freeze_t = min(freeze_start, video.duration - 1 / video.fps)
        log(f"[INFO] Freezing at t={freeze_t:.2f}s")

        frozen_video = (
            video
            .fx(vfx.freeze, t=freeze_t, freeze_duration=max(0, audio_duration - freeze_t))
            .subclip(0, audio_duration)
        )

        # ── SAM2 segmenter ─────────────────────────────────────────────────
        log("[INFO] Loading SAM2 segmenter...")
        segmenter = SAM2PersonSegmenter(
            checkpoint_path=checkpoint_file,
            device=device_choice,
        )

        # ── Effect objects ─────────────────────────────────────────────────
        curtain = CurtainReveal(
            effect_start     = freeze_start,
            curtain_duration = curtain_dur,
        )
        log(f"[INFO] Curtain: {freeze_start}s → {curtain.end:.2f}s")

        bg_manager = BackgroundManager(
            image_paths          = bg_images,
            frame_size           = (video.w, video.h),
            effect_start         = freeze_start,
            interval             = interval,
            ken_burns            = ken_burns,
            ken_burns_max_zoom   = max_zoom,
            grayscale_from_index = grayscale_from,
        )

        # ── Compositing ────────────────────────────────────────────────────
        log("[INFO] Building compositing pipeline...")
        processor   = build_processor(freeze_start, bg_manager, curtain, segmenter, border_kernel)
        final_video = frozen_video.fl(processor)
        final_video = final_video.set_audio(audio_clip)

        # ── Render ─────────────────────────────────────────────────────────
        out_path = tempfile.mktemp(suffix=".mp4")
        log(f"[INFO] Rendering to {out_path} ...")

        final_video.write_videofile(
            out_path,
            fps     = fps,
            codec   = "libx264",
            audio   = True,
            threads = 4,
            logger  = "bar",
        )
        log(f"[SUCCESS] Done → {out_path}")
        return out_path, "\n".join(logs)

    except Exception as e:
        tb = traceback.format_exc()
        return None, f"[ERROR] {e}\n\n{tb}"


# ══════════════════════════════════════════════
# NEW: GRADIO UI LAYOUT
# ══════════════════════════════════════════════

def build_ui():
    with gr.Blocks(title="SAM2 Background Replacement") as demo:

        gr.Markdown(
            """
            # 🎬 SAM2 Background Replacement
            Upload your video, audio, background images and SAM2 checkpoint — then click **Run**.
            """
        )

        with gr.Row():
            # ── LEFT COLUMN: File uploads ──────────────────────────────
            with gr.Column(scale=1):
                gr.Markdown("### 📂 Input Files")

                input_video = gr.Video(
                    label="Input Video",
                    sources=["upload"],
                )
                audio_file = gr.Audio(
                    label="Audio File (drives output duration)",
                    type="filepath",
                    sources=["upload"],
                )
                bg_images = gr.File(
                    label="Background Images (upload multiple)",
                    file_count="multiple",
                    file_types=["image"],
                )
                # checkpoint_file = gr.File(
                #     label="SAM2 Checkpoint (.pt)",
                #     file_types=[".pt"],
                # )
                checkpoint_file = gr.State("/content/checkpoints/sam2_hiera_large.pt")

                # if not os.path.exists(checkpoint_file):
                #     return None, f"❌ SAM2 checkpoint not found at {checkpoint_file}"
            # ── RIGHT COLUMN: Parameters ───────────────────────────────
            with gr.Column(scale=1):
                gr.Markdown("### ⚙️ Parameters")

                freeze_start = gr.Slider(
                    label="Freeze Start (s) — video freezes here",
                    minimum=0.5, maximum=60.0, value=5.0, step=0.5,
                )
                curtain_dur = gr.Slider(
                    label="Curtain Duration (s)",
                    minimum=1.0, maximum=20.0, value=6.0, step=0.5,
                )
                interval = gr.Slider(
                    label="BG Image Interval (s)",
                    minimum=0.1, maximum=5.0, value=0.5, step=0.1,
                )
                border_kernel = gr.Slider(
                    label="White Border Size (px)",
                    minimum=0, maximum=40, value=10, step=1,
                )
                fps = gr.Slider(
                    label="Output FPS",
                    minimum=12, maximum=60, value=24, step=1,
                )

                with gr.Row():
                    ken_burns = gr.Checkbox(label="Ken Burns Zoom", value=True)
                    max_zoom  = gr.Slider(
                        label="Max Zoom", minimum=1.0, maximum=1.3, value=1.08, step=0.01,
                    )

                grayscale_from = gr.Number(
                    label="Grayscale BGs from index",
                    value=2, precision=0,
                )
                device_choice = gr.Radio(
                    choices=["auto", "cuda", "cpu"],
                    value="auto",
                    label="Device",
                )

        run_btn = gr.Button("🚀 Run Pipeline", variant="primary", size="lg")

        gr.Markdown("### 📤 Output")
        with gr.Row():
            output_video = gr.Video(label="Result Video")
            log_box      = gr.Textbox(
                label="Logs", lines=18, interactive=False,
            )

        # ── Wire up ────────────────────────────────────────────────────
        run_btn.click(
            fn=run_pipeline,
            inputs=[
                input_video, audio_file, bg_images, checkpoint_file,
                freeze_start, curtain_dur, interval, border_kernel,
                fps, ken_burns, max_zoom, grayscale_from, device_choice,
            ],
            outputs=[output_video, log_box],
        )

    return demo


# ══════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════

if __name__ == "__main__":
    demo = build_ui()
    # share=True gives a public tunnel URL in Colab
    demo.launch(share=True, debug=True)