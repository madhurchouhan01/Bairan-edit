"""
Background Replacement Video Effect — SAM2 Edition
====================================================
Replaces MediaPipe with SAM2 (Segment Anything Model 2) for accurate,
flicker-free full-body person segmentation.

Timeline:
    0s → --start   : raw video plays normally
    --start → end  : video freezes; curtain opens; cycling BG images appear

Layer stack during effect phase:
    Layer 3 (top)  : Frozen subject with white border
    Layer 2 (mid)  : Solid black (unrevealed curtain area)
    Layer 1 (back) : Cycling background images (revealed through curtain)

Installation:
    # 1. Install SAM2
    pip install git+https://github.com/facebookresearch/sam2.git

    # 2. Download a SAM2 checkpoint (recommended: sam2_hiera_large)
    mkdir -p checkpoints
    wget -P checkpoints https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt

    # 3. Other deps
    pip install moviepy opencv-python numpy torch torchvision

Usage:
    python background_replacement.py \\
        --input       input.mp4 \\
        --audio       music.mp3 \\
        --output      output.mp4 \\
        --images      img1.png img2.png img3.png \\
        --checkpoint  checkpoints/sam2_hiera_large.pt \\
        --start       5.0 \\
        --curtain-dur 6.0 \\
        --interval    0.5 \\
        --border      10 \\
        --fps         24

SAM2 Checkpoint options (download from Meta):
    sam2_hiera_tiny.pt   — fastest, least accurate
    sam2_hiera_small.pt  — good balance
    sam2_hiera_base_plus.pt
    sam2_hiera_large.pt  — RECOMMENDED: best segmentation quality
"""
from ultralytics import YOLO
import argparse
import sys
import cv2
import numpy as np
import torch
from pathlib import Path
from moviepy.editor import VideoFileClip, AudioFileClip, vfx


# ══════════════════════════════════════════════
# SAM2 SEGMENTER
# ══════════════════════════════════════════════

class SAM2PersonSegmenter:
    """
    Uses SAM2's video predictor to track a person across frames.

    Strategy:
        1. On the freeze frame, run SAM2 image predictor with an automatic
           'everything' prompt, then pick the largest mask (the person).
        2. The mask is fixed — no per-frame re-detection needed because
           the video is frozen (every frame is identical after freeze_start).
        3. For a non-frozen use-case you could extend this with SAM2's
           video propagation API.
    """

    def __init__(self, checkpoint_path: str, device: str = "auto"):
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        print(f"[SAM2] Loading checkpoint: {checkpoint_path}  (device={self.device})")
        self._load_model(checkpoint_path)
        print("[YOLO] Loading person detector...")
        self.detector = YOLO("yolov8n.pt")  # fast + good enough

    def _load_model(self, checkpoint_path: str):
        """Load SAM2 image predictor from checkpoint."""
        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError:
            sys.exit(
                "[ERROR] SAM2 not installed.\n"
                "  pip install git+https://github.com/facebookresearch/sam2.git"
            )

        # Infer config name from checkpoint filename
        ckpt_name = Path(checkpoint_path).stem  # e.g. sam2_hiera_large
        config_map = {
            "sam2_hiera_tiny":      "sam2_hiera_t.yaml",
            "sam2_hiera_small":     "sam2_hiera_s.yaml",
            "sam2_hiera_base_plus": "sam2_hiera_b+.yaml",
            "sam2_hiera_large":     "sam2_hiera_l.yaml",
        }
        config = config_map.get(ckpt_name)
        if config is None:
            # Fallback: try large config
            print(f"[SAM2] Unknown checkpoint name '{ckpt_name}', defaulting to large config.")
            config = "sam2_hiera_l.yaml"

        sam2_model = build_sam2(config, checkpoint_path, device=self.device)
        self.predictor = SAM2ImagePredictor(sam2_model)

    def detect_person_bbox(self, frame_bgr):
        results = self.detector(frame_bgr, verbose=False)[0]

        persons = []
        for box, cls, conf in zip(results.boxes.xyxy, results.boxes.cls, results.boxes.conf):
            if int(cls) == 0 and conf > 0.5:
                box = box.cpu().numpy()
                x1, y1, x2, y2 = box

                area = (x2 - x1) * (y2 - y1)
                persons.append((box, area))

        return persons
    
    def segment_person(self, frame_bgr, border_kernel_size=10):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w = frame_bgr.shape[:2]

        self.predictor.set_image(frame_rgb)

        # ── STEP 1: Detect persons ─────────────────────
        persons = self.detect_person_bbox(frame_bgr)

        if len(persons) == 0:
            print("[WARN] No person detected → fallback")
            persons = [(np.array([w*0.3, h*0.1, w*0.7, h*0.9]), 0)]

        # ✅ sort by area (largest = closest)
        persons = sorted(persons, key=lambda x: x[1], reverse=True)

        # ✅ take top 2
        top_persons = persons[:2]

        combined_mask = np.zeros((h, w), dtype=np.uint8)

        for box, _ in top_persons:
            # optional padding
            x1, y1, x2, y2 = box
            pad = 20
            box = np.array([
                max(0, x1 - pad),
                max(0, y1 - pad),
                min(w, x2 + pad),
                min(h, y2 + pad)
            ])

            masks, scores, _ = self.predictor.predict(
                box=box.reshape(1, 4),
                multimask_output=False
            )

            mask = masks[0].astype(np.uint8)

            # ✅ merge masks
            combined_mask = np.maximum(combined_mask, mask)
        kernel = np.ones((5, 5), np.uint8)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel, iterations=1)

        mask = combined_mask.astype(bool)
        dilated = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)
        border_mask = (dilated - mask.astype(np.uint8)).astype(bool)
    # ── Helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _build_center_weighted_grid(h: int, w: int):
        """
        Creates a grid of foreground (+1) prompts biased toward the center,
        where a person is most likely to stand.
        """
        pts, labels = [], []
        # Center column band (3x5 grid)
        for ry in [0.25, 0.35, 0.50, 0.65, 0.80]:
            for rx in [0.35, 0.50, 0.65]:
                pts.append([int(rx * w), int(ry * h)])
                labels.append(1)
        return np.array(pts, dtype=np.float32), np.array(labels, dtype=np.int32)

    @staticmethod
    def _clean_mask(mask: np.ndarray) -> np.ndarray:
        """
        Removes small disconnected blobs (< 1% of frame area).
        Keeps only the largest connected component.
        """
        uint_mask = mask.astype(np.uint8) * 255
        num_labels, label_map, stats, _ = cv2.connectedComponentsWithStats(uint_mask)

        if num_labels <= 1:
            return mask  # nothing or background only

        # Component 0 is background; find largest foreground component
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest = int(np.argmax(areas)) + 1
        clean = (label_map == largest)
        return clean


# ══════════════════════════════════════════════
# CORE UTILITIES
# ══════════════════════════════════════════════

def zoom_effect(image: np.ndarray, zoom_ratio: float) -> np.ndarray:
    h, w = image.shape[:2]
    new_h, new_w = int(h * zoom_ratio), int(w * zoom_ratio)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    start_y = (new_h - h) // 2
    start_x = (new_w - w) // 2
    return resized[start_y: start_y + h, start_x: start_x + w]


def composite_frame(
    frame: np.ndarray,
    bg_frame: np.ndarray,
    mask: np.ndarray,
    border_mask: np.ndarray,
    reveal_fraction: float = 1.0,
) -> np.ndarray:
    """
    3-layer composite:
        Layer 1 (back) : BG image, visible only in curtain-open band
        Layer 2 (mid)  : solid black, fills curtain-closed area
        Layer 3 (top)  : subject + white border, always fully visible
    """
    h, w = frame.shape[:2]

    if bg_frame.shape[:2] != (h, w):
        bg_frame = cv2.resize(bg_frame, (w, h))

    # Curtain: top half slides up, bottom half slides down
    half_h        = h / 2.0
    revealed_rows = int(half_h * reveal_fraction)
    curtain_open  = np.zeros((h, w), dtype=bool)
    if revealed_rows > 0:
        top_start = max(0, int(half_h) - revealed_rows)
        bot_end   = min(h, int(half_h) + revealed_rows)
        curtain_open[top_start:bot_end, :] = True

    curtain3 = curtain_open[..., None]
    behind   = np.where(curtain3, bg_frame, np.zeros_like(bg_frame)).astype(np.uint8)

    m3 = mask[..., None]
    b3 = border_mask[..., None]

    fg        = np.where(m3,          frame,           0).astype(np.uint8)
    border_px = np.where(b3,          [255, 255, 255], 0).astype(np.uint8)
    bg_vis    = np.where(~m3 & ~b3,   behind,          0).astype(np.uint8)

    return (fg + border_px + bg_vis).clip(0, 255).astype(np.uint8)


def apply_shake(
    frame: np.ndarray,
    t: float,
    intensity: float = 8.0,
    freq: float = 6.0,
) -> np.ndarray:
    h, w = frame.shape[:2]
    dx   = int(intensity * np.sin(2 * np.pi * freq * t)) + np.random.randint(-2, 3)
    dy   = int(intensity * np.cos(2 * np.pi * freq * t)) + np.random.randint(-2, 3)
    M    = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REFLECT)


# ══════════════════════════════════════════════
# CURTAIN REVEAL
# ══════════════════════════════════════════════

class CurtainReveal:
    def __init__(self, effect_start: float, curtain_duration: float):
        self.start    = effect_start
        self.end      = effect_start + curtain_duration
        self.duration = curtain_duration

    def fraction(self, t: float) -> float:
        if t < self.start:
            return 0.0
        if t >= self.end:
            return 1.0
        return (t - self.start) / self.duration


# ══════════════════════════════════════════════
# BACKGROUND LOADER
# ══════════════════════════════════════════════

class BackgroundManager:
    def __init__(
        self,
        image_paths: list,
        frame_size: tuple,
        effect_start: float,
        interval: float = 0.5,
        ken_burns: bool = True,
        ken_burns_max_zoom: float = 1.08,
        grayscale_from_index: int = 2,
    ):
        self.w, self.h       = frame_size
        self.effect_start    = effect_start
        self.interval        = interval
        self.ken_burns       = ken_burns
        self.max_zoom        = ken_burns_max_zoom
        self.grayscale_idx   = grayscale_from_index
        self.images          = []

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

    def get_frame(self, t: float) -> np.ndarray:
        elapsed    = max(0.0, t - self.effect_start)
        idx        = int(elapsed / self.interval) % len(self.images)
        img        = self.images[idx].copy()

        if self.ken_burns:
            slot_t     = (elapsed % self.interval) / self.interval
            zoom_ratio = 1.0 + (self.max_zoom - 1.0) * slot_t
            img        = zoom_effect(img, zoom_ratio)

        return img


# ══════════════════════════════════════════════
# MAIN PROCESSOR
# ══════════════════════════════════════════════

def build_processor(
    freeze_start: float,
    bg_manager: BackgroundManager,
    curtain: CurtainReveal,
    segmenter: SAM2PersonSegmenter,
    border_kernel: int,
):
    """
    Returns the MoviePy fl() callable.

    Key difference from MediaPipe version:
        - SAM2 runs ONCE on the frozen frame (huge quality + speed win).
        - The mask is cached and reused for every frame after freeze_start.
        - No per-frame re-segmentation = zero flicker.
    """
    _cache: dict = {}

    def process_frame(get_frame, t: float) -> np.ndarray:
        frame = get_frame(t)

        if t < freeze_start:
            return frame  # Phase 1: raw passthrough

        # Phase 2+: compute mask once, reuse forever
        if "mask" not in _cache:
            print("\n[SAM2] Running segmentation on frozen frame (once only)...")
            mask, border_mask = segmenter.segment_person(frame, border_kernel)
            _cache["mask"]        = mask
            _cache["border_mask"] = border_mask
            coverage = mask.sum() / mask.size * 100
            print(f"[SAM2] Mask coverage: {coverage:.1f}% of frame")

        mask        = _cache["mask"]
        border_mask = _cache["border_mask"]

        bg_frame = bg_manager.get_frame(t)
        reveal   = curtain.fraction(t)

        output = composite_frame(frame, bg_frame, mask, border_mask, reveal)
        output = apply_shake(output, t - freeze_start, intensity=8, freq=6)

        return output

    return process_frame


# ══════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Background Replacement (SAM2) — freeze + curtain + audio-driven duration",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input",        required=True,  help="Input video file")
    p.add_argument("--audio",        required=True,  help="External audio file (drives output duration)")
    p.add_argument("--output",       default="output.mp4")
    p.add_argument("--images",       nargs="+", required=True, help="Background images to cycle")
    p.add_argument("--checkpoint",   required=True,
                   help="Path to SAM2 checkpoint .pt file (e.g. checkpoints/sam2_hiera_large.pt)")
    p.add_argument("--start",        type=float, default=5.0,
                   help="Timestamp (s) at which video freezes")
    p.add_argument("--curtain-dur",  type=float, default=6.0,
                   help="Seconds for curtain to fully open")
    p.add_argument("--interval",     type=float, default=0.5,
                   help="Seconds each background image is displayed")
    p.add_argument("--border",       type=int,   default=10,
                   help="White border kernel size (px)")
    p.add_argument("--fps",          type=int,   default=24)
    p.add_argument("--device",       default="auto",
                   help="'cuda', 'cpu', or 'auto'")
    p.add_argument("--ken-burns",    action="store_true", default=True)
    p.add_argument("--no-ken-burns", dest="ken_burns", action="store_false")
    p.add_argument("--max-zoom",     type=float, default=1.08)
    p.add_argument("--grayscale-from", type=int, default=2)
    return p.parse_args()


def main():
    args = parse_args()

    # ── Validate ──────────────────────────────────────────────────────────
    for label, path in [
        ("Input video",  args.input),
        ("Audio file",   args.audio),
        ("SAM2 checkpoint", args.checkpoint),
    ]:
        if not Path(path).exists():
            sys.exit(f"[ERROR] {label} not found: {path}")

    missing = [p for p in args.images if not Path(p).exists()]
    if missing:
        sys.exit(f"[ERROR] Background image(s) not found: {', '.join(missing)}")

    # ── Load assets ────────────────────────────────────────────────────────
    print(f"[INFO] Loading video  : {args.input}")
    video = VideoFileClip(args.input)
    print(f"       Duration={video.duration:.2f}s  Size={video.w}×{video.h}  FPS={video.fps:.1f}")

    print(f"[INFO] Loading audio  : {args.audio}")
    audio_clip     = AudioFileClip(args.audio)
    audio_duration = audio_clip.duration
    print(f"       Audio duration = {audio_duration:.2f}s")

    # ── Freeze video ───────────────────────────────────────────────────────
    freeze_t = min(args.start, video.duration - 1 / video.fps)
    print(f"[INFO] Freezing video at t={freeze_t:.2f}s")

    frozen_video = (
        video
        .fx(vfx.freeze, t=freeze_t, freeze_duration=max(0, audio_duration - freeze_t))
        .subclip(0, audio_duration)
    )

    # ── Build SAM2 segmenter (runs on freeze frame only) ──────────────────
    segmenter = SAM2PersonSegmenter(
        checkpoint_path = args.checkpoint,
        device          = args.device,
    )

    # ── Build effect objects ───────────────────────────────────────────────
    curtain = CurtainReveal(
        effect_start     = args.start,
        curtain_duration = args.curtain_dur,
    )
    print(f"[INFO] Curtain: opens {args.start}s → {curtain.end:.2f}s")

    bg_manager = BackgroundManager(
        image_paths          = args.images,
        frame_size           = (video.w, video.h),
        effect_start         = args.start,
        interval             = args.interval,
        ken_burns            = args.ken_burns,
        ken_burns_max_zoom   = args.max_zoom,
        grayscale_from_index = args.grayscale_from,
    )

    # ── Apply per-frame compositing ────────────────────────────────────────
    print("[INFO] Building compositing pipeline...")
    processor   = build_processor(args.start, bg_manager, curtain, segmenter, args.border)
    final_video = frozen_video.fl(processor)

    # ── Attach audio ───────────────────────────────────────────────────────
    final_video = final_video.set_audio(audio_clip)

    # ── Render ────────────────────────────────────────────────────────────
    print(f"[INFO] Rendering → {args.output}  (fps={args.fps}, duration={audio_duration:.2f}s)")
    final_video.write_videofile(
        args.output,
        fps     = args.fps,
        codec   = "libx264",
        audio   = True,
        threads = 4,
        logger  = "bar",
    )
    print(f"[SUCCESS] Saved to: {args.output}")


if __name__ == "__main__":
    main()