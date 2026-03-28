# 🎬 Bairan Edit (SAM2 Edition)

Recreate cinematic “Viral Instagram Bairan Edit” effects using **SAM2 (Segment Anything Model 2)**, layered compositing, and Python.

> No After Effects. No plugins. Just AI + Computer Vision.

---

## 🚀 Demo

🎥 *Add your output video / GIF here*

```

![demo](assets/demo.gif)

```

---

## 🧠 Concept

This project replicates a popular cinematic effect:

### 🎞 Timeline
- **0s → start**: Normal video playback  
- **start → end**:
  - Video freezes  
  - Background images **cycle + expand from center**
  - Subject remains static with a clean border  

---

## 🧩 Layered Composition

Each frame is built using 3 layers:

```

Top Layer     → Subject (SAM2 mask + white border)
Middle Layer  → Cycling background images (center-grow reveal)
Bottom Layer  → Frozen background frame

````

---

## ⚙️ Features

- ✅ **SAM2-based segmentation** (accurate + no flicker)
- ✅ **YOLOv8-assisted person detection**
- ✅ **Freeze-frame effect**
- ✅ **Center-grow reveal animation**
- ✅ **Ken Burns zoom on backgrounds**
- ✅ **Camera shake for realism**
- ✅ **Audio-synced output duration**
- ✅ **Grayscale transition for cinematic feel**

---

## 🏗️ Tech Stack

- Python  
- OpenCV  
- MoviePy  
- PyTorch  
- SAM2 (Meta AI)  
- YOLOv8 (Ultralytics)

---

## 📦 Installation

### 1. Clone repo
```bash
git clone https://github.com/yourusername/background-replacement-sam2.git
cd background-replacement-sam2
````

---

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

### 3. Install PyTorch (GPU recommended)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

---

### 4. Install SAM2

```bash
pip install git+https://github.com/facebookresearch/sam2.git
```

---

### 5. Download checkpoint

```bash
mkdir -p checkpoints
wget -P checkpoints https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt
```

---

## ▶️ Usage

```bash
python background_replacement.py \
    --input input.mp4 \
    --audio music.mp3 \
    --output output.mp4 \
    --images img1.png img2.png img3.png \
    --checkpoint checkpoints/sam2_hiera_large.pt \
    --start 5.0 \
    --curtain-dur 6.0 \
    --interval 0.5 \
    --border 10 \
    --fps 24
```

---

## 🎛️ Parameters

| Argument        | Description                        |
| --------------- | ---------------------------------- |
| `--input`       | Input video                        |
| `--audio`       | External audio (controls duration) |
| `--images`      | Background images                  |
| `--checkpoint`  | SAM2 model checkpoint              |
| `--start`       | Freeze timestamp                   |
| `--curtain-dur` | Reveal duration                    |
| `--interval`    | Image switching speed              |
| `--border`      | Subject border thickness           |
| `--fps`         | Output FPS                         |

---

## 🧠 How It Works

### 1. Freeze Frame

* Extract frame at `--start`
* Freeze video using MoviePy

### 2. Segmentation

* YOLO detects person bounding box
* SAM2 generates precise mask
* Morphological ops clean edges

### 3. Background Animation

* Images cycle every `interval`
* Zoom (Ken Burns effect)
* Center-out reveal mask expands vertically

### 4. Final Composition

* Combine:

  * Static background
  * Animated background
  * Subject mask
  * Border

---

## ⚠️ Notes

* GPU recommended for SAM2
* High-resolution videos may be slow on CPU
* Ensure all images match aspect ratio for best results

---

## 💡 Future Improvements

* [ ] Real-time processing
* [ ] Multi-person support
* [ ] GUI / Web app
* [ ] AI-based background generation
* [ ] API deployment

---

## 🤝 Contributing

Feel free to fork, improve, and submit PRs 🚀

---

## 📬 Connect

If you found this useful or interesting, feel free to connect or share feedback!

---

## ⭐ Acknowledgements

* Meta AI — SAM2
* Ultralytics — YOLOv8
* OpenCV & MoviePy communities

