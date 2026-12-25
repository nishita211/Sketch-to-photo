# Sketch-to-Photo

Two Google Colab notebooks exploring forensic sketch-to-photo workflows:

1. **Any Sketch → Realistic Human Photo Generator** — generate realistic portrait photographs from *any* uploaded sketch, drawing, or photo (no dataset required).
2. **Sketch-to-Photo Face Search Engine** — rank database photos by cosine similarity using fine-tuned FaceNet embeddings on the 188 CUHK student pairs from CUFS.

---

## Notebooks

| Notebook | Purpose | Colab Runtime | Open in Colab |
| --- | --- | --- | --- |
| [`sketch_to_photo_generator.ipynb`](sketch_to_photo_generator.ipynb) | Generate realistic human faces from any uploaded sketch or photo using **Realistic Vision V5.1 + ControlNet (Lineart)** + Gradio | **T4 GPU** (required) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nishita211/Sketch-to-photo/blob/main/sketch_to_photo_generator.ipynb) |
| [`sketch_to_photo_face_search.ipynb`](sketch_to_photo_face_search.ipynb) | Search & rank CUHK photos from a sketch using **PyTorch + `facenet-pytorch` (triplet loss)** + Gradio | T4 GPU (recommended) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nishita211/Sketch-to-photo/blob/main/sketch_to_photo_face_search.ipynb) |

---

## 1. Realistic Photo Generator (`sketch_to_photo_generator.ipynb`)
- **Models:** `SG161222/Realistic_Vision_V5.1_noVAE`, `stabilityai/sd-vae-ft-mse`, and `lllyasviel/control_v11p_sd15_lineart` (`UniPCMultistepScheduler`).
- **Auto preprocessing:** handles pencil sketches (paper-noise cleanup + contrast boost + invert), white-on-black lineart, and photos/heavily shaded drawings (Canny edges), while preserving aspect ratio and phone EXIF orientation.
- **Interactive Gradio app:** upload any image, edit the prompt (age, gender, hair, expression), tune sketch strength, generate 1–4 portrait candidates, and inspect the ControlNet line-map preview.

> **Disclaimer:** Generated faces are AI-imagined realistic likenesses guided by the uploaded sketch or photo. They are **not** guaranteed photographs of a real person.

### Quick start
1. Click the **Open in Colab** badge above.
2. Go to **Runtime → Change runtime type → T4 GPU**.
3. Run all cells top-to-bottom and open the Gradio link.

---

## 2. Face Search Engine (`sketch_to_photo_face_search.ipynb`)
- **Dataset:** 188 CUHK student photo–sketch pairs from the [CUHK Face Sketch Database (CUFS)](https://www.kaggle.com/datasets/arbazkhan971/cuhk-face-sketch-database-cufs) (not included in this repository).
- **Pipeline:** Prepare (`MTCNN` alignment + safe fallback, strict 150/38 identity split) → Baseline (pretrained VGGFace2 FaceNet) → Train (frozen backbone, flip/rotation augmentation, batch semi-hard triplet loss) → Search (cosine similarity) → Evaluate (Top-1, Top-5, MRR on Test-38 & All-188 galleries) → Gradio demo.
