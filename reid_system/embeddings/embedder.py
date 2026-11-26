"""
embeddings/embedder.py
-----------------------
Turns a cropped object/person image into a fixed-length vector so two
crops can be compared by cosine similarity ("do these two crops show the
same object/person?"). This is the core of re-identification: detection
tells you *where* something is in one frame, embeddings let you tell
*whether it's the same one* across frames/cameras where boxes can't be
directly compared.

Three implementations behind one interface (`Embedder.embed(crop) -> np.ndarray`):

  1. DINOv2Embedder  -- facebookresearch/dinov2 via torch.hub. Self-
                         supervised ViT features, very strong for re-id
                         style matching without any fine-tuning.
  2. CLIPEmbedder    -- OpenAI CLIP (via open_clip_torch). Joint
                         image/text embedding space; strong general
                         visual similarity.
  3. ClassicalEmbedder -- dependency-light fallback: a concatenated
                         HOG shape descriptor + HSV color histogram,
                         L2-normalized. Not a deep embedding, but a real,
                         legitimate hand-crafted feature vector that
                         supports the exact same cosine-similarity /
                         Recall@K / mAP pipeline. This is what actually
                         runs in this sandbox (no internet access to
                         download DINOv2/CLIP pretrained weights here).

Swapping which one is used is a one-line change (`get_embedder(...)`) --
nothing downstream (reid/evaluation) needs to know which backend produced
the vectors, as long as they're L2-normalized and same-length.
"""

import cv2
import numpy as np


class DINOv2Embedder:
    """Requires torch + internet access to download facebookresearch/dinov2 weights."""

    def __init__(self, model_name="dinov2_vits14", device="cpu"):
        import torch
        self.torch = torch
        self.device = device
        self.model = torch.hub.load("facebookresearch/dinov2", model_name).to(device).eval()
        self.dim = {"dinov2_vits14": 384, "dinov2_vitb14": 768,
                    "dinov2_vitl14": 1024, "dinov2_vitg14": 1536}[model_name]

    def embed(self, crop_bgr):
        return self.embed_batch([crop_bgr])[0]

    def embed_batch(self, crops_bgr):
        """Single forward pass for a whole batch -- much faster on CPU than
        calling embed() once per crop (fixed overhead amortized + vectorized
        tensor ops instead of Python-level looping)."""
        import torchvision.transforms as T
        tfm = T.Compose([
            T.ToPILImage(), T.Resize((224, 224)), T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        tensors = [tfm(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops_bgr]
        x = self.torch.stack(tensors).to(self.device)
        with self.torch.no_grad():
            feats = self.model(x).cpu().numpy()
        norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8
        return feats / norms

    @property
    def backend_name(self):
        return "DINOv2 (facebookresearch/dinov2, ViT-S/14)"


class CLIPEmbedder:
    """Requires open_clip_torch + internet access to download CLIP pretrained weights."""

    def __init__(self, model_name="ViT-B-32", pretrained="openai", device="cpu"):
        import open_clip
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=device
        )
        self.model.eval()
        self.device = device
        import torch
        self.torch = torch

    def embed(self, crop_bgr):
        return self.embed_batch([crop_bgr])[0]

    def embed_batch(self, crops_bgr):
        from PIL import Image
        tensors = [self.preprocess(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)))
                   for c in crops_bgr]
        x = self.torch.stack(tensors).to(self.device)
        with self.torch.no_grad():
            feats = self.model.encode_image(x).cpu().numpy()
        norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8
        return feats / norms

    @property
    def backend_name(self):
        return "CLIP (open_clip, ViT-B/32, openai weights)"


class ClassicalEmbedder:
    """
    Hand-crafted descriptor: HOG (shape/silhouette) + HSV color histogram
    (appearance), concatenated and L2-normalized. No pretrained weights
    needed -- runs anywhere OpenCV runs, which is what makes it the
    fallback that can actually execute (and be evaluated with real
    Recall@K / mAP numbers) in this sandbox.
    """

    def __init__(self, size=(128, 128)):
        self.size = size
        self.hog = cv2.HOGDescriptor(_winSize=size, _blockSize=(32, 32),
                                      _blockStride=(16, 16), _cellSize=(16, 16), _nbins=9)

    def embed(self, crop_bgr):
        if crop_bgr is None or crop_bgr.size == 0:
            return np.zeros(self._dim(), dtype=np.float32)
        resized = cv2.resize(crop_bgr, self.size)

        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        hog_feat = self.hog.compute(gray).flatten()

        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
        h_hist = cv2.calcHist([hsv], [0], None, [32], [0, 180]).flatten()
        s_hist = cv2.calcHist([hsv], [1], None, [32], [0, 256]).flatten()
        v_hist = cv2.calcHist([hsv], [2], None, [32], [0, 256]).flatten()
        color_feat = np.concatenate([h_hist, s_hist, v_hist])
        color_feat = color_feat / (color_feat.sum() + 1e-8)

        feat = np.concatenate([hog_feat, color_feat]).astype(np.float32)
        return feat / (np.linalg.norm(feat) + 1e-8)

    def embed_batch(self, crops_bgr):
        return np.array([self.embed(c) for c in crops_bgr])

    def _dim(self):
        return len(self.hog.compute(np.zeros((*self.size[::-1], 1), dtype=np.uint8)).flatten()) + 96

    @property
    def backend_name(self):
        return "Classical descriptor fallback (HOG shape + HSV color histogram)"


def get_embedder(prefer="auto", backend="dinov2"):
    """
    prefer: "auto" tries the requested deep backend then falls back;
            "classical" forces the dependency-light fallback;
            "dinov2" / "clip" force that deep backend (raises if unavailable).
    """
    if prefer == "classical":
        return ClassicalEmbedder()
    if prefer in ("dinov2", "clip"):
        backend = prefer
    try:
        if backend == "clip":
            return CLIPEmbedder()
        return DINOv2Embedder()
    except Exception as e:
        print(f"[embedder] {backend} unavailable ({e}); using classical fallback.")
        return ClassicalEmbedder()
