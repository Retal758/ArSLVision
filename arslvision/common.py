"""Shared helpers: configuration, paths, class names, image checks and timing."""
import os, time, contextlib
import numpy as np, cv2, yaml

ARABIC = {"aleff": "ا", "bb": "ب", "ta": "ت", "thaa": "ث", "jeem": "ج", "haa": "ح", "khaa": "خ", "dal": "د",
          "thal": "ذ", "ra": "ر", "zay": "ز", "seen": "س", "sheen": "ش", "saad": "ص", "dhad": "ض", "taa": "ط",
          "dha": "ظ", "ain": "ع", "ghain": "غ", "fa": "ف", "gaaf": "ق", "kaaf": "ك", "laam": "ل", "meem": "م",
          "nun": "ن", "ha": "ه", "waw": "و", "ya": "ي", "toot": "ة", "al": "ال", "la": "لا", "yaa": "ى"}


def load_config(path=None):
    path = path or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.yaml")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if os.environ.get("ARSL_ROOT"):            # e.g. the weights folder downloaded on Hugging Face Spaces
        cfg["project_root"] = os.environ["ARSL_ROOT"]
    if os.environ.get("ARSL_DEVICE"):
        cfg["device"] = os.environ["ARSL_DEVICE"]
    return cfg


class Paths:
    """Resolves paths relative to the project root. Google Drive names may carry extra spaces
    (e.g. ' mobilenet_ft.keras'), so a file is also found when its name matches after strip()."""

    def __init__(self, root):
        self.root = root

    def __call__(self, rel, required=True):
        p = os.path.join(self.root, rel)
        if os.path.exists(p):
            return p
        folder, name = os.path.split(p)
        if os.path.isdir(folder):
            for f in os.listdir(folder):
                if f.strip() == name.strip():
                    return os.path.join(folder, f)
        if required:
            raise FileNotFoundError(p)
        return None


def class_names(cfg, paths):
    names = yaml.safe_load(open(paths(cfg["class_names_yaml"])))["names"]
    return [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)


def label(name):
    """'dal' -> 'د (dal)'"""
    return f"{ARABIC.get(name, '?')} ({name})"


def check_image(path, cfg):
    """Validates an uploaded file (extension, size, readable image). Returns an RGB uint8 array."""
    if path is None:
        raise ValueError("Please upload an image first.")
    ext = os.path.splitext(path)[1].lower()
    if ext not in cfg["allowed_extensions"]:
        raise ValueError(f"Unsupported file type '{ext}'. Allowed: {', '.join(cfg['allowed_extensions'])}.")
    size_mb = os.path.getsize(path) / 1e6
    if size_mb > cfg["max_upload_mb"]:
        raise ValueError(f"The file is {size_mb:.1f} MB; the limit is {cfg['max_upload_mb']} MB.")
    img = cv2.imread(path)
    if img is None:
        raise ValueError("The file could not be read as an image.")
    if min(img.shape[:2]) < 32:
        raise ValueError("The image is too small (minimum 32 x 32 pixels).")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def crop_warp(img, box, size):
    """Cuts the normalised box (x1, y1, x2, y2) out of img and resizes it to size x size (same as Stages 1-3)."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    sx, sy = size / max(x2 - x1, 1e-3), size / max(y2 - y1, 1e-3)
    M = np.float32([[sx, 0, -x1 * sx], [0, sy, -y1 * sy]])
    return cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class Timer:
    """Collects the inference time (ms) of every step."""

    def __init__(self):
        self.ms = {}

    @contextlib.contextmanager
    def __call__(self, name):
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except ImportError:
            pass
        t0 = time.perf_counter()
        yield
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except ImportError:
            pass
        self.ms[name] = self.ms.get(name, 0.0) + 1000 * (time.perf_counter() - t0)


def top(probs, names, k=1):
    order = np.argsort(-probs)[:k]
    return [(names[i], float(probs[i])) for i in order]
