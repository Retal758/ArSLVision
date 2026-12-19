"""Assignment 1 classifiers of the four members (retrained on the shared ArSL21L split).

Every member's feature extraction is copied from her retraining notebook (A1_retrain_<member>.ipynb),
with the same image size and the same parameters, so the saved scalers and classifiers get the same inputs as
during training. Each member has 6 classical pipelines (2 features x KNN / SVM / ANN) and 2 CNNs."""
import numpy as np, cv2, joblib
from skimage.feature import local_binary_pattern, hog
from skimage.color import rgb2gray
from sklearn.svm import SVC

CLFS = ["KNN", "SVM", "ANN"]


def class_scores(clf, X, nc):
    """(n, nc) scores that sum to 1 (softmax of the SVM decision function, as during training)."""
    if isinstance(clf, SVC):
        d = clf.decision_function(X)
        e = np.exp(d - d.max(1, keepdims=True)); s = e / e.sum(1, keepdims=True)
    else:
        s = clf.predict_proba(X)
    out = np.zeros((len(X), nc), np.float32)
    out[:, clf.classes_] = s
    return out


def _bovw_hist(des, vocab, k):
    h = np.zeros((1, k), np.float32)
    if len(des):
        h[0] = np.bincount(vocab.predict(des.astype(np.float32)), minlength=k)
        h[0] /= h[0].sum()
    return h


# ---------------- Saudah: LBP (2 scales, 4x4 grid) and ORB + BoVW (K = 200), 128 x 128 ----------------
class SaudahFeatures:
    IMG, CNN_IN = 128, "rgb128"
    LBP_SETTINGS, GRID, K = [(8, 1), (16, 2)], 4, 200

    def __init__(self, vocab):
        self.vocab = vocab
        self.orb = cv2.ORB_create(nfeatures=500, scaleFactor=1.2, nlevels=8, edgeThreshold=15, patchSize=15,
                                  fastThreshold=10)

    def lbp(self, gray):
        feats, (h, w) = [], gray.shape
        ch, cw = h // self.GRID, w // self.GRID
        for P, R in self.LBP_SETTINGS:
            L = local_binary_pattern(gray, P, R, method="uniform")
            for i in range(self.GRID):
                for j in range(self.GRID):
                    hist, _ = np.histogram(L[i*ch:(i+1)*ch, j*cw:(j+1)*cw], bins=P + 2, range=(0, P + 2))
                    feats.append(hist / (hist.sum() + 1e-7))
        return np.concatenate(feats).astype(np.float32)[None]

    def __call__(self, img_rgb):
        im = cv2.resize(img_rgb, (self.IMG, self.IMG), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        _, des = self.orb.detectAndCompute(gray, None)
        des = des if des is not None else np.zeros((0, 32), np.uint8)
        feats = {"LBP": self.lbp(gray), "ORB-BoVW": _bovw_hist(des, self.vocab, self.K)}
        return feats, im[None]                                   # CNN input: 128 x 128 RGB uint8


# ---------------- Nawal: HOG (12 orientations, 16x16 cells) and SIFT keypoints + BoVW (K = 64), 64 x 64 grey ----
class NawalFeatures:
    IMG, K = 64, 64
    HOG_PARAMS = dict(orientations=12, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm="L2-Hys")

    def __init__(self, vocab):
        self.vocab = vocab
        self.sift = cv2.SIFT_create()

    def __call__(self, img_rgb):
        im = cv2.resize(img_rgb, (self.IMG, self.IMG), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        _, des = self.sift.detectAndCompute(gray, None)
        des = des if des is not None else np.zeros((0, 128), np.float32)
        feats = {"HOG": hog(gray, feature_vector=True, **self.HOG_PARAMS).astype(np.float32)[None],
                 "SIFT-BoVW": _bovw_hist(des, self.vocab, self.K)}
        return feats, gray[None, :, :, None]                    # CNN input: 64 x 64 x 1 grey uint8


# ---------------- Retal: HOG (9 orientations, 8x8 cells) and dense RootSIFT + spatial BoVW (128 words), 64 x 64 ----
class RetalFeatures:
    IMG = 64
    HOG_PARAMS = dict(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2-Hys")
    SIFT_UP, KP_SIZE, N_WORDS = 128, 20, 128

    def __init__(self, vocab):
        self.vocab = vocab
        self.sift = cv2.SIFT_create()
        self.grid = np.arange(8, self.SIFT_UP, 16)
        r, c = np.divmod(np.arange(len(self.grid) ** 2), len(self.grid))
        self.quadrant = (r >= len(self.grid) // 2) * 2 + (c >= len(self.grid) // 2)

    def dense_sift(self, gray):
        g = cv2.resize(gray, (self.SIFT_UP, self.SIFT_UP), interpolation=cv2.INTER_CUBIC)
        kps = [cv2.KeyPoint(float(x), float(y), self.KP_SIZE) for y in self.grid for x in self.grid]
        _, d = self.sift.compute(g, kps)
        d = d / (d.sum(axis=1, keepdims=True) + 1e-7)
        return np.sqrt(d).astype(np.float32)

    def encode(self, desc):
        words = self.vocab.predict(desc)
        parts = [np.bincount(words, minlength=self.N_WORDS)]
        parts += [np.bincount(words[self.quadrant == q], minlength=self.N_WORDS) for q in range(4)]
        parts = [p / max(p.sum(), 1) for p in parts]
        return np.sqrt(np.concatenate(parts)).astype(np.float32)[None]

    def __call__(self, img_rgb):
        im = cv2.resize(img_rgb, (self.IMG, self.IMG), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        feats = {"HOG": hog(rgb2gray(im), **self.HOG_PARAMS).astype(np.float32)[None],
                 "SIFT-BoVW": self.encode(self.dense_sift(gray))}
        return feats, im[None]                                   # CNN input: 64 x 64 RGB uint8


# ---------------- Jana: LBP (P=8, R=1, 4x4 grid) and Gabor (12 filters), 128 x 128 grey; CNN 64 x 64 RGB ----------
class JanaFeatures:
    IMG, IMG_CNN = 128, 64

    def __init__(self, vocab=None):
        thetas, freqs = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], [0.1, 0.2, 0.3]
        self.kernels = [cv2.getGaborKernel((21, 21), sigma=4.0, theta=t, lambd=1 / f, gamma=0.5, psi=0,
                                           ktype=cv2.CV_32F) for t in thetas for f in freqs]

    def lbp(self, gray):
        L = local_binary_pattern(gray, 8, 1, method="uniform")
        h, w = gray.shape; ch, cw = h // 4, w // 4; feats = []
        for i in range(4):
            for j in range(4):
                hist, _ = np.histogram(L[i*ch:(i+1)*ch, j*cw:(j+1)*cw].ravel(), bins=np.arange(0, 11), range=(0, 10))
                hist = hist.astype(np.float32); feats.append(hist / (hist.sum() + 1e-7))
        return np.concatenate(feats).astype(np.float32)[None]

    def gabor(self, gray):
        img = gray.astype(np.float32) / 255.0; feats = []
        for k in self.kernels:
            r = cv2.filter2D(img, cv2.CV_32F, k); feats += [r.mean(), r.std()]
        return np.array(feats, np.float32)[None]

    def __call__(self, img_rgb):
        im = cv2.resize(img_rgb, (self.IMG, self.IMG), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        im_cnn = cv2.resize(im, (self.IMG_CNN, self.IMG_CNN), interpolation=cv2.INTER_AREA)
        return {"LBP": self.lbp(gray), "Gabor": self.gabor(gray)}, im_cnn[None]


FEATURES = {"Saudah": SaudahFeatures, "Nawal": NawalFeatures, "Retal": RetalFeatures, "Jana": JanaFeatures}
VOCAB_FILE = {"Saudah": "Saudah_ORB_BoVW_vocab.joblib", "Nawal": "Nawal_SIFT_BoVW_vocab.joblib",
              "Retal": "Retal_SIFT_BoVW_vocab.joblib", "Jana": None}


class A1Member:
    """The 8 Assignment 1 models of one member, loaded once."""

    def __init__(self, member, cfg, paths, nc):
        from tensorflow import keras
        d = f"{cfg['a1_dir']}/{member}"
        vf = VOCAB_FILE[member]
        self.member, self.nc = member, nc
        self.extract = FEATURES[member](joblib.load(paths(f"{d}/{vf}")) if vf else None)
        self.features = cfg["a1_features"][member]
        self.scalers = {f: joblib.load(paths(f"{d}/{member}_{f}_scaler.joblib")) for f in self.features}
        self.clfs = {f"{f} + {c}": joblib.load(paths(f"{d}/{member}_{f}_{c}.joblib")) for f in self.features for c in CLFS}
        self.cnns = {"CNN (no Dropout)": keras.models.load_model(paths(f"{d}/{member}_A1_CNN_No_Dropout.keras")),
                     "CNN (Dropout)": keras.models.load_model(paths(f"{d}/{member}_A1_CNN_Dropout.keras"))}

    def predict(self, img_rgb, timer=None):
        """Returns {model name: probability vector (nc,)}."""
        import time
        out, ms = {}, {}
        t0 = time.perf_counter()
        feats, cnn_in = self.extract(img_rgb)
        t_feat = 1000 * (time.perf_counter() - t0)
        for name, clf in self.clfs.items():
            f = name.split(" + ")[0]
            t0 = time.perf_counter()
            out[name] = class_scores(clf, self.scalers[f].transform(feats[f]), self.nc)[0]
            ms[name] = 1000 * (time.perf_counter() - t0) + t_feat / 3
        for name, m in self.cnns.items():
            t0 = time.perf_counter()
            out[name] = m.predict(cnn_in, verbose=0)[0].astype(np.float32)
            ms[name] = 1000 * (time.perf_counter() - t0)
        return out, ms
