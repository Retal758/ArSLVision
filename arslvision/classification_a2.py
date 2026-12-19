"""Assignment 2 classifiers (transfer learning T2.1, fine-tuning T2.2, improved T3) of the four members.
The preprocessing of each member is the one used in her Assignment 2 notebook."""
import numpy as np, cv2

IMNET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMNET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def _saudah_t2_model(nc):
    """DenseNet121 + GAP + Dense(256) + Dense(nc), as in Part2-3_Saudah (T2.1 / T2.2); input already normalised."""
    from tensorflow import keras
    from tensorflow.keras import layers
    base = keras.applications.DenseNet121(include_top=False, weights=None, input_shape=(224, 224, 3))
    inp = keras.Input((224, 224, 3))
    x = base(inp, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    return keras.Model(inp, layers.Dense(nc, activation="softmax")(x))


def _jana_model(nc):
    import torch.nn as nn, torchvision
    m = torchvision.models.resnet50(weights=None)
    m.fc = nn.Sequential(nn.Linear(2048, 256), nn.ReLU(), nn.Dropout(0.0), nn.Linear(256, nc))
    return m


class A2Member:
    """Loads the member's three classifiers once; missing files are reported and skipped."""

    def __init__(self, member, cfg, paths, nc, device):
        from tensorflow import keras
        self.member, self.nc, self.device = member, nc, device
        self.backbone = cfg["a2_classifiers"][member]["backbone"]
        self.models, self.missing = {}, []
        for name, rel in cfg["a2_classifiers"][member]["models"].items():
            p = paths(rel, required=False)
            if p is None:
                self.missing.append(f"{name}: {rel}"); continue
            if member == "Jana":
                import torch
                m = _jana_model(nc)
                m.load_state_dict(torch.load(p, map_location="cpu", weights_only=False))
                self.models[name] = m.to(device).eval()
            elif p.endswith(".weights.h5"):
                m = _saudah_t2_model(nc); m.load_weights(p); self.models[name] = m
            else:
                self.models[name] = keras.models.load_model(p)

    def _input(self, name, img_rgb):
        if self.member == "Saudah":
            im = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32)
            if "T3" in name:                                   # improved model: rescaling + normalisation inside
                return im[None]
            return ((im / 255.0 - IMNET_MEAN) / IMNET_STD)[None]
        if self.member in ("Nawal", "Retal"):
            import tensorflow as tf
            im = tf.image.resize(img_rgb[None].astype(np.float32), (224, 224)).numpy()   # bilinear, as tf.data
            if self.member == "Nawal":
                return tf.keras.applications.mobilenet_v2.preprocess_input(im)      # [-1, 1]
            return im                                          # EfficientNet: 0-255, preprocessing inside
        # Jana: PIL bilinear 224, ImageNet normalisation (PyTorch)
        from PIL import Image
        im = np.asarray(Image.fromarray(img_rgb).resize((224, 224), Image.BILINEAR), np.float32) / 255.0
        return ((im - IMNET_MEAN) / IMNET_STD).transpose(2, 0, 1)[None]

    def predict(self, img_rgb):
        import time
        out, ms = {}, {}
        for name, m in self.models.items():
            t0 = time.perf_counter()
            x = self._input(name, img_rgb)
            if self.member == "Jana":
                import torch
                with torch.no_grad():
                    p = torch.softmax(m(torch.from_numpy(np.ascontiguousarray(x)).to(self.device)), 1)[0].cpu().numpy()
            else:
                p = m.predict(x, verbose=0)[0]
            out[f"{self.backbone} {name}"] = p.astype(np.float32)
            ms[f"{self.backbone} {name}"] = 1000 * (time.perf_counter() - t0)
        return out, ms
