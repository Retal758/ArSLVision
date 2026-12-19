"""Assignment 2 segmentation models of the four members (hand vs background), rebuilt as in their notebooks."""
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F

IMNET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMNET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def _load_sd(path):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    return sd.get("model_state_dict", sd.get("model", sd)) if isinstance(sd, dict) else sd


# U-Net with a MobileNetV2 encoder (Nawal)
def _cbr(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class _Up(nn.Module):
    def __init__(self, i, skip, o):
        super().__init__(); self.c = nn.Sequential(_cbr(i + skip, o), _cbr(o, o))

    def forward(self, x, s):
        return self.c(torch.cat([F.interpolate(x, size=s.shape[-2:], mode='bilinear', align_corners=False), s], 1))


class UNetMNV2(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import mobilenet_v2
        f = mobilenet_v2(weights=None).features
        self.s0, self.s1, self.s2, self.s3, self.s4 = f[0:2], f[2:4], f[4:7], f[7:14], f[14:19]
        self.u3, self.u2, self.u1, self.u0 = _Up(1280, 96, 256), _Up(256, 32, 128), _Up(128, 24, 64), _Up(64, 16, 32)
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        s0 = self.s0(x); s1 = self.s1(s0); s2 = self.s2(s1); s3 = self.s3(s2); s4 = self.s4(s3)
        d = self.u0(self.u1(self.u2(self.u3(s4, s3), s2), s1), s0)
        return F.interpolate(self.out(d), size=x.shape[-2:], mode='bilinear', align_corners=False)


# name: (input size, ImageNet normalisation)
SPEC = {"SegFormer-B0": (256, False), "U-Net": (256, True), "DeepLabV3+": (416, True), "FCN": (320, True)}


def build_segmenter(name, path):
    if name == "SegFormer-B0":                           # Saudah (retrained, pixels in [0, 1], 2 classes)
        from transformers import SegformerForSemanticSegmentation
        m = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b0-finetuned-ade-512-512", num_labels=2,
                                                             ignore_mismatched_sizes=True)
    elif name == "U-Net":
        m = UNetMNV2()
    elif name == "DeepLabV3+":                           # Retal
        import segmentation_models_pytorch as smp
        m = smp.DeepLabV3Plus(encoder_name='resnet50', encoder_weights=None, in_channels=3, classes=1)
    elif name == "FCN":                                  # Jana
        from torchvision.models.segmentation import fcn_resnet50
        m = fcn_resnet50(weights=None, weights_backbone=None, aux_loss=False, num_classes=1)
    m.load_state_dict(_load_sd(path))
    return m.eval()


@torch.no_grad()
def segment(name, model, img_rgb, device):
    """Hand probability map (H, W) float32 in [0, 1] at the original image size."""
    S, norm = SPEC[name]
    x = cv2.resize(img_rgb, (S, S), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    if norm: x = (x - IMNET_MEAN) / IMNET_STD
    x = torch.from_numpy(x.transpose(2, 0, 1)[None].copy()).to(device)
    if name == "SegFormer-B0":
        p = F.interpolate(model(pixel_values=x).logits, size=(S, S), mode="bilinear", align_corners=False).softmax(1)[:, 1]
    elif name == "FCN":
        p = torch.sigmoid(model(x)["out"])[:, 0]
    else:
        p = torch.sigmoid(model(x))[:, 0]
    p = p[0].float().cpu().numpy()
    return p   # S x S, over the whole image
