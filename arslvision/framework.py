"""Main contribution (Option 2): the ArSLVision multi-model framework.

Stage 1  detector ensemble: the 4 detectors -> Weighted Boxes Fusion -> hand box -> square crop (+25%)
Stage 2  hand isolation: average of the 4 segmentation masks inside the crop
Stage 3  branches: 4 detector class-score branches, the 4 members' classifiers retrained on the hand
         (each on the input chosen on validation: isolated hand or crop) and a feature-level fusion branch
         (backbone features of the 4 classifiers + HOG + LBP -> MLP)
Stage 4  score-level fusion of the 9 branches (the method chosen by validation CV: simple average)
"""
import json, numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
from skimage.feature import hog, local_binary_pattern
from .common import crop_warp
from .detection import wbf, crop_box, class_scores_around

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
BACKBONE = {"Saudah": "DenseNet121", "Nawal": "MobileNetV2", "Retal": "EfficientNetB0", "Jana": "ResNet50"}


# ---------------- Stage 3 classifier (same class as Stage3_Classifier_TEMPLATE) ----------------
class Net(nn.Module):
    def __init__(self, body, dim, nc):
        super().__init__()
        self.body, self.dim = body, dim
        self.head = nn.Sequential(nn.Linear(dim, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, nc))

    def features(self, x): return F.adaptive_avg_pool2d(self.body(x), 1).flatten(1)

    def forward(self, x): return self.head(self.features(x))


def build_stage3(arch, nc):
    import torchvision.models as TV
    if arch == "densenet121":
        body, dim = nn.Sequential(TV.densenet121(weights=None).features, nn.ReLU(inplace=True)), 1024
    elif arch == "mobilenet_v2":
        body, dim = TV.mobilenet_v2(weights=None).features, 1280
    elif arch == "efficientnet_b0":
        body, dim = TV.efficientnet_b0(weights=None).features, 1280
    elif arch == "resnet50":
        m = TV.resnet50(weights=None)
        body, dim = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4), 2048
    return Net(body, dim, nc)


class FeatureMLP(nn.Module):
    def __init__(self, d, nc):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(0.2), nn.Linear(d, 512), nn.ReLU(), nn.Dropout(0.5), nn.Linear(512, nc))

    def forward(self, x): return self.net(x)


# ---------------- handcrafted features of the hand (Stage 4 notebook) ----------------
def lbp_hist(g):
    out = []
    for P_, R_ in [(8, 1), (16, 2)]:
        L = local_binary_pattern(g, P_, R_, "uniform"); nb = P_ + 2
        for a in range(4):
            for b in range(4):
                cell = L[a * 32:(a + 1) * 32, b * 32:(b + 1) * 32]
                h_, _ = np.histogram(cell, bins=nb, range=(0, nb)); out.append(h_ / max(cell.size, 1))
    return np.concatenate(out)


def hand_features(gray_crop128):
    h_ = hog(cv2.resize(gray_crop128, (64, 64), interpolation=cv2.INTER_AREA), orientations=9, pixels_per_cell=(8, 8),
             cells_per_block=(2, 2), block_norm="L2-Hys")
    return np.concatenate([h_, lbp_hist(gray_crop128)]).astype(np.float32)


class Framework:
    def __init__(self, cfg, paths, nc, device, detectors, segmenters):
        fc = cfg["framework"]
        self.cfg, self.nc, self.device = fc, nc, device
        self.detectors, self.segmenters = detectors, segmenters              # shared with the detection/segmentation tasks
        s1 = np.load(paths(f"{fc['stage1_2_dir']}/stage1_wbf.npz"))
        self.det_names = [str(n) for n in s1["det_names"]]
        self.det_weights = s1["det_weights"].astype(np.float64)
        info = json.load(open(paths(f"{fc['stage4_dir']}/framework_config.json")))
        self.members = info["members_included"]
        self.input_choice = {m: v["chosen"] for m, v in info["classifier_input_choice"].items()}
        self.final_method = info.get("final_method", "Average")
        self.branches = info["full_branches"]
        # Stage 3 classifiers: both inputs of every member (masked features feed the feature-fusion branch)
        self.cls = {}
        for m in self.members:
            for v in ["masked", "crop"]:
                net = build_stage3(fc["stage3_arch"][m], nc)
                net.load_state_dict(torch.load(paths(f"{fc['stage3_dir']}/{m}/{m}_{v}_model.pt"), map_location="cpu"))
                self.cls[(m, v)] = net.to(device).eval()
        ff = torch.load(paths(f"{fc['stage4_dir']}/{fc['feature_fusion_file']}"), map_location="cpu", weights_only=False)
        self.ff = FeatureMLP(ff["dim"], nc); self.ff.load_state_dict(ff["state"]); self.ff.to(device).eval()
        self.ff_mu, self.ff_sd = np.asarray(ff["mu"], np.float32), np.asarray(ff["sd"], np.float32)

    def _tensor(self, rgb224, mask224=None):
        x = torch.from_numpy(rgb224).permute(2, 0, 1)[None].float() / 255
        if mask224 is not None: x = x * torch.from_numpy(mask224)[None, None].float()
        return ((x - IMNET_MEAN) / IMNET_STD).to(self.device)

    @torch.no_grad()
    def run(self, img_rgb, det_raw, seg_maps, timer):
        """det_raw: {detector: (boxes, classes, scores)} from the detection step (all boxes, score >= 0.01).
        seg_maps: {segmenter: probability map S x S of the whole image}. Returns a dictionary with every stage."""
        H, W = img_rgb.shape[:2]; fc = self.cfg; nc = self.nc
        with timer("framework: WBF + crop"):
            fused, conf = wbf([det_raw[n] for n in self.det_names], self.det_weights, fc["wbf"]["top_k"], fc["wbf"]["iou_thr"])
            cbox = crop_box(fused, W, H, fc["crop_margin"])
            P = {f"Det: {n}": class_scores_around(*det_raw[n], fused, nc) for n in self.det_names}
        with timer("framework: average mask"):
            ms = fc["mask_size"]
            mask128 = np.mean([crop_warp((np.clip(seg_maps[n], 0, 1) * 255).astype(np.uint8), cbox, ms).astype(np.float32)
                               for n in seg_maps], 0)
            S3 = fc["stage3_size"]
            crop = crop_warp(img_rgb, cbox, S3)
            mask224 = (cv2.resize(mask128, (S3, S3), interpolation=cv2.INTER_LINEAR) >= 128).astype(np.uint8)
        feats = {}
        with timer("framework: stage 3 classifiers"):
            for m in self.members:
                for v in ["masked", "crop"]:
                    net = self.cls[(m, v)]
                    f = net.features(self._tensor(crop, mask224 if v == "masked" else None))
                    p = net.head(f).softmax(1)[0].cpu().numpy()
                    P[f"Cls-{v}: {BACKBONE[m]} ({m})"] = p
                    if v == "masked": feats[m] = f[0].cpu().numpy()
        with timer("framework: feature fusion (HOG + LBP + deep)"):
            gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
            g128 = crop_warp(gray, cbox, ms) * (mask128 >= 128).astype(np.uint8)
            x = np.concatenate([feats[m] for m in self.members] + [hand_features(g128)])
            x = (x - self.ff_mu) / self.ff_sd
            P["FF-masked: deep + handcrafted"] = self.ff(torch.from_numpy(x[None].astype(np.float32)).to(self.device)).softmax(1)[0].cpu().numpy()
        with timer("framework: score fusion"):
            final = np.mean([P[b] for b in self.branches], 0)
        isolated = crop * mask224[..., None]
        return dict(probs=final.astype(np.float32), branches={b: P[b] for b in self.branches}, all_branch_probs=P,
                    fused_box=fused, fused_conf=conf, crop_box=cbox, crop=crop, mask=(mask128).astype(np.uint8),
                    isolated=isolated.astype(np.uint8), method=self.final_method)

    def gradcam(self, crop, mask224, member, cls_idx):
        """Grad-CAM of a member's Stage 3 classifier (last convolutional block) for the given class."""
        v = self.input_choice.get(member, "masked")
        net = self.cls[(member, v)]
        x = self._tensor(crop, mask224 if v == "masked" else None)
        with torch.enable_grad():
            act = net.body(x); act.retain_grad()
            logit = net.head(F.adaptive_avg_pool2d(act, 1).flatten(1))[0, cls_idx]
            net.zero_grad(); logit.backward()
            w = act.grad.mean((2, 3), keepdim=True)
            cam = F.relu((w * act).sum(1))[0].detach().cpu().numpy()
        cam = cv2.resize(cam / (cam.max() + 1e-8), (crop.shape[1], crop.shape[0]))
        heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
        return (0.55 * crop + 0.45 * heat).astype(np.uint8)
