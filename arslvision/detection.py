"""Assignment 2 detectors of the four members (rebuilt exactly as in their notebooks) and Weighted Boxes Fusion."""
import numpy as np, torch, cv2


def _load_sd(path):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    return sd.get("model_state_dict", sd.get("model", sd)) if isinstance(sd, dict) else sd


def build_detector(name, path, nc):
    from torchvision.models.detection import ssd300_vgg16, fasterrcnn_resnet50_fpn, retinanet_resnet50_fpn
    from torchvision.models.detection.ssd import SSDClassificationHead
    from torchvision.models.detection import _utils as det_utils
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.retinanet import RetinaNetClassificationHead
    if name == "YOLOv8n":
        from ultralytics import YOLO
        return YOLO(path)
    if name == "SSD300":                                 # Saudah
        m = ssd300_vgg16(weights=None, weights_backbone=None)
        in_ch = det_utils.retrieve_out_channels(m.backbone, (300, 300))
        m.head.classification_head = SSDClassificationHead(in_ch, m.anchor_generator.num_anchors_per_location(), nc + 1)
        m.load_state_dict(_load_sd(path)); m.score_thresh, m.detections_per_img = 0.01, 30
    elif name == "Faster R-CNN":                         # Nawal
        m = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, min_size=320, max_size=416)
        m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, nc + 1)
        m.load_state_dict(_load_sd(path)); m.roi_heads.score_thresh, m.roi_heads.detections_per_img = 0.01, 30
    elif name == "RetinaNet":                            # Retal
        m = retinanet_resnet50_fpn(weights=None, weights_backbone=None, min_size=416, max_size=416)
        m.head.classification_head = RetinaNetClassificationHead(m.backbone.out_channels,
                                                                 m.head.classification_head.num_anchors, nc + 1)
        m.load_state_dict(_load_sd(path)); m.score_thresh, m.detections_per_img = 0.01, 30
    else:
        raise ValueError(name)
    return m.eval()


@torch.no_grad()
def detect(name, model, img_rgb, device):
    """Returns boxes (k, 4) normalised x1 y1 x2 y2, classes (k,) 0..31, scores (k,), sorted by score."""
    H, W = img_rgb.shape[:2]
    if name == "YOLOv8n":
        r = model.predict(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), conf=0.01, imgsz=416, max_det=30, verbose=False,
                          device=0 if device == "cuda" else "cpu")[0]
        b, c, s = r.boxes.xyxyn.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()
    else:
        x = torch.from_numpy(img_rgb).to(device).permute(2, 0, 1).float() / 255
        r = model([x])[0]
        b = r["boxes"].float().cpu().numpy() / np.array([W, H, W, H], np.float32)
        c, s = r["labels"].cpu().numpy().astype(int) - 1, r["scores"].float().cpu().numpy()
    o = np.argsort(-s)
    return np.clip(b[o], 0, 1).astype(np.float32), c[o], s[o].astype(np.float32)


# ---------------- Weighted Boxes Fusion (class-agnostic, as in Stage 1) ----------------
def iou_one(a, B):
    x1 = np.maximum(a[0], B[:, 0]); y1 = np.maximum(a[1], B[:, 1])
    x2 = np.minimum(a[2], B[:, 2]); y2 = np.minimum(a[3], B[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area(a) + area(B) - inter + 1e-9)


def _fuse(c):
    w = np.array([v[0] for v in c.values()]); b = np.stack([v[1] for v in c.values()])
    return (w[:, None] * b).sum(0) / w.sum()


def wbf(boxes_per_model, weights, top_k=3, thr=0.55):
    cand = [(s * w, m, b) for m, ((B, C, S), w) in enumerate(zip(boxes_per_model, weights))
            for b, s in zip(B[:top_k], S[:top_k])]
    cand.sort(key=lambda t: -t[0])
    clusters = []
    for ws, m, b in cand:
        best, best_iou = None, thr
        for c in clusters:
            iou = iou_one(_fuse(c), b[None])[0]
            if iou > best_iou: best, best_iou = c, iou
        if best is None: clusters.append({m: (ws, b)})
        elif m not in best: best[m] = (ws, b)
    if not clusters:
        return np.array([0, 0, 1, 1], np.float32), 0.0
    conf = [sum(v[0] for v in c.values()) / sum(weights) for c in clusters]
    k = int(np.argmax(conf))
    return _fuse(clusters[k]).astype(np.float32), float(conf[k])


def class_scores_around(B, C, S, ref, nc, thr=0.5):
    """Detector class scores of the boxes that overlap the fused box (Stage 3 detector branch)."""
    v = np.zeros(nc, np.float32)
    if len(B):
        keep = iou_one(ref, B) >= thr
        for c, s in zip(C[keep], S[keep]): v[c] = max(v[c], s)
    return v / v.sum() if v.sum() > 0 else np.full(nc, 1 / nc, np.float32)


def crop_box(b, W, H, margin=1.25):
    cx, cy = (b[0] + b[2]) / 2 * W, (b[1] + b[3]) / 2 * H
    side = max((b[2] - b[0]) * W, (b[3] - b[1]) * H, 8) * margin
    x1, y1, x2, y2 = cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2
    return np.clip([x1 / W, y1 / H, x2 / W, y2 / H], 0, 1).astype(np.float32)
