"""Unified computer vision program (Part B).

    from arslvision import ArSLVision
    system = ArSLVision()                       # loads every model once
    result = system.analyze(image_rgb)          # classification, detection, segmentation, framework, timing

`analyze` runs the input image through:
  * classification: the 8 Assignment 1 models and the 3 Assignment 2 classifiers of each member (44 models)
  * detection: the 4 detectors (boxes with class and confidence)
  * segmentation: the 4 segmentation models (hand masks)
  * the main contribution (ArSLVision framework, Stages 1-4)
and reports the inference time of every step.
"""
import os, time, warnings
import numpy as np, cv2

from .common import load_config, Paths, class_names, Timer, label
from .classification_a1 import A1Member
from .classification_a2 import A2Member
from .detection import build_detector, detect
from .segmentation import build_segmenter, segment
from .framework import Framework

ALL_TASKS = ["framework", "classification_a1", "classification_a2", "detection", "segmentation"]


class ArSLVision:
    def __init__(self, config_path=None, members=None, verbose=True):
        import torch
        try:
            import tensorflow as tf
            for g in tf.config.list_physical_devices("GPU"):
                tf.config.experimental.set_memory_growth(g, True)    # TensorFlow must not take all GPU memory
        except Exception:
            pass
        self.cfg = load_config(config_path)
        self.paths = Paths(self.cfg["project_root"])
        dev = self.cfg.get("device", "auto")
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if dev == "auto" else dev
        self.names = class_names(self.cfg, self.paths)
        self.nc = len(self.names)
        self.members = members or list(self.cfg["members"])
        self.load_report, t_all = [], time.time()

        def log(msg):
            self.load_report.append(msg)
            if verbose: print(msg, flush=True)

        self.a1, self.a2 = {}, {}
        for m in self.members:
            t0 = time.time(); self.a1[m] = A1Member(m, self.cfg, self.paths, self.nc)
            log(f"Assignment 1 models of {m}: 8 loaded ({time.time() - t0:.0f}s)")
            t0 = time.time(); self.a2[m] = A2Member(m, self.cfg, self.paths, self.nc, self.device)
            log(f"Assignment 2 classifiers of {m}: {len(self.a2[m].models)} loaded ({time.time() - t0:.0f}s)"
                + (f" | MISSING: {self.a2[m].missing}" if self.a2[m].missing else ""))
        self.detectors = {}
        for n, d in self.cfg["detectors"].items():
            m = build_detector(n, self.paths(d["path"]), self.nc)
            self.detectors[n] = m if n == "YOLOv8n" else m.to(self.device)
        log(f"detectors loaded: {list(self.detectors)}")
        self.segmenters = {n: build_segmenter(n, self.paths(d["path"])).to(self.device)
                           for n, d in self.cfg["segmenters"].items()}
        log(f"segmentation models loaded: {list(self.segmenters)}")
        self.framework = Framework(self.cfg, self.paths, self.nc, self.device, self.detectors, self.segmenters)
        log(f"framework loaded (branches: {len(self.framework.branches)}, fusion: {self.framework.final_method})")
        log(f"all models loaded in {time.time() - t_all:.0f}s on {self.device}")

    # ------------------------------------------------------------------------------------------------
    def analyze(self, image, tasks=None, members=None):
        """image: RGB uint8 array (H, W, 3) or a file path.
        tasks: subset of ALL_TASKS (default: all). members: subset of the members (default: all).
        Returns a dictionary:
          classification: list of {member, assignment, model, letter, confidence, probs, ms}
          detection:      {detector: {member, boxes: [{box (x1, y1, x2, y2) in pixels, letter, confidence}], ms}}
          segmentation:   {model: {member, mask (H, W) uint8 0/1, hand_ratio, ms}}
          framework:      {letter, confidence, top5, branches, fused_box, crop, mask, isolated, ...}
          timing_ms:      {step: ms}, total_ms
        """
        if isinstance(image, str):
            image = cv2.cvtColor(cv2.imread(image), cv2.COLOR_BGR2RGB)
        tasks = set(tasks or ALL_TASKS); members = members or self.members
        H, W = image.shape[:2]
        timer, out, t0 = Timer(), {"classification": []}, time.perf_counter()
        thr = self.cfg["display_box_threshold"]

        if tasks & {"classification_a1"}:
            for m in members:
                with timer(f"classification A1: {m}"):
                    probs, ms = self.a1[m].predict(image)
                for name, p in probs.items():
                    out["classification"].append(self._cls_row(m, "A1", name, p, ms[name]))
        if tasks & {"classification_a2"}:
            for m in members:
                with timer(f"classification A2: {m}"):
                    probs, ms = self.a2[m].predict(image)
                for name, p in probs.items():
                    out["classification"].append(self._cls_row(m, "A2", name, p, ms[name]))

        det_raw = {}
        if tasks & {"detection", "framework"}:
            out["detection"] = {}
            for n, model in self.detectors.items():
                with timer(f"detection: {n}"):
                    det_raw[n] = detect(n, model, image, self.device)
                B, C, S = det_raw[n]; keep = S >= thr
                boxes = [dict(box=(b * [W, H, W, H]).round(1).tolist(), letter=self.names[c], confidence=float(s))
                         for b, c, s in zip(B[keep], C[keep], S[keep])]
                out["detection"][n] = dict(member=self.cfg["detectors"][n]["member"], boxes=boxes,
                                           ms=timer.ms[f"detection: {n}"])
        seg_maps = {}
        if tasks & {"segmentation", "framework"}:
            out["segmentation"] = {}
            for n, model in self.segmenters.items():
                with timer(f"segmentation: {n}"):
                    seg_maps[n] = segment(n, model, image, self.device)
                full = cv2.resize(seg_maps[n], (W, H), interpolation=cv2.INTER_LINEAR) >= 0.5
                out["segmentation"][n] = dict(member=self.cfg["segmenters"][n]["member"], mask=full.astype(np.uint8),
                                              hand_ratio=float(full.mean()), ms=timer.ms[f"segmentation: {n}"])
            avg = np.mean([cv2.resize(seg_maps[n], (W, H)) for n in seg_maps], 0) >= 0.5
            out["segmentation"]["Average (4 models)"] = dict(member="group", mask=avg.astype(np.uint8),
                                                             hand_ratio=float(avg.mean()), ms=0.0)
        if "framework" in tasks:
            fw = self.framework.run(image, det_raw, seg_maps, timer)
            order = np.argsort(-fw["probs"])
            fw.update(letter=self.names[order[0]], confidence=float(fw["probs"][order[0]]),
                      top5=[(self.names[i], float(fw["probs"][i])) for i in order[:5]],
                      branch_table=[dict(branch=b, letter=self.names[int(p.argmax())], confidence=float(p.max()),
                                         weight=1 / len(fw["branches"])) for b, p in fw["branches"].items()])
            out["framework"] = fw
            # the framework needs all detectors and segmenters: their time counts once in the framework total
            out["framework_ms"] = sum(v for k, v in timer.ms.items()
                                      if k.startswith(("detection", "segmentation", "framework")))
        out["timing_ms"] = timer.ms
        out["total_ms"] = 1000 * (time.perf_counter() - t0)
        return out

    def _cls_row(self, member, assignment, name, p, ms):
        i = int(np.argmax(p))
        return dict(member=member, assignment=assignment, model=name, letter=self.names[i],
                    label=label(self.names[i]), confidence=float(p[i]), probs=p, ms=float(ms))

    def gradcam(self, result, member):
        fw = result["framework"]
        S3 = self.cfg["framework"]["stage3_size"]
        mask224 = (cv2.resize(fw["mask"].astype(np.float32), (S3, S3)) >= 128).astype(np.uint8)
        return self.framework.gradcam(fw["crop"], mask224, member, self.names.index(fw["letter"]))
