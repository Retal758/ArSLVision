"""ArSLVision web application (Part C).

Backend: Flask (REST API). Frontend: HTML + CSS + JavaScript in static/.
All models are loaded ONCE at start-up (Part B: arslvision.ArSLVision); every request reuses them.

Run:
    python server.py                 # http://127.0.0.1:8000
    python server.py --tunnel        # also prints a public https link (Cloudflare quick tunnel)
"""
import os, io, glob, json, base64, argparse, tempfile, threading, traceback
import numpy as np, pandas as pd, cv2
from flask import Flask, jsonify, request, send_from_directory

from arslvision import ArSLVision
from arslvision.common import check_image, ARABIC
from arslvision.framework import BACKBONE

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC, EXAMPLES = os.path.join(HERE, "static"), os.path.join(HERE, "examples")
DET_COLORS = {"SSD300": (242, 164, 58), "Faster R-CNN": (59, 130, 246), "RetinaNet": (168, 85, 247), "YOLOv8n": (236, 72, 153)}
MEMBER_COLORS = {"Saudah": "#0F8B8D", "Nawal": "#3B82F6", "Retal": "#A855F7", "Jana": "#EC4899"}
SEG_COLOR = (15, 139, 141)
SYSTEM = None
LOCK = threading.Lock()                 # one analysis at a time (the models are shared)


# ------------------------------------------------------------------ helpers
def b64(img_rgb, max_side=640, q=88):
    h, w = img_rgb.shape[:2]; s = min(1.0, max_side / max(h, w))
    if s < 1: img_rgb = cv2.resize(img_rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def thick(img): return max(2, img.shape[1] // 240)


def draw_box(vis, box, color, text, t):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(vis, (x1, y1), (x2, y2), color, t)
    fs = max(0.45, vis.shape[1] / 1000)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, t // 2))
    y = max(th + 6, y1)
    cv2.rectangle(vis, (x1, y - th - 6), (x1 + tw + 8, y), color, -1)
    cv2.putText(vis, text, (x1 + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), max(1, t // 2), cv2.LINE_AA)


def overlay(img, mask, color=SEG_COLOR):
    vis = img.copy(); m = mask.astype(bool)
    vis[m] = (0.45 * img[m] + 0.55 * np.array(color)).astype(np.uint8)
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cnts, -1, (255, 255, 255), thick(img))
    return vis


def letter_info(name, p=None):
    d = dict(letter=name, arabic=ARABIC.get(name, "?"))
    if p is not None: d["confidence"] = round(float(p), 4)
    return d


def read_table(rel, cols=None, rename=None):
    f = SYSTEM.paths(rel, required=False)
    if not f: return []
    d = pd.read_csv(f)
    if cols: d = d[[c for c in cols if c in d.columns]]
    if rename: d = d.rename(columns=rename)
    return json.loads(d.round(4).to_json(orient="records"))


# ------------------------------------------------------------------ app
def create_app():
    app = Flask(__name__, static_folder=STATIC, static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = SYSTEM.cfg["max_upload_mb"] * 1024 * 1024

    @app.get("/")
    def index():
        return send_from_directory(STATIC, "index.html")

    @app.get("/examples/<path:f>")
    def example(f):
        return send_from_directory(EXAMPLES, f)

    @app.get("/api/info")
    def info():
        fw = SYSTEM.cfg["framework"]
        ex = [dict(file=os.path.basename(e), **letter_info(os.path.basename(e).split("_")[0]))
              for e in sorted(glob.glob(f"{EXAMPLES}/*.jpg"))]
        comp = read_table(f"{fw['stage4_dir']}/comparison_single_vs_fusion.csv", ["model", "kind", "test_accuracy", "test_f1", "val_cv"])
        best = max((r for r in comp if r["kind"] == "fusion"), key=lambda r: r["test_accuracy"], default=None)
        return jsonify(
            members=[dict(key=k, name=v["name"], id=v["id"], color=MEMBER_COLORS[k],
                          backbone=BACKBONE[k], detector=next(n for n, d in SYSTEM.cfg["detectors"].items() if d["member"] == k),
                          segmenter=next(n for n, d in SYSTEM.cfg["segmenters"].items() if d["member"] == k))
                     for k, v in SYSTEM.cfg["members"].items() if k in SYSTEM.members],
            examples=ex, device=SYSTEM.device, n_models=SYSTEM.n_models, load_report=SYSTEM.load_report,
            max_mb=SYSTEM.cfg["max_upload_mb"], extensions=SYSTEM.cfg["allowed_extensions"],
            framework_accuracy=best["test_accuracy"] if best else None,
            about=dict(comparison=comp,
                       ablation=read_table(f"{fw['stage4_dir']}/ablation.csv",
                                           ["configuration", "test_accuracy", "val_cv", "params_M", "ms_per_image"]),
                       detection=read_table(f"{fw['stage1_2_dir']}/stage1_results.csv"),
                       segmentation=read_table(f"{fw['stage1_2_dir']}/stage2_results.csv"),
                       a1=read_table(f"{fw['stage4_dir']}/baselines_A1_retrained.csv")))

    @app.post("/api/analyze")
    def analyze():
        f = request.files.get("image")
        if f is None or not f.filename:
            return jsonify(error="Please choose an image to upload."), 400
        ext = os.path.splitext(f.filename)[1].lower()
        tmp = tempfile.NamedTemporaryFile(suffix=ext or ".jpg", delete=False); f.save(tmp.name); tmp.close()
        try:
            img = check_image(tmp.name, SYSTEM.cfg)
        except ValueError as e:
            return jsonify(error=str(e)), 400
        finally:
            os.unlink(tmp.name)
        tasks = [t for t in request.form.get("tasks", "").split(",") if t]
        members = [m for m in request.form.get("members", "").split(",") if m in SYSTEM.members]
        cam = request.form.get("gradcam", "none")
        if not tasks:
            return jsonify(error="Choose at least one task."), 400
        if not members and {"classification_a1", "classification_a2"} & set(tasks):
            return jsonify(error="Choose at least one member for the classification models."), 400
        try:
            with LOCK:
                r = SYSTEM.analyze(img, tasks=tasks, members=members or SYSTEM.members)
                cam_img = SYSTEM.gradcam(r, cam) if ("framework" in r and cam in SYSTEM.members) else None
            return jsonify(build_response(img, r, cam, cam_img))
        except Exception as e:
            traceback.print_exc()
            return jsonify(error=f"The analysis failed ({type(e).__name__}: {e})."), 500

    @app.errorhandler(413)
    def too_large(_):
        return jsonify(error=f"The file is larger than {SYSTEM.cfg['max_upload_mb']} MB."), 413

    return app


def build_response(img, r, cam, cam_img):
    H, W = img.shape[:2]; t = thick(img); out = dict(total_ms=round(r["total_ms"], 1))
    out["input"] = b64(img)
    if "framework" in r:
        fw = r["framework"]
        vis = img.copy()
        for n, d in r["detection"].items():
            if d["boxes"]: draw_box(vis, d["boxes"][0]["box"], DET_COLORS[n], n, t)
        draw_box(vis, fw["fused_box"] * [W, H, W, H], (34, 197, 94), f"WBF: {fw['letter']}", t + 2)
        steps = [dict(stage="Stage 1", title="Detector ensemble + WBF", text="4 detectors, boxes fused (green)", img=b64(vis)),
                 dict(stage="Stage 1", title="Hand crop", text="WBF box + 25% margin", img=b64(fw["crop"])),
                 dict(stage="Stage 2", title="Average hand mask", text="mean of 4 segmentation models",
                      img=b64(cv2.cvtColor(cv2.resize(fw["mask"], (224, 224)), cv2.COLOR_GRAY2RGB))),
                 dict(stage="Stage 3", title="Isolated hand", text="input of the members' classifiers", img=b64(fw["isolated"]))]
        if cam_img is not None:
            steps.append(dict(stage="Grad-CAM", title=f"Where {cam}'s model looks",
                              text=f"{BACKBONE[cam]} (Stage 3) for '{fw['letter']}'", img=b64(cam_img)))
        branches = []
        for b, p in fw["branches"].items():
            kind = "Detector" if b.startswith("Det") else ("Feature fusion" if b.startswith("FF") else "Classifier")
            member = next((m for m in BACKBONE if f"({m})" in b), None)
            if kind == "Detector":
                member = next(d["member"] for n, d in SYSTEM.cfg["detectors"].items() if n in b)
            i = int(p.argmax())
            branches.append(dict(branch=b.split(": ", 1)[1], kind=kind, member=member or "group",
                                 **letter_info(SYSTEM.names[i], p[i])))
        out["framework"] = dict(**letter_info(fw["letter"], fw["confidence"]), method=fw["method"],
                                top5=[letter_info(n, p) for n, p in fw["top5"]], steps=steps, branches=branches,
                                ms=round(r["framework_ms"], 1))
    if r["classification"]:
        mem = {}
        for c in r["classification"]:
            mem.setdefault(c["member"], []).append(dict(assignment=c["assignment"], model=c["model"], ms=round(c["ms"], 1),
                                                        **letter_info(c["letter"], c["confidence"])))
        out["members"] = mem
    if "detection" in r:
        out["detection"] = []
        for n, d in r["detection"].items():
            vis = img.copy()
            for b in d["boxes"][:3]:
                draw_box(vis, b["box"], DET_COLORS[n], f"{b['letter']} {b['confidence']:.2f}", t)
            out["detection"].append(dict(name=n, member=d["member"], ms=round(d["ms"], 1), img=b64(vis),
                                         color="#%02x%02x%02x" % DET_COLORS[n],
                                         boxes=[dict(**letter_info(b["letter"], b["confidence"]),
                                                     box=[round(v) for v in b["box"]]) for b in d["boxes"][:3]]))
    if "segmentation" in r:
        out["segmentation"] = [dict(name=n, member=s["member"], ms=round(s["ms"], 1), hand_ratio=round(s["hand_ratio"], 4),
                                    img=b64(overlay(img, s["mask"]))) for n, s in r["segmentation"].items()]
    out["timing"] = [dict(step=k, ms=round(v, 1)) for k, v in sorted(r["timing_ms"].items(), key=lambda kv: -kv[1])]
    return out


def start_tunnel(port):
    """Public https link with a Cloudflare quick tunnel (no account needed)."""
    import subprocess, re, time, urllib.request, stat
    exe = "/tmp/cloudflared"
    if not os.path.exists(exe):
        urllib.request.urlretrieve("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", exe)
        os.chmod(exe, os.stat(exe).st_mode | stat.S_IEXEC)
    p = subprocess.Popen([exe, "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
                         stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True)
    t0 = time.time()
    while time.time() - t0 < 60:
        line = p.stderr.readline()
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
        if m: return m.group(0), p
    return None, p


def serve(system, port=8000, tunnel=False, background=False):
    global SYSTEM
    SYSTEM = system
    if not hasattr(SYSTEM, "n_models"):
        SYSTEM.n_models = (sum(len(a.clfs) + len(a.cnns) for a in SYSTEM.a1.values())
                           + sum(len(a.models) for a in SYSTEM.a2.values())
                           + len(SYSTEM.detectors) + len(SYSTEM.segmenters) + 2 * len(SYSTEM.framework.members) + 1)
    app = create_app()
    run = lambda: app.run(host="0.0.0.0", port=port, threaded=True, use_reloader=False)
    if background:
        threading.Thread(target=run, daemon=True).start()
    url = None
    if tunnel:
        url, _ = start_tunnel(port)
        print("PUBLIC LINK:", url or "(tunnel failed: use the local link)", flush=True)
    print(f"local link: http://127.0.0.1:{port}", flush=True)
    if not background:
        run()
    return url


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--tunnel", action="store_true", help="also create a public https link")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    serve(ArSLVision(a.config), a.port, tunnel=a.tunnel, background=a.tunnel)
    if a.tunnel:
        threading.Event().wait()          # keep the server running
