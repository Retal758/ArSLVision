"""Start-up script of the Hugging Face Space: downloads the weights repository, then serves the website on port 7860."""
import os, sys
from huggingface_hub import snapshot_download
root = snapshot_download(os.environ.get("WEIGHTS_REPO", "__WEIGHTS_REPO__"), local_dir="/home/user/weights")
os.environ["ARSL_ROOT"] = root
os.environ.setdefault("ARSL_DEVICE", "cpu")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arslvision import ArSLVision
import server
server.serve(ArSLVision(), port=7860)
