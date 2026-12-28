"""Check out the Kirin engine sources used by the HarmonyOS NPU build."""
from pathlib import Path
import subprocess

REMOTE = "https://gitcode.com/appleinsky/Qwen4_HarmonyOS.git"
REV = "9bcaff1d4431382473c60eaa2684d6461eebc083"
DEST = Path(__file__).resolve().parents[1] / ".kirin-qwen4"

def git(*args):
    return subprocess.check_output(["git", "-C", str(DEST), *args], text=True).strip()

def prepare():
    if not DEST.exists():
        DEST.mkdir()
    if not list(DEST.iterdir()):
        git("init", "--quiet")
        git("remote", "add", "origin", REMOTE)
    if not (DEST / ".git").is_dir() or git("remote", "get-url", "origin") != REMOTE:
        raise SystemExit("Unexpected source directory. Set QWEN4_ROOT to a separate Qwen4_HarmonyOS checkout.")
    if not git("branch", "--list") and not (DEST / "ggml-kirin-npu").exists():
        git("fetch", "--depth=1", "origin", REV)
        git("sparse-checkout", "set", "ggml-kirin-npu")
        git("checkout", "--detach", REV)
    if git("rev-parse", "HEAD") != REV or git("status", "--porcelain"):
        raise SystemExit("Qwen4 checkout differs from the pinned version. Existing changes preserved.")
    if not (DEST / "ggml-kirin-npu/src/ggml_qwen4_35b_bench.cpp").is_file():
        raise SystemExit("Missing Qwen4 sources")
    print("Kirin engine", REV)

if __name__ == "__main__":
    prepare()