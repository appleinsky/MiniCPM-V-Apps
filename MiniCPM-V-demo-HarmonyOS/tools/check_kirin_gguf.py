"""Validate a packaged MiniCPM model with the independent llama.cpp GGUF reader."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT.parent / "llama.cpp-omni" / "gguf-py"))
from gguf import GGUFReader


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(model: Path, manifest: Path):
    spec = json.loads(manifest.read_text(encoding="utf-8"))
    size = model.stat().st_size
    require(spec["gguf_file"] == model.name and spec["total_bytes"] == size, "wrong filename or file size")
    gguf = GGUFReader(str(model))
    require(gguf.fields["GGUF.version"].contents() == spec["gguf_version"] == 3, "GGUF v3 required")
    require(gguf.alignment == spec["alignment"] == 4096, "wrong alignment")
    require(gguf.fields["general.architecture"].contents() == "minicpmv47_kirin9050", "wrong architecture")
    require(gguf.fields["kirin.format"].contents() == spec["format"] == "mcpm47_bank24_v37", "wrong bank version")
    for key, val in spec["kv"].items():
        require(gguf.fields[key].contents() == val, f"metadata mismatch for {key}")

    names = ("kirin.layers_dspark", "kirin.output_w4", "token_embd.weight", "kirin.vision_s8",
             "kirin.tokenizer", "kirin.markov_w1", "kirin.markov_w2")
    offset = gguf.data_offset
    for name, tensor, entry in zip(names, gguf.tensors, spec["tensors"], strict=True):
        require(tensor.name == entry["name"] == name, f"unexpected tensor at {offset}")
        require(offset == entry["offset"] == tensor.data_offset, f"wrong offset for {name}")
        require(tensor.n_bytes == entry["size_bytes"], f"wrong size for {name}")
        kind, dims = ("F16", [1024, 248094]) if name == "token_embd.weight" else ("I8", [tensor.n_bytes])
        require(tensor.tensor_type.name == kind and list(tensor.shape) == dims, f"wrong layout for {name}")
        require(hashlib.sha256(tensor.data).hexdigest() == entry["sha256"], f"SHA-256 mismatch for {name}")
        offset += (tensor.n_bytes + 4095) & ~4095
        print("OK", name, tensor.data_offset, tensor.n_bytes)
    require(offset == size, "missing padding or trailing bytes")

    with model.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    require(digest == spec["sha256"], "file SHA-256 mismatch")
    ets = PROJECT / "entry/src/main/ets"
    catalog = (ets / "engine/ModelInfo.ets").read_text(encoding="utf-8")
    downloader = (ets / "utils/KirinDownload.ets").read_text(encoding="utf-8")
    require(model.name in catalog and str(size) in catalog and digest in downloader,
            "update the pinned app filename, size and SHA-256 before publishing this model")
    print("OK", model.name, size, digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    check(args.model, args.manifest or args.model.with_name("manifest.json"))
