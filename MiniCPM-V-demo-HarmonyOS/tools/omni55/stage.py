"""Resume staging one checked GGUF into the isolated o55 HAP directory."""
import argparse, json, pathlib, subprocess, tempfile, time, re

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hdc")
    ap.add_argument("device")
    ap.add_argument("manifest", type=pathlib.Path)
    ap.add_argument("source", type=pathlib.Path)
    ap.add_argument("--bundle", default="com.huawei.canndemo")
    ap.add_argument("--verify", action="store_true", help="Verify the assembled device GGUF and enable it")
    args = ap.parse_args()
    meta = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    if (args.source.name != "LCO-MiniCPM-o-5_5-Q4_K_M.gguf" or
            meta["id"].lower() != "openbmb/minicpm-o-5_5-gguf"):
        raise ValueError("expected the O5.5 LCO Q4_K_M manifest and file")
    item = next(i for i in meta["siblings"] if i["rfilename"] == args.source.name)
    size = item["size"]
    if size != 21166751744 or item["lfs"]["sha256"] != "37106645fba1ff19914e2b7cd626a23f2786b597ca827900c03202fa19a6cf8f":
        raise ValueError("the replay HAP was built for a different GGUF revision")
    step = 32 << 20
    root = "data/storage/el2/base/haps/entry/files/o55"
    def call(*cmd):
        return subprocess.check_output([args.hdc, "-t", args.device, *cmd], timeout=480).decode(errors="replace").strip()
    def shell(cmd):
        return call("shell", "-b", args.bundle, "cd " + root + " && " + cmd)
    def length(name):
        v = shell("if [ -f "+name+" ]; then wc -c "+name+"; else echo 0; fi")
        if not re.fullmatch(r"[0-9]+(\s+\S+)?", v):
            raise RuntimeError(v)
        return int(v.split()[0])
    def check(name):
        result = shell("sha256sum " + name)
        if not result.startswith(item["lfs"]["sha256"]+" "):
            raise IOError(result)
        print("verified", result, flush=True)
    if args.verify:
        if length("thinker.gguf") != size:
            raise IOError("run the assembly HAP first")
        check("thinker.gguf")
        with tempfile.TemporaryDirectory() as folder:
            proof = pathlib.Path(folder)/"verified.sha256"
            proof.write_bytes(item["lfs"]["sha256"].encode("ascii"))
            result = call("file", "send", "-b", args.bundle, str(proof), root + "/verified.sha256")
            if "finish" not in result or length("verified.sha256") != 64:
                raise IOError(result)
        return
    if length("thinker.gguf"):
        raise FileExistsError("assembled model exists, use --verify")
    offset = 0
    with tempfile.TemporaryDirectory() as folder:
        tmp = pathlib.Path(folder) / "block.part"
        while offset < size:
            src = args.source.with_suffix(".parts") / str(offset)
            n = min(step, size-offset)
            if args.source.is_file():
                with args.source.open("rb") as f:
                    f.seek(offset)
                    tmp.write_bytes(f.read(n))
                src = tmp
            if not src.exists() or src.stat().st_size != n:
                time.sleep(2)
                continue
            name = "thinker." + str(offset)
            if length(name) == n:
                offset += n
                continue
            for retry in range(4):
                v = call("file", "send", "-b", args.bundle, str(src.resolve()), root + "/" + name)
                if "finish" in v and length(name) == n:
                    break
                time.sleep(3)
            else:
                raise IOError(v)
            offset += n
            if offset % (step*8) == 0 or offset == size:
                print(time.strftime("%H:%M:%S"), offset, "/", size, flush=True)
    print("staged", size, "verify assembled thinker.gguf before use")

if __name__ == "__main__":
    main()
