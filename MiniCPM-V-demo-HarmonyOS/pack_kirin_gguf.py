"""Pack the Kirin 9050 MiniCPM weights into one page-aligned GGUF v3."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

ALIGN = 4096
NAME = 'MiniCPM-V-4.7-1B-Kirin9050.gguf'
HEAD_SHA = '1f50f6b36ce580d7f9185de315d70d6d819d26a9a2274cbe0d96f72af4c004fd'

def string(s):
    b = s.encode()
    return struct.pack('<Q', len(b)) + b

def align(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN

def pack(root, head, out):
    v3 = root / 'exported_v3'
    base = root / 'exported'
    # Packed heterogeneous NPU banks are byte tensors. Embeddings are native F16.
    tensors = [
        ('kirin.layers_dspark', v3 / 'mcpm47_v37_layers.bin', 419622912),
        ('kirin.output_w4', head, 128133128),
        ('token_embd.weight', base / 'mcpm47_embed_fp16.bin', 508096512),
        ('kirin.vision_s8', base / 'mcpm47_vision_s8.bin', 561873408),
        ('kirin.tokenizer', v3 / 'mcpm47_tok.bin', 5808285),
        ('kirin.markov_w1', v3 / 'mcpm47_markov_w1_fp16.bin', 127024128),
        ('kirin.markov_w2', v3 / 'mcpm47_markov_w2_q4.bin', 32748416),
    ]
    kv = {'general.architecture':'minicpmv47_kirin9050', 'general.name':'MiniCPM-V 4.7 1B Kirin 9050',
          'general.alignment':ALIGN, 'kirin.format':'mcpm47_bank24_v37', 'minicpmv47_kirin9050.context_length':1024}
    header = b'GGUF' + struct.pack('<IQQ', 3, len(tensors), len(kv))
    for key, value in kv.items():
        header += string(key) + (struct.pack('<I',8) + string(value) if isinstance(value,str) else struct.pack('<II',4,value))
    offset = 0
    for name, path, size in tensors:
        if path.stat().st_size != size:
            raise ValueError(f'wrong size: {path}')
        header += string(name)
        if name == 'token_embd.weight':
            header += struct.pack('<IQQIQ', 2, 1024, 248094, 1, offset)
        else:
            header += struct.pack('<IQIQ', 1, size, 24, offset)
        offset += align(size)
    out.mkdir(exist_ok=True, parents=True)
    tmp = out / (NAME + '.tmp')
    index = []
    with tmp.open('wb') as f:
        f.write(header.ljust(align(len(header)), b'\0'))
        for name, path, size in tensors:
            start = f.tell()
            digest = hashlib.sha256()
            with path.open('rb') as src:
                while data := src.read(4 << 20):
                    f.write(data)
                    digest.update(data)
            if name == 'kirin.output_w4' and digest.hexdigest() != HEAD_SHA:
                raise ValueError('incorrect lm_head export, expected untied output')
            if f.tell() - start != size:
                raise ValueError('source size changed')
            index.append(dict(name=name, offset=start, size_bytes=size, sha256=digest.hexdigest()))
            f.write(bytes(align(size)-size))
    with tmp.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    manifest = dict(format=kv['kirin.format'], gguf_file=NAME, gguf_version=3, alignment=ALIGN,
                    total_bytes=tmp.stat().st_size, sha256=digest, kv=kv, tensors=index)
    tmp.replace(out / NAME)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf8')
    print(NAME, manifest['total_bytes'], digest)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ('root','head','out'):
        p.add_argument(k, type=Path)
    pack(**vars(p.parse_args()))
