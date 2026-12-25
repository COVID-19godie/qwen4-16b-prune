"""Inject tokenizer.ggml.merges (reconstructed from tiktoken.model) into a GGUF file.

Reads D:\\models\\qwen4-128e-Q4_K_M.gguf (already quantized, 23.92 GB) and writes
D:\\models\\qwen4-128e-Q4_K_M-fixed.gguf with valid merges so llama.cpp loads cleanly.
"""

from __future__ import annotations

import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, r"D:\software\llama_convert_repo\gguf-py")
import gguf
from tiktoken.load import load_tiktoken_bpe

SRC = Path(r"D:\models\qwen4-128e-Q4_K_M.gguf")
DST = Path(r"D:\models\qwen4-128e-Q4_K_M-fixed.gguf")
TIKTOKEN_PATH = Path(r"D:\models\Qwen4-35B-A3B-FP8-128e\tiktoken.model")


def build_merges_from_tiktoken(tiktoken_path: Path) -> list[str]:
    """Reconstruct ordered BPE merge rules from tiktoken byte ranks."""
    ranks = load_tiktoken_bpe(str(tiktoken_path))
    # Map token bytes to the same gpt2-style unicode string llama.cpp expects
    def bytes_to_unicode() -> dict[int, str]:
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        return dict(zip(bs, [chr(c) for c in cs]))

    b2u = bytes_to_unicode()
    def enc_b(b: bytes) -> str:
        return "".join(b2u[x] for x in b)

    # Sort by rank; for each multi-byte token, find its lowest-rank valid binary split
    sorted_items = sorted(ranks.items(), key=lambda kv: kv[1])
    merges: list[str] = []
    for tok_bytes, rank in sorted_items:
        if len(tok_bytes) < 2:
            continue
        best_rank = None
        best_split = None
        for i in range(1, len(tok_bytes)):
            left = tok_bytes[:i]
            right = tok_bytes[i:]
            if left in ranks and right in ranks:
                r_max = max(ranks[left], ranks[right])
                if r_max < rank and (best_rank is None or r_max < best_rank):
                    best_rank = r_max
                    best_split = (left, right)
        if best_split is not None:
            merges.append(f"{enc_b(best_split[0])} {enc_b(best_split[1])}")
    return merges


def main() -> None:
    t0 = time.time()
    print("[1] Building BPE merges from tiktoken.model...")
    merges = build_merges_from_tiktoken(TIKTOKEN_PATH)
    print(f"    Generated {len(merges)} merges in {time.time()-t0:.1f}s")

    print("[2] Reading source GGUF header (23.92 GB)...")
    reader = gguf.GGUFReader(str(SRC), "r")
    arch = reader.fields["general.architecture"].contents()
    writer = gguf.GGUFWriter(str(DST), arch=arch)

    # Copy all metadata KV pairs faithfully
    for name, field in reader.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture" or name == "tokenizer.ggml.merges":
            continue
        ftype = field.types[0]
        if ftype == gguf.GGUFValueType.ARRAY:
            elem_type = field.types[1]
            writer.add_key_value(name, field.contents(), gguf.GGUFValueType.ARRAY, sub_type=elem_type)
        elif ftype == gguf.GGUFValueType.STRING:
            writer.add_string(name, field.contents())
        elif ftype == gguf.GGUFValueType.BOOL:
            writer.add_bool(name, bool(field.contents()))
        elif ftype == gguf.GGUFValueType.UINT32:
            writer.add_uint32(name, int(field.contents()))
        elif ftype == gguf.GGUFValueType.INT32:
            writer.add_int32(name, int(field.contents()))
        elif ftype == gguf.GGUFValueType.FLOAT32:
            writer.add_float32(name, float(field.contents()))
        elif ftype == gguf.GGUFValueType.UINT64:
            writer.add_uint64(name, int(field.contents()))
        elif ftype == gguf.GGUFValueType.INT64:
            writer.add_int64(name, int(field.contents()))
        elif ftype == gguf.GGUFValueType.FLOAT64:
            writer.add_float64(name, float(field.contents()))

    print("[3] Injecting tokenizer.ggml.merges...")
    writer.add_token_merges(merges)

    print(f"[4] Registering {len(reader.tensors)} tensors...")
    for t in reader.tensors:
        # GGUFReader tensor.shape is reversed vs numpy/writer expectation
        writer.add_tensor_info(
            t.name,
            tuple(t.data.shape),
            t.data.dtype,
            t.n_bytes,
            raw_dtype=t.tensor_type,
        )

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    print("[5] Streaming raw tensor bytes (zero re-quantization)...")
    with SRC.open("rb") as fin, DST.open("r+b") as fout:
        fout.seek(0, 2)
        for i, t in enumerate(reader.tensors, 1):
            # Align to writer.data_alignment
            pos = fout.tell()
            pad = writer.data_alignment - (pos % writer.data_alignment)
            if pad != writer.data_alignment:
                fout.write(b"\x00" * pad)
            fin.seek(t.data_offset)
            remaining = t.n_bytes
            while remaining > 0:
                chunk = fin.read(min(remaining, 32 * 1024 * 1024))
                if not chunk:
                    raise RuntimeError(f"EOF on tensor {t.name}")
                fout.write(chunk)
                remaining -= len(chunk)
            if i % 200 == 0 or i == len(reader.tensors):
                print(f"    {i}/{len(reader.tensors)} tensors copied ({time.time()-t0:.1f}s)")

    writer.close()
    print(f"DONE! Saved {DST} ({DST.stat().st_size/1e9:.2f} GB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
