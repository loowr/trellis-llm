#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
# trellis-llm-note: nevada steven babe floor shadow abuse
"""Build Qwen4-35B-A3B-TRELLIS35-Q6D:
- All 123 3D MoE expert tensors (33.02B): copied verbatim as TRELLIS35 from existing TRELLIS35 GGUF
- All 391 major 2D dense projections (1.78B) + output.weight (0.51B): quantized Q8_0 -> Q6_K (type 14) with imatrix via libggml-base.so quantize_q6_K
- All other tensors (routers, norms, token_embd, indexers, ssm_a/d/conv1d, nextn): copied verbatim from Q8_0 GGUF
"""
import ctypes, os, struct, sys, time
import numpy as np

sys.path.insert(0, "/home/loowr/qwen4-trellis")
from triton_viterbi_trellis256 import parse_gguf, ImatrixReader

IN_Q8   = "/home/loowr/qwen4-trellis/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"
IN_T35  = "/home/loowr/qwen4-trellis/Qwen4-35B-A3B-TRELLIS35-00001-of-00002.gguf"
IMAT    = "/home/loowr/qwen4-trellis/qwen4_imatrix.gguf"
OUT     = "/home/loowr/qwen4-trellis/Qwen4-35B-A3B-TRELLIS35-Q6D-00001-of-00002.gguf"
OUT_S2  = "/home/loowr/qwen4-trellis/Qwen4-35B-A3B-TRELLIS35-Q6D-00002-of-00002.gguf"
S2_TGT  = "/home/loowr/qwen4-trellis/Qwen4-35B-A3B-TRELLIS35-00002-of-00002.gguf"
LIBGGML = "/home/loowr/llama-trellis/build-vk/bin/libggml-base.so"

GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q6_K = 14
GGML_TYPE_TRELLIS35 = 47

DENSE_SUFFIXES = (
    ".attn_qkv_gate.weight",
    ".ssm_out.weight",
    ".attn_q.weight",
    ".attn_k.weight",
    ".attn_v.weight",
    ".attn_output.weight",
    ".ffn_down_shexp.weight",
    ".ffn_gate_shexp.weight",
    ".ffn_up_shexp.weight",
    ".hc_attn_down_inject.weight",
    ".hc_ffn_down_inject.weight",
    ".hc_attn_up.weight",
    ".hc_ffn_up.weight",
)
MOE_SUFFIXES = (".ffn_gate_exps.weight", ".ffn_up_exps.weight", ".ffn_down_exps.weight")

lib = ctypes.CDLL(LIBGGML)
lib.quantize_q6_K.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_void_p,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_float),
]
lib.quantize_q6_K.restype = ctypes.c_size_t


def align_up(n, a):
    return ((n + a - 1) // a) * a


def dequant_q8_0(raw_u8, R, K):
    nb32 = K // 32
    raw = np.frombuffer(raw_u8, dtype=np.uint8).reshape(R, nb32, 34)
    d = raw[:, :, 0:2].copy().view(np.float16).astype(np.float32)
    qs = raw[:, :, 2:34].view(np.int8).astype(np.float32)
    return np.ascontiguousarray((qs * d).reshape(R, K), dtype=np.float32)


def quantize_f32_to_q6k(W_f32, imat_vec):
    R, K = W_f32.shape
    assert K % 256 == 0
    out_bytes = R * (K // 256) * 210
    dst = np.empty(out_bytes, dtype=np.uint8)
    src_ptr = W_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    dst_ptr = dst.ctypes.data_as(ctypes.c_void_p)
    if imat_vec is not None and len(imat_vec) == K and float(np.mean(imat_vec)) > 0:
        im = np.ascontiguousarray(imat_vec, dtype=np.float32)
        im_ptr = im.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    else:
        im_ptr = ctypes.POINTER(ctypes.c_float)()
    written = lib.quantize_q6_K(src_ptr, dst_ptr, R, K, im_ptr)
    assert written == out_bytes, f"written={written} != {out_bytes}"
    return dst.tobytes()


def tensor_bytes(dims, ttype):
    ne = 1
    for d in dims:
        ne *= d
    if ttype == 0:
        return ne * 4
    if ttype in (1, 30):
        return ne * 2
    if ttype == 8:
        return (ne // 32) * 34
    if ttype == 14:
        return (ne // 256) * 210
    if ttype == 47:
        return (ne // 128) * 58
    raise ValueError(f"Unhandled type {ttype}")


def main():
    t0 = time.time()
    hdr_q8, align, ts_q8, ds_q8 = parse_gguf(IN_Q8)
    _, _, ts_t35, ds_t35 = parse_gguf(IN_T35)
    t35_map = {t["name"]: t for t in ts_t35}
    imat = ImatrixReader(IMAT)

    plan = []
    cur_off = 0
    counts = {"moe_t35": 0, "q6k": 0, "keep": 0}
    bytes_by = {"moe_t35": 0, "q6k": 0, "keep": 0}

    for t in ts_q8:
        name, dims, tt = t["name"], t["dims"], t["type"]
        K = dims[0]
        if (
            len(dims) == 3
            and name.endswith(MOE_SUFFIXES)
            and name in t35_map
            and t35_map[name]["type"] == GGML_TYPE_TRELLIS35
        ):
            action = "moe_t35"
            out_tt = GGML_TYPE_TRELLIS35
        elif (
            tt == GGML_TYPE_Q8_0
            and len(dims) == 2
            and (name.endswith(DENSE_SUFFIXES) or name == "output.weight")
            and K % 256 == 0
        ):
            action = "q6k"
            out_tt = GGML_TYPE_Q6_K
        else:
            action = "keep"
            out_tt = tt
        nb = tensor_bytes(dims, out_tt)
        plan.append((t, action, out_tt, cur_off, nb))
        counts[action] += 1
        bytes_by[action] += nb
        cur_off = align_up(cur_off + nb, align)

    print(
        f"Plan: moe_t35={counts['moe_t35']} ({bytes_by['moe_t35']/1024**3:.2f} GiB) | "
        f"q6k={counts['q6k']} ({bytes_by['q6k']/1024**3:.2f} GiB) | "
        f"keep={counts['keep']} ({bytes_by['keep']/1024**3:.2f} GiB) | "
        f"total={cur_off/1024**3:.2f} GiB",
        flush=True,
    )

    ti_buf = bytearray()
    for t, action, out_tt, out_off, _ in plan:
        nb_name = t["name"].encode("utf-8")
        ti_buf += struct.pack("<Q", len(nb_name)) + nb_name
        ti_buf += struct.pack("<I", len(t["dims"]))
        ti_buf += struct.pack(f"<{len(t['dims'])}Q", *t["dims"])
        ti_buf += struct.pack("<IQ", out_tt, out_off)

    tmp_out = OUT + ".tmp"
    COPY_CHUNK = 16 * 1024 * 1024

    with open(IN_Q8, "rb") as fq8, open(IN_T35, "rb") as ft35, open(tmp_out, "wb") as fout:
        fout.write(hdr_q8)
        fout.write(ti_buf)
        pad0 = align_up(fout.tell(), align) - fout.tell()
        if pad0:
            fout.write(b"\x00" * pad0)

        q6_done = 0
        for t, action, out_tt, out_off, out_nb in plan:
            if action == "moe_t35":
                src = t35_map[t["name"]]
                ft35.seek(ds_t35 + src["offset"])
                rem = out_nb
                while rem > 0:
                    buf = ft35.read(min(COPY_CHUNK, rem))
                    assert buf
                    fout.write(buf)
                    rem -= len(buf)
            elif action == "q6k":
                K, M = t["dims"][0], t["dims"][1]
                q8_row = (K // 32) * 34
                fq8.seek(ds_q8 + t["offset"])
                cw = imat.get_colw(t["name"])
                if cw is not None and cw.ndim == 2:
                    cw = cw.mean(axis=0)
                rows_chunk = max(1, (8 * 1024 * 1024) // K)
                for r0 in range(0, M, rows_chunk):
                    R = min(rows_chunk, M - r0)
                    W = dequant_q8_0(fq8.read(R * q8_row), R, K)
                    fout.write(quantize_f32_to_q6k(W, cw))
                q6_done += 1
                if q6_done % 100 == 0 or t["name"] == "output.weight":
                    print(
                        f"  Q6_K [{q6_done}/{counts['q6k']}] {t['name']} ({M}x{K}) elapsed={time.time()-t0:.1f}s",
                        flush=True,
                    )
            else:
                fq8.seek(ds_q8 + t["offset"])
                rem = out_nb
                while rem > 0:
                    buf = fq8.read(min(COPY_CHUNK, rem))
                    assert buf
                    fout.write(buf)
                    rem -= len(buf)
            pad = align_up(out_nb, align) - out_nb
            if pad:
                fout.write(b"\x00" * pad)

    os.replace(tmp_out, OUT)
    if os.path.islink(OUT_S2) or os.path.exists(OUT_S2):
        os.remove(OUT_S2)
    os.symlink(S2_TGT, OUT_S2)
    print(f"SUCCESS! {OUT} ({os.path.getsize(OUT)/1024**3:.2f} GiB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
