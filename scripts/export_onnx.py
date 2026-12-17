"""Export a fine-tuned Whisper checkpoint to the ONNX layout transformers.js (v3) loads.

usage: python scripts/export_onnx.py exp/small-v1/best dist/mn-whisper-small

Output:
  dist/NAME/{config,generation_config,preprocessor_config,tokenizer*,...}.json
  dist/NAME/onnx/encoder_model{,_fp16,_quantized,_q4}.onnx
  dist/NAME/onnx/decoder_model_merged{,_fp16,_quantized,_q4}.onnx
transformers.js dtype names: fp32 -> "", fp16 -> _fp16, q8 -> _quantized, q4 -> _q4.
"""
import json, shutil, sys, tempfile
from pathlib import Path

import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from optimum.exporters.onnx import main_export

def untie_lm_head(m):
    """proj_out is Transpose(embed_tokens) inside the merged decoder's If branches, which the 4-bit
    quantiser cannot see as a constant. Give it its own (transposed) initializer so it gets 4-bit
    weights, while the embedding Gather gets 8-bit weights below."""
    import numpy as np
    from onnx import numpy_helper
    inits = {i.name: i for i in m.graph.initializer}
    emb = next((n for n in inits if "embed_tokens" in n), None)
    if emb is None:
        return m
    new = emb + "_T"
    added = False

    def walk(g):
        nonlocal added
        for n in list(g.node):
            if n.op_type == "Transpose" and n.input[0] == emb:
                out = n.output[0]
                g.node.remove(n)
                for k in g.node:
                    for i, x in enumerate(k.input):
                        if x == out:
                            k.input[i] = new
                if not added:
                    w = numpy_helper.to_array(inits[emb]).T.copy()
                    m.graph.initializer.append(numpy_helper.from_array(np.ascontiguousarray(w), new))
                    added = True
            for a in n.attribute:
                if a.type == onnx.AttributeProto.GRAPH:
                    walk(a.g)
    walk(m.graph)
    return m


src, dst = Path(sys.argv[1]), Path(sys.argv[2])
only = sys.argv[3].split(",") if len(sys.argv) > 3 else ["fp32", "fp16", "q8", "q4"]
(dst / "onnx").mkdir(parents=True, exist_ok=True)

with tempfile.TemporaryDirectory() as tmp:
    main_export(str(src), output=tmp, task="automatic-speech-recognition-with-past", opset=17,
                device="cpu", do_validation=False)
    for f in Path(tmp).iterdir():
        if f.suffix == ".json" or f.name in ("vocab.json", "merges.txt", "normalizer.json"):
            shutil.copy(f, dst / f.name)
    for name in ["encoder_model", "decoder_model_merged"]:
        fp32 = dst / f"onnx/{name}.onnx"
        m = onnx.load(f"{tmp}/{name}.onnx", load_external_data=True)
        # transformers.js fetches one file per graph: keep weights inline when < 2 GB
        onnx.save(m, str(fp32), save_as_external_data=False)
        if "fp16" in only:
            from onnxruntime.transformers.float16 import convert_float_to_float16
            m16 = convert_float_to_float16(onnx.load(str(fp32)), keep_io_types=True,
                                           disable_shape_infer=True)
            onnx.save(m16, str(dst / f"onnx/{name}_fp16.onnx"))
        if "q8" in only:  # 8-bit dynamic quantisation (MatMul, Gather, Conv, ...)
            quantize_dynamic(str(fp32), str(dst / f"onnx/{name}_quantized.onnx"),
                             weight_type=QuantType.QUInt8,  # all supported ops incl. Gather (embeddings)
                             extra_options={"EnableSubgraph": True})
        if "q4" in only:  # 4-bit block-wise MatMulNBits (WASM and WebGPU) + 8-bit embedding
            q = MatMulNBitsQuantizer(untie_lm_head(onnx.load(str(fp32))), block_size=32, is_symmetric=True)
            q.process()
            tmp4 = Path(tmp) / f"{name}_q4tmp.onnx"
            onnx.save(q.model.model, str(tmp4))
            # the token embedding (Gather, ~40% of the decoder) gets 8-bit weights
            quantize_dynamic(str(tmp4), str(dst / f"onnx/{name}_q4.onnx"), weight_type=QuantType.QUInt8,
                             op_types_to_quantize=["Gather"], extra_options={"EnableSubgraph": True})

# transformers.js reads the Mongolian language token from generation_config.json
g = json.load(open(dst / "generation_config.json"))
g["forced_decoder_ids"] = None
json.dump(g, open(dst / "generation_config.json", "w"), indent=2)
for f in sorted((dst / "onnx").iterdir()):
    print(f"{f.stat().st_size / 2**20:8.1f} MiB  {f.name}")

# index of exported models for the demo page (web/models -> dist)
idx_p = dst.parent / "models.json"
idx = [m for m in (json.load(open(idx_p)) if idx_p.exists() else []) if m["name"] != dst.name]
names = {"": "fp32", "_fp16": "fp16", "_quantized": "q8", "_q4": "q4"}
sizes = {}
for f in (dst / "onnx").iterdir():
    for graph in ["encoder_model", "decoder_model_merged"]:
        suf = f.stem[len(graph):]
        if f.stem.startswith(graph) and suf in names:
            sizes[f"{graph}:{names[suf]}"] = f.stat().st_size
idx.append({"name": dst.name, "sizes": sizes})
json.dump(sorted(idx, key=lambda m: m["name"]), open(idx_p, "w"), indent=1)
