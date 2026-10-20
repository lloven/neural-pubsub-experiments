"""Export an encoder classifier to int8 ONNX (laptop only, once per model).

Steps: load the Hugging Face sequence-classification model, export it to ONNX
with dynamic batch and sequence axes, apply ``quantize_dynamic`` (int8
weights), and write ``<out>.sha256``, the value ``deploy/models.yaml`` pins.
The export tools (torch, transformers) are not runtime requirements; the VMs
receive the int8 file and check its sha256.

Usage::

    python -m scripts.export_onnx_int8 --model <hf model id or dir> \\
        --out models/<name>.int8.onnx [--max-length 512]
"""

from __future__ import annotations

import argparse
from pathlib import Path


def quantize_and_hash(fp32_path, out_path) -> str:
    """int8 dynamic quantization of ``fp32_path``; writes ``<out>.sha256``."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    from src.inference.server import sha256_file

    out_path = Path(out_path)
    quantize_dynamic(str(fp32_path), str(out_path), weight_type=QuantType.QInt8)
    sha = sha256_file(out_path)
    Path(f"{out_path}.sha256").write_text(f"{sha}  {out_path.name}\n")
    return sha


def export_fp32(model_id: str, fp32_path, max_length: int) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(model_id).eval()
    ids = torch.ones((1, max_length), dtype=torch.long)
    axes = {0: "batch", 1: "seq"}
    torch.onnx.export(
        model, (ids, torch.ones_like(ids)), str(fp32_path),
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": axes, "attention_mask": axes,
                      "logits": {0: "batch"}},
        opset_version=17)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-length", type=int, default=512)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fp32 = out.with_suffix(".fp32.onnx")
    export_fp32(args.model, fp32, args.max_length)
    sha = quantize_and_hash(fp32, out)
    fp32.unlink()
    print(f"{out}: sha256 {sha}")


if __name__ == "__main__":
    main()
