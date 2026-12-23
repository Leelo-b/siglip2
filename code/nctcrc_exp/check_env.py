"""Quick environment / model API smoke test. Run on each machine after env setup.

    python check_env.py --model google/siglip2-base-patch16-224
"""
from __future__ import annotations

import argparse

import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor, __version__ as tf_version

from common import RunMeter, get_logit_params


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="google/siglip2-base-patch16-224")
    args = p.parse_args()
    meter = RunMeter("check_env")

    print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0))
    print("transformers", tf_version)
    print("bf16 supported:", torch.cuda.is_bf16_supported())

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model, torch_dtype=torch.bfloat16).to("cuda").eval()
    print("processor:", type(processor).__name__, "| model:", type(model).__name__)

    img = Image.new("RGB", (224, 224), (180, 120, 140))
    enc_i = processor(images=[img], return_tensors="pt").to("cuda")
    print("image keys:", list(enc_i.keys()), {k: tuple(v.shape) for k, v in enc_i.items()})
    with torch.no_grad():
        pooled = model.vision_model(**enc_i).pooler_output
    print("vision pooled:", tuple(pooled.shape), pooled.dtype)

    enc_t = processor(text=["a photo of adipose tissue"], padding="max_length", truncation=True,
                      max_length=64, return_tensors="pt").to("cuda")
    with torch.no_grad():
        tp = model.text_model(**enc_t).pooler_output
    print("text pooled:", tuple(tp.shape), tp.dtype)

    s, b = get_logit_params(model)
    print(f"logit params -> scale={s:.3f} bias={b:.3f} (B/16-224 约 scale 14–16, bias 约 -10 上下)")

    # 对照官方 logits_per_image，确认 scale/bias 解读正确
    full = processor(images=[img], text=["a photo of adipose tissue", "a photo of debris"],
                     padding="max_length", truncation=True, max_length=64, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model(**full)
    manual = s * (torch.nn.functional.normalize(pooled.float(), dim=-1)
                  @ torch.nn.functional.normalize(tp.float(), dim=-1).T) + b
    print("official logits_per_image[0,0]:", round(float(out.logits_per_image[0, 0]), 3),
          "manual:", round(float(manual[0, 0]), 3))
    meter.finish()
    print("OK")


if __name__ == "__main__":
    main()
