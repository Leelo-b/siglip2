"""Shared utilities for SigLIP 2 experiments on NCT-CRC-HE-100K / CRC-VAL-HE-7K."""
from __future__ import annotations

import math
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score

# 固定顺序，不要改：folder name -> id 全靠它
CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]

CLASS_FULL = {
    "ADI": "adipose tissue",
    "BACK": "background tissue",
    "DEB": "debris",
    "LYM": "lymphocytes",
    "MUC": "mucus",
    "MUS": "smooth muscle",
    "NORM": "normal colon mucosa",
    "STR": "cancer-associated stroma",
    "TUM": "colorectal adenocarcinoma epithelium",
}

CLASS_ABBR_TEXT = {
    "ADI": "adi",
    "BACK": "back",
    "DEB": "deb",
    "LYM": "lym",
    "MUC": "muc",
    "MUS": "mus",
    "NORM": "norm",
    "STR": "str",
    "TUM": "tum",
}

# 全部小写；{name} 处填 CLASS_FULL / CLASS_ABBR_TEXT 里的片段
TEMPLATES = [
    "a photo of {}",
    "a histopathology image of {}",
    "an h&e stained tissue image of {}",
    "a microscopic image of {} in colorectal tissue",
    "a colon tissue patch showing {}",
    "a pathology image showing {}",
]


def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _peak_rss_bytes():
    """进程历史峰值 RSS（字节）；无 resource 模块的平台返回 None。"""
    try:
        import resource
        v = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception:
        return None
    # Linux: KiB；macOS: bytes
    return v if sys.platform == "darwin" else v * 1024


def _fmt_hms(sec: float) -> str:
    sec = max(0, int(round(sec)))
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


class RunMeter:
    """一次实验的总耗时 + 峰值显存记录器。

    在 main() 最开头创建（早于模型加载），结束时调 finish()：
      - elapsed_sec / elapsed_hms：从创建到 finish 的墙钟耗时（含模型加载、训练、最终评测）
      - peak_alloc_gb：本进程 CUDA 分配峰值（torch.cuda.max_memory_allocated）
      - peak_reserved_gb：PyTorch 显存池峰值（max_memory_reserved，含碎片/缓存）
      - host_peak_rss_gb：进程主机内存峰值（需 resource 模块）
    CUDA 统计是“本进程峰值”，不是 nvidia-smi 的整卡占用（同卡别的进程不计入）。
    中途需要分段重置（如 finetune 每轮）用 reset_epoch_peak()，累计峰值不会丢。
    """

    def __init__(self, name: str = ""):
        self.name = name
        self.cuda = torch.cuda.is_available()
        self.gpu = None
        self._peak_alloc = 0.0
        self._peak_reserved = 0.0
        if self.cuda:
            try:
                self.gpu = torch.cuda.get_device_name(torch.cuda.current_device())
            except Exception:
                self.gpu = "cuda"
            torch.cuda.reset_peak_memory_stats()
        self.t0 = time.perf_counter()

    def sample(self) -> None:
        """把当前 CUDA 峰值并入累计峰值（下一次 reset 前必须先调）。"""
        if not self.cuda:
            return
        try:
            self._peak_alloc = max(self._peak_alloc, torch.cuda.max_memory_allocated() / 1e9)
            self._peak_reserved = max(self._peak_reserved, torch.cuda.max_memory_reserved() / 1e9)
        except Exception:
            pass

    def reset_epoch_peak(self) -> None:
        """分段统计用：先并入已累计峰值，再清零 CUDA 峰值统计。"""
        self.sample()
        if self.cuda:
            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass

    def elapsed(self) -> float:
        if self.cuda:
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        return time.perf_counter() - self.t0

    def summary(self) -> dict:
        self.sample()
        sec = self.elapsed()
        out = {"elapsed_sec": round(sec, 1), "elapsed_hms": _fmt_hms(sec)}
        if self.cuda:
            out["peak_alloc_gb"] = round(self._peak_alloc, 2)
            out["peak_reserved_gb"] = round(self._peak_reserved, 2)
            out["gpu"] = self.gpu
        rss = _peak_rss_bytes()
        if rss is not None:
            out["host_peak_rss_gb"] = round(rss / 1e9, 2)
        return out

    def finish(self) -> dict:
        """打印一行总账并返回 summary 字典（可直接写进结果 JSON 的 "run" 字段）。"""
        s = self.summary()
        parts = [f"elapsed={s['elapsed_sec']}s ({s['elapsed_hms']})"]
        if "peak_alloc_gb" in s:
            parts.append(f"peak_alloc={s['peak_alloc_gb']}GB")
            parts.append(f"peak_reserved={s['peak_reserved_gb']}GB")
        if "host_peak_rss_gb" in s:
            parts.append(f"host_peak_rss={s['host_peak_rss_gb']}GB")
        if s.get("gpu"):
            parts.append(f"gpu={s['gpu']}")
        tag = f"[{self.name}] " if self.name else ""
        print(tag + "[run] " + " | ".join(parts), flush=True)
        return s


def l2norm(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def compute_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(range(len(CLASSES)))
    rec = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "n": int(len(y_true)),
        "acc": float(accuracy_score(y_true, y_pred)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_class_recall": {CLASSES[i]: float(rec[i]) for i in labels},
        "per_class_support": {CLASSES[i]: int((y_true == i).sum()) for i in labels},
    }


def get_hidden_size(model) -> int:
    return int(model.config.vision_config.hidden_size)


def get_logit_params(model):
    """Return (scale, bias) for logits = scale * cos(img, txt) + bias.

    官方 SiglipModel / Siglip2Model 把 logit_scale 存成 log 空间（约 2.66），forward 里做 exp()。
    这里用 |v| < 5 做区分：小于 5 视为 log 空间；个别改动过的实现直接存 scale，就原样返回。
    最后仍建议跑一遍 check_env.py 看打印出来的 scale（B/16-224 约 14–16，bias 约 -10 上下）。
    """
    ls = getattr(model, "logit_scale", None)
    lb = getattr(model, "logit_bias", None)
    if ls is None:
        return 1.0 / 0.07, 0.0
    v = float(ls.detach().float().reshape(-1)[0])
    scale = math.exp(v) if abs(v) < 5.0 else v
    bias = float(lb.detach().float().reshape(-1)[0]) if lb is not None else 0.0
    return scale, bias


@torch.no_grad()
def build_text_prototypes(model, processor, device, label_style: str = "full", template_mode: str = "multi") -> torch.Tensor:
    """用冻结的文本塔把 9 个类别编码成 [9, D] 的 L2 归一化原型。

    label_style: full | abbrev
    template_mode: multi (全部模板平均后归一化) | single (只取 TEMPLATES[0]) | raw (只喂类别名本身)
    """
    names = [CLASS_FULL[c] if label_style == "full" else CLASS_ABBR_TEXT[c] for c in CLASSES]
    model_was_training = model.training
    model.eval()
    protos = []
    for name in names:
        if template_mode == "raw":
            texts = [name]
        elif template_mode == "single":
            texts = [TEMPLATES[0].format(name)]
        else:
            texts = [t.format(name) for t in TEMPLATES]
        enc = processor(text=texts, padding="max_length", truncation=True, max_length=64, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        emb = model.text_model(**enc).pooler_output
        emb = F.normalize(emb.float(), dim=-1)
        proto = F.normalize(emb.mean(dim=0), dim=-1)
        protos.append(proto)
    if model_was_training:
        model.train()
    return torch.stack(protos, dim=0)  # [C, D], float32, 已归一化


class TextPrototypeHead(nn.Module):
    """图像特征 -> 与冻结文本原型算余弦 -> s * cos + b，输出 9 类 logits。"""

    def __init__(self, prototypes: torch.Tensor, scale: float, bias: float):
        super().__init__()
        self.register_buffer("proto", prototypes.float())  # [C, D] 归一化
        self.log_scale = nn.Parameter(torch.tensor(math.log(max(float(scale), 1e-3)), dtype=torch.float32))
        self.bias = nn.Parameter(torch.tensor(float(bias), dtype=torch.float32))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        f = F.normalize(feats.float(), dim=-1)
        return self.log_scale.exp() * (f @ self.proto.T) + self.bias
