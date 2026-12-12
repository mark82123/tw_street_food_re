"""Part 3 — CLIP-based Multimodal Representation。

    python -m food.embed                       # 用 config.CLIP_MODEL 建立全部向量
    python -m food.embed --model open_clip:ViT-B-32/openai

支援兩種後端：
  * Hugging Face 的 Chinese-CLIP（預設；中文 RoBERTa 文字塔 + ViT 影像塔）
  * open_clip（"open_clip:<架構>/<pretrained>"），用來和原版 OpenAI CLIP、多語 CLIP 做比較

所有向量皆 L2 正規化 → 內積即 cosine similarity。文字與圖片落在同一個空間，
所以「文字找圖」「圖找圖」「圖找文字」都只是同一個矩陣乘法。
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import config


def slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", model)


class ClipEncoder:
    def __init__(self, model_name: str | None = None, device: str | None = None):
        self.name = model_name or config.CLIP_MODEL
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        if self.name.startswith("open_clip:"):
            import open_clip
            arch, pretrained = self.name[len("open_clip:"):].split("/", 1)
            self.backend = "open_clip"
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(arch, pretrained=pretrained)
            self.tokenizer = open_clip.get_tokenizer(arch)
        else:
            from transformers import ChineseCLIPModel, ChineseCLIPProcessor
            self.backend = "chinese_clip"
            self.model = ChineseCLIPModel.from_pretrained(self.name)
            self.processor = ChineseCLIPProcessor.from_pretrained(self.name)
        self.model = self.model.to(self.device, self.dtype).eval()

    @torch.no_grad()
    def encode_texts(self, texts: list[str], batch: int = 64) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch):
            chunk = texts[i:i + batch]
            if self.backend == "open_clip":
                tok = self.tokenizer(chunk).to(self.device)
                f = self.model.encode_text(tok)
            else:
                tok = self.processor(text=chunk, padding=True, truncation=True, max_length=52,
                                     return_tensors="pt").to(self.device)
                # 與原始 Chinese-CLIP 一致：取 [CLS] 的 last_hidden_state 再過投影層
                h = self.model.text_model(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"],
                                          token_type_ids=tok.get("token_type_ids"))[0][:, 0, :]
                f = self.model.text_projection(h)
            f = torch.nn.functional.normalize(f.float(), dim=-1)
            out.append(f.cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1), dtype=np.float32)

    @torch.no_grad()
    def encode_images(self, images: list, batch: int = 32) -> np.ndarray:
        """images：PIL.Image 或檔案路徑。"""
        out = []
        for i in range(0, len(images), batch):
            chunk = [im if isinstance(im, Image.Image) else Image.open(im) for im in images[i:i + batch]]
            chunk = [im.convert("RGB") for im in chunk]
            if self.backend == "open_clip":
                px = torch.stack([self.preprocess(im) for im in chunk]).to(self.device, self.dtype)
                f = self.model.encode_image(px)
            else:
                px = self.processor(images=chunk, return_tensors="pt")["pixel_values"].to(self.device, self.dtype)
                f = self.model.get_image_features(pixel_values=px)
                if not torch.is_tensor(f):
                    f = f.pooler_output
            f = torch.nn.functional.normalize(f.float(), dim=-1)
            out.append(f.cpu().numpy())
        return np.concatenate(out)


def emb_dir(model: str | None = None) -> Path:
    return config.EMB_DIR / slug(model or config.CLIP_MODEL)


def build(model: str | None = None, recipes: list[dict] | None = None) -> Path:
    model = model or config.CLIP_MODEL
    recipes = recipes or json.loads(config.RECIPES.read_text(encoding="utf-8"))
    enc = ClipEncoder(model)
    print(f"模型 {model}（{enc.backend}, {enc.device}）；{len(recipes)} 篇食譜")
    img = enc.encode_images([config.IMG_DIR / r["image"] for r in recipes])
    # 每篇食譜有多句短文字 → 各自編碼後取平均再正規化
    flat, owner = [], []
    for i, r in enumerate(recipes):
        for t in r["clip_texts"]:
            flat.append(t)
            owner.append(i)
    tfeat = enc.encode_texts(flat)
    txt = np.zeros((len(recipes), tfeat.shape[1]), dtype=np.float32)
    np.add.at(txt, np.array(owner), tfeat)
    txt /= np.linalg.norm(txt, axis=1, keepdims=True) + 1e-9
    title = enc.encode_texts([r["title"] for r in recipes])
    d = emb_dir(model)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "image.npy", img.astype(np.float32))
    np.save(d / "text.npy", txt.astype(np.float32))
    np.save(d / "title.npy", title.astype(np.float32))
    (d / "meta.json").write_text(json.dumps({"model": model, "dim": int(img.shape[1]),
                                             "ids": [r["id"] for r in recipes]}, ensure_ascii=False))
    print(f"image {img.shape}、text {txt.shape} → {d}")
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    build(ap.parse_args().model)
