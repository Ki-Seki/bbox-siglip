"""Load a model and encode images and queries the way the reported scores were computed.

Images: the pixels as stored, transparent areas on white, at most 1,024 NaFlex patches. Queries: lowercase text
padded to the model's text length; a longer description is an error and is never truncated. On a GPU the forward
pass runs in bfloat16.

Three kinds of query, by what the model reads:
  box    BBox-SigLIP: the description as text and the box through the box encoder
  json   a SigLIP2 model trained on JSON text: description and box written as one JSON string
  text   a plain SigLIP2 model: the description alone, the box is not used
"""

import json

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoConfig, AutoProcessor, Siglip2Model

from .modeling_bbox_siglip import BBoxSiglipModel, _pooled

PATCHES = 1024


def load(name, device=None):
    """(model, processor) of a Hub repository or a folder. Without `device`: the GPU when there is one."""
    config = AutoConfig.from_pretrained(name)
    cls = BBoxSiglipModel if "BBoxSiglipModel" in (config.architectures or []) else Siglip2Model
    model = cls.from_pretrained(name).to(device or ("cuda" if torch.cuda.is_available() else "cpu")).eval()
    return model, AutoProcessor.from_pretrained(name)


def query_kind(model, kind=None):
    """`kind` if given, else box for BBox-SigLIP and text for a plain SigLIP2 model."""
    return kind or ("box" if isinstance(model, BBoxSiglipModel) else "text")


def json_query(text, box):
    """A description and a box as the JSON text the control models were trained on."""
    return json.dumps({"bbox": [int(v) for v in box], "description": text}, ensure_ascii=False, separators=(",", ":"))


def rgb_on_white(image):
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        return Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
    return image.convert("RGB")


def _autocast(model):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=model.device.type == "cuda")


@torch.inference_mode()
def encode_images(model, processor, images, batch_size=32):
    """One unit vector per PIL image, [N, d]."""
    vectors = []
    for i in range(0, len(images), batch_size):
        batch = [rgb_on_white(image) for image in images[i : i + batch_size]]
        pixels = processor.image_processor(images=batch, max_num_patches=PATCHES, return_tensors="pt")
        with _autocast(model):
            out = model.get_image_features(**{k: v.to(model.device) for k, v in pixels.items()})
        vectors.append(F.normalize(_pooled(out).float(), dim=-1))
    return torch.cat(vectors)


@torch.inference_mode()
def encode_queries(model, processor, texts, boxes, kind=None, batch_size=256):
    """One unit vector per query, [N, d]. A box is [x1, y1, x2, y2] in thousandths of the image's width and height."""
    kind = query_kind(model, kind)
    length = model.config.text_config.max_position_embeddings
    if kind == "json":
        texts = [json_query(text, box) for text, box in zip(texts, boxes)]
    texts = [text.lower() for text in texts]
    vectors = []
    for i in range(0, len(texts), batch_size):
        tokens = processor.tokenizer(
            texts[i : i + batch_size], padding="max_length", max_length=length, truncation=False, return_tensors="pt"
        )
        if tokens["input_ids"].shape[1] != length:
            raise ValueError(f"a query is longer than {length} tokens")
        ids = tokens["input_ids"].to(model.device)
        with _autocast(model):
            if kind == "box":
                vectors.append(model.encode_queries(ids, torch.tensor(boxes[i : i + batch_size])))
            else:
                vectors.append(F.normalize(_pooled(model.get_text_features(input_ids=ids)).float(), dim=-1))
    return torch.cat(vectors)
