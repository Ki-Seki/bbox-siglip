# BBox-SigLIP

Find images by what is in them and where. A query is a description plus a box, and the gallery stores one vector per image, as with SigLIP, so the usual nearest-neighbour indexes work unchanged.

BBox-SigLIP is SigLIP2 base with a small box encoder on the query side (1.5M parameters, 0.4% of the model).

| nDCG@10 on [WhatWhereBench](https://huggingface.co/datasets/Ki-Seki/WhatWhereBench) | Flickr30k val | Flickr30k test | COCO val | COCO test | Mix val | Mix test | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| SigLIP2 base | 0.297 | 0.272 | 0.280 | 0.280 | 0.323 | 0.344 | 0.300 |
| Sub-region Search | 0.428 | 0.398 | 0.410 | 0.412 | 0.415 | 0.436 | 0.417 |
| **BBox-SigLIP** | **0.589** | **0.601** | **0.590** | **0.580** | **0.630** | **0.608** | **0.600** |

## Use

The model runs with `transformers` alone:

```python
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

model = AutoModel.from_pretrained("Ki-Seki/BBox-SigLIP", trust_remote_code=True)
processor = AutoProcessor.from_pretrained("Ki-Seki/BBox-SigLIP")

images = processor(images=[Image.open("a.jpg"), Image.open("b.jpg")], max_num_patches=1024, return_tensors="pt")
texts = processor(text=["a dog lying on the grass"], padding="max_length", return_tensors="pt")
boxes = torch.tensor([[500, 612, 765, 898]])  # x1, y1, x2, y2 in thousandths of the image's width and height

with torch.no_grad():
    scores = model.encode_queries(**texts, boxes=boxes) @ model.encode_images(**images).T
```

The box above is in the lower right of the frame. An image is encoded whole, with no box. Both encoders were fine-tuned, so encode the gallery with this model, not with SigLIP2.

## Evaluate

```bash
pip install "bbox-siglip[data]"
python -m bbox_siglip.evaluate --model Ki-Seki/BBox-SigLIP
python -m bbox_siglip.spec --model Ki-Seki/BBox-SigLIP --data SPEC/absolute_spatial
```

The first command scores the six galleries of WhatWhereBench, which it downloads from the Hub. The second needs `absolute_spatial/` from the `data.zip` of [SPEC](https://huggingface.co/datasets/wjpoom/SPEC).

## Train

```bash
torchrun --nproc_per_node 8 -m bbox_siglip.train --data Ki-Seki/bbox-siglip-train-examples --out runs/bbox-siglip
python -m bbox_siglip.evaluate --model runs/bbox-siglip/checkpoint-200000
```

The defaults are the settings BBox-SigLIP was trained with: 8 GPUs, 256 images a step, 200,000 steps. Training data is Parquet files of annotated images in the format of [`Ki-Seki/bbox-siglip-train-examples`](https://huggingface.co/datasets/Ki-Seki/bbox-siglip-train-examples), 100 images of the training set: enough to run the code, not to train a model. [`bbox_siglip/data.py`](https://github.com/Ki-Seki/bbox-siglip/blob/main/bbox_siglip/data.py) turns an annotation into queries, and [`bbox_siglip/train.py`](https://github.com/Ki-Seki/bbox-siglip/blob/main/bbox_siglip/train.py) has the loss.

## More

- [`baselines/`](https://github.com/Ki-Seki/bbox-siglip/tree/main/baselines): Sub-region Search, the training-free baseline, on both benchmarks
