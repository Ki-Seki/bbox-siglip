"""nDCG@10 of a model on WhatWhereBench.

    python -m bbox_siglip.evaluate --model Ki-Seki/BBox-SigLIP [--query box|json|text] [--splits coco_test ...] [--out DIR]

Every gallery image is encoded once, with no box; every part of a query (a description and a box) is one query
vector; a query scores an image by the mean of its parts' cosine similarities. The grades and the nDCG@10 code are
the dataset's own (`ndcg.py` in https://huggingface.co/datasets/Ki-Seki/WhatWhereBench). With --out, the score
matrix of each split is saved as DIR/<split>.npy, [query, gallery image], which `ndcg.py` scores again.

The reported numbers were computed with transformers 5.27.1 on one GPU; other versions resize images slightly
differently and move a gallery's score by up to 0.003.
"""

import argparse
import importlib.util
import io
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .encode import encode_images, encode_queries, load, query_kind

DATASET = "Ki-Seki/WhatWhereBench"
SPLITS = ["flickr30k_val", "flickr30k_test", "coco_val", "coco_test", "mix_val", "mix_test"]


def dataset_root(path=None):
    """The folder of the benchmark: `path`, or a download of the dataset from the Hub."""
    if path:
        return Path(path)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(DATASET, repo_type="dataset"))


def ndcg_module(root):
    spec = importlib.util.spec_from_file_location("ndcg", root / "ndcg.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gallery_images(root, split):
    """The gallery's images as PIL images, in order."""
    import pyarrow.parquet as pq

    for file in sorted((root / "gallery").glob(f"{split}*.parquet")):
        for rows in pq.ParquetFile(file).iter_batches(batch_size=64, columns=["image"]):
            for row in rows.column("image").to_pylist():
                yield Image.open(io.BytesIO(row["bytes"]))


def batches(items, size):
    batch = []
    for item in items:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def score_split(encode_gallery, encode_parts, root, split, ndcg):
    """(nDCG@10 per query, score matrix [query, gallery image]) of one split.

    encode_gallery(PIL images, in order) -> what encode_parts needs of the gallery;
    encode_parts(gallery, texts, boxes) -> [image, part] similarities.
    """
    queries = ndcg.column(root, "queries", split, "query_id")
    parts = ndcg.column(root, "queries", split, "parts")
    images = ndcg.column(root, "gallery", split, "image_id")
    owner = np.array([k for k, p in enumerate(parts) for _ in p])
    texts = [part["text"] for p in parts for part in p]
    boxes = [part["box"] for p in parts for part in p]
    gallery = encode_gallery(gallery_images(root, split))
    # Half precision per part, then the mean over a query's parts: the arithmetic of the published scores.
    by_part = encode_parts(gallery, texts, boxes).cpu().numpy().astype(np.float16).astype(np.float32)
    scores = np.stack([by_part[:, owner == k].mean(1) for k in range(len(queries))])
    assert scores.shape == (len(queries), len(images))
    qrels = zip(*(ndcg.column(root, "qrels", split, c) for c in ("query_id", "image_id", "grade")))
    return ndcg.ndcg_at_10(scores, queries, images, qrels), scores


def run(encode_gallery, encode_parts, root, splits, out=None):
    """Score the splits, print one line each and the mean, and return {split: nDCG@10}."""
    ndcg = ndcg_module(root)
    result = {}
    for split in splits:
        per_query, scores = score_split(encode_gallery, encode_parts, root, split, ndcg)
        result[split] = float(per_query.mean())
        print(f"{split}: nDCG@10 {result[split]:.4f} over {len(per_query)} queries", flush=True)
        if out:
            os.makedirs(out, exist_ok=True)
            np.save(os.path.join(out, f"{split}.npy"), scores)
    if len(splits) > 1:
        print(f"mean of {len(splits)} splits: {np.mean(list(result.values())):.4f}")
    if out:
        with open(os.path.join(out, "ndcg.json"), "w") as f:
            json.dump(result, f, indent=1)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="Hub repository or folder: BBox-SigLIP or a SigLIP2 model")
    ap.add_argument("--query", choices=["box", "json", "text"], help="what the model reads (see bbox_siglip.encode)")
    ap.add_argument("--splits", nargs="+", default=SPLITS)
    ap.add_argument("--data", help="folder of the benchmark; downloaded from the Hub when not given")
    ap.add_argument("--out", help="folder for the score matrices and ndcg.json")
    a = ap.parse_args()
    model, processor = load(a.model)
    kind = query_kind(model, a.query)

    def encode_gallery(images):
        return torch.cat([encode_images(model, processor, batch) for batch in batches(images, 32)])

    def encode_parts(gallery, texts, boxes):
        return gallery @ encode_queries(model, processor, texts, boxes, kind).T

    run(encode_gallery, encode_parts, dataset_root(a.data), a.splits, a.out)


if __name__ == "__main__":
    main()
