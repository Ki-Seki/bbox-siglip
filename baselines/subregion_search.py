"""Sub-region Search with a 3x3 grid, the training-free baseline of the paper, on WhatWhereBench or SPEC.

    python baselines/subregion_search.py [--model google/siglip2-base-patch16-naflex] [--splits coco_test ...] [--out DIR]
    python baselines/subregion_search.py --spec DIR/absolute_spatial

The method, as Jackl et al. (SISAP 2025) and Kloda et al. (Information Systems 2026) state it: every gallery image is
cut into a 3x3 grid; each cell is enlarged by 15% of the frame (the 2026 paper's best setting), border cells inwards
only and inner cells by half the amount on each side, so the nine cells have the same size; each cell is encoded on
its own by the image encoder of an off-the-shelf SigLIP2. A query is a description and a box: the cells with any
overlap with the box are the candidates, and the image's score is the highest text-cell similarity among them. Nine
vectors are stored per image and nothing is trained.

On SPEC the description is the object's name and the box is the 3x3 cell (as bbox_siglip.spec does for BBox-SigLIP).
From an image to its box, all nine boxes share one text, so exact ties happen (the centre box overlaps every cell);
a tie among k boxes counts 1/k.
"""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from bbox_siglip.encode import encode_images, encode_queries, load
from bbox_siglip.evaluate import SPLITS, batches, dataset_root, run
from bbox_siglip.spec import cell_box, read_spec

OVERLAP = 0.15


def cells(overlap=OVERLAP):
    """The nine cells, row by row, as (x0, y0, x1, y1) in 0-1."""
    spans = [(0.0, 1 / 3 + overlap), (1 / 3 - overlap / 2, 2 / 3 + overlap / 2), (2 / 3 - overlap, 1.0)]
    return [(x0, y0, x1, y1) for y0, y1 in spans for x0, x1 in spans]


def encode_cells(model, processor, images):
    """[image, 9, d]: each image's nine cell crops, eight images at a time."""
    vectors = []
    for batch in batches(images, 8):
        crops = []
        for image in batch:
            w, h = image.size
            crops += [
                image.crop((round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h))) for x0, y0, x1, y1 in cells()
            ]
        vectors.append(encode_images(model, processor, crops, batch_size=len(crops)).view(len(batch), 9, -1))
    return torch.cat(vectors)


def candidates(boxes, device):
    """[9, box]: which cells overlap each box. Boxes are in thousandths of the frame."""
    c = torch.tensor(cells(), device=device)
    b = torch.tensor(boxes, dtype=torch.float32, device=device) / 1000
    return (torch.minimum(c[:, None, 2], b[None, :, 2]) > torch.maximum(c[:, None, 0], b[None, :, 0])) & (
        torch.minimum(c[:, None, 3], b[None, :, 3]) > torch.maximum(c[:, None, 1], b[None, :, 1])
    )


def grid_scores(gallery, text, hit):
    """[image, query]: the best candidate cell of each image for each query. gallery [image, 9, d], text [query, d]."""
    score = torch.empty(len(gallery), len(text), device=gallery.device)
    for s in range(0, len(text), 64):
        sim = torch.einsum("ncd,pd->ncp", gallery, text[s : s + 64])
        score[:, s : s + 64] = sim.masked_fill(~hit[None, :, s : s + 64], float("-inf")).max(1).values
    return score


def spec(model, processor, folder):
    """Top-1 accuracy among nine on SPEC's absolute-position test, in both directions."""
    names, paths = read_spec(folder)
    emb = encode_cells(model, processor, (Image.open(Path(folder) / p) for p in paths)).view(len(names), 9, 9, -1)
    text = encode_queries(model, processor, list(names.values()), [cell_box(0)] * len(names), "text")
    sim = torch.einsum("nicd,nd->nic", emb, text)  # [case, image, grid cell]
    hit = candidates([cell_box(i) for i in range(9)], sim.device)  # [grid cell, box]
    score = sim[:, :, :, None].masked_fill(~hit[None, None], float("-inf")).max(2).values  # [case, image, box]
    right = torch.arange(9, device=sim.device).repeat(len(names))

    def accuracy(s):  # [n, 9]; a tie among k counts 1/k
        tied = s == s.max(1, keepdim=True).values
        return float((tied[torch.arange(len(right)), right].float() / tied.sum(1)).mean())

    return {
        "image_to_text": accuracy(score.reshape(-1, 9)),
        "text_to_image": accuracy(score.transpose(1, 2).reshape(-1, 9)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="google/siglip2-base-patch16-naflex")
    ap.add_argument("--splits", nargs="+", default=SPLITS)
    ap.add_argument("--data", help="folder of WhatWhereBench; downloaded from the Hub when not given")
    ap.add_argument("--out", help="folder for the score matrices and ndcg.json")
    ap.add_argument("--spec", help="SPEC's absolute_spatial folder: run SPEC instead of WhatWhereBench")
    a = ap.parse_args()
    model, processor = load(a.model)
    if a.spec:
        print(json.dumps(spec(model, processor, a.spec)))
        return

    def encode_parts(gallery, texts, boxes):
        return grid_scores(
            gallery, encode_queries(model, processor, texts, boxes, "text"), candidates(boxes, gallery.device)
        )

    run(lambda images: encode_cells(model, processor, images), encode_parts, dataset_root(a.data), a.splits, a.out)


if __name__ == "__main__":
    main()
