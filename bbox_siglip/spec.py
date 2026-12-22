"""SPEC's absolute-position test (Peng et al., CVPR 2024): top-1 accuracy among nine, in both directions.

    python -m bbox_siglip.spec --model Ki-Seki/BBox-SigLIP --data DIR/absolute_spatial [--query box|json|text]

DIR/absolute_spatial comes from SPEC's data.zip (https://huggingface.co/datasets/wjpoom/SPEC): image2text.json,
text2image.json and <case>/<i>.jpg, 500 cases of nine images each; image i has the object in cell i of a 3x3 grid
(row i // 3, column i % 3).

SPEC states the position in a sentence. A model that reads a box gets the cell as the box and the object's name as
the description; a plain SigLIP2 model (--query text) reads SPEC's own sentences, as in the SPEC paper.
image_to_text: one image and the nine candidates of its case; text_to_image: one query and the nine images.
"""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from .encode import encode_images, encode_queries, load, query_kind
from .evaluate import batches

EDGES = [0, 333, 667, 1000]
FULL = [0, 0, 1000, 1000]


def cell_box(i):
    """Cell i of the 3x3 grid as a box in thousandths of the frame."""
    row, col = divmod(i, 3)
    return [EDGES[col], EDGES[row], EDGES[col + 1], EDGES[row + 1]]


def read_spec(folder, sentences=False):
    """({case: object name, or its nine sentences}, image paths case by case), after checking the files' layout."""
    folder = Path(folder)
    i2t = json.loads((folder / "image2text.json").read_text())
    t2i = json.loads((folder / "text2image.json").read_text())
    cases = {}
    for r in i2t:
        case = r["query"].split("/")[0]
        assert r["query"] == f"{case}/{r['label']}.jpg"
        # The object's name: the words the nine sentences of a case share at their start.
        common = []
        for words in zip(*[k.split() for k in r["keys"]]):
            if len(set(words)) > 1:
                break
            common.append(words[0])
        if common and common[0] == "the":
            common = common[1:]
        if common and common[-1] in ("is", "occupies", "sits", "appears", "can", "lies"):
            common = common[:-1]
        cases.setdefault(case, r["keys"] if sentences else " ".join(common))
    for r in t2i:
        case = r["keys"][0].split("/")[0]
        assert r["keys"] == [f"{case}/{i}.jpg" for i in range(9)]
    assert all(cases.values()) and len(i2t) == len(t2i) == 9 * len(cases)
    return cases, [f"{case}/{i}.jpg" for case in cases for i in range(9)]


def evaluate(model, processor, folder, kind):
    plain = kind == "text"
    cases, paths = read_spec(folder, sentences=plain)
    order = sorted(paths)  # images are encoded in sorted order, 32 at a time, then put back case by case
    images = (Image.open(Path(folder) / p) for p in order)
    vectors = torch.cat([encode_images(model, processor, b) for b in batches(images, 32)])
    index = {p: k for k, p in enumerate(order)}
    img = vectors[[index[p] for p in paths]].view(len(cases), 9, -1)
    if plain:
        texts, boxes = [s for nine in cases.values() for s in nine], [FULL] * (9 * len(cases))
    else:
        texts, boxes = [name for name in cases.values() for _ in range(9)], [cell_box(i) for i in range(9)] * len(cases)
    text = encode_queries(model, processor, texts, boxes, kind).view(len(cases), 9, -1)
    sim = torch.einsum("nid,nqd->niq", img, text)  # [case, image, query]
    right = torch.arange(9, device=sim.device)
    return {
        "image_to_text": float((sim.argmax(2) == right).float().mean()),
        "text_to_image": float((sim.argmax(1) == right).float().mean()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="SPEC's absolute_spatial folder")
    ap.add_argument("--query", choices=["box", "json", "text"], help="what the model reads (see bbox_siglip.encode)")
    a = ap.parse_args()
    model, processor = load(a.model)
    print(json.dumps(evaluate(model, processor, a.data, query_kind(model, a.query))))


if __name__ == "__main__":
    main()
