"""Training queries from annotated images.

A training image comes with its elements: a label such as "<flower head 1>", a tight box (x1, y1, x2, y2 in
thousandths of the image's width and height) and a description. Each time an image is drawn, four of its elements
become queries. A query is a window, the tight box or a wider box around it, and the description in one of four
styles. The first two queries also get a moved window: the same description with a window of the same size placed
elsewhere in the image, which the image must not match.

Training data is Parquet files with the columns `image` and `elements` (label, bbox, desc) of
https://huggingface.co/datasets/Ki-Seki/bbox-siglip-train-examples.
"""

import collections
import io
import math
import random
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .encode import PATCHES, rgb_on_white

STYLES = ("full", "first_sentence", "keywords2", "keywords3", "label")
ODDS = (0.25, 0.30, 0.20, 0.15, 0.10)
# words that say nothing about the thing itself, left out of keywords
FILLER = set(
    "a an the this that these those it its his her their there is are was were be been being has have had with "
    "without of and or to in on at by for from as into onto through along across over under than very more most "
    "quite rather also while which who whose where when each other another one two three four five first second "
    "large small visible detailed details detail featuring features feature showing shows show appears appear "
    "rendered rendering depicts depicted displaying display positioned situated located consists consisting creates "
    "creating gives giving provides providing forms forming serves serving presents presenting maintaining "
    "maintains making made lies lying sits sitting stands standing rests resting surface surfaces shape shaped image "
    "scene background foreground".split()
)
COLORS = set(
    "red orange yellow green blue purple pink brown black white grey gray golden silver gold beige cream turquoise "
    "teal violet burgundy navy cyan magenta ivory".split()
)


def concept_words(label):
    """The words of a label that name the thing: "<flower head 1>" gives ["flower", "head"], "<lips 1>" ["lip"].

    Two elements of an image that share a concept word count as the same kind of thing.
    """
    stop = {"a", "an", "the", "of", "and", "with", "in", "on", "part", "group", "unit"}
    words = re.findall(r"[a-z]+", label.lower())
    return sorted({w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in stop})


def _words(text):
    return re.findall(r"[a-z]+(?:-[a-z]+)*", text.lower())


def _singular(word):
    irregular = dict(men="man", women="woman", children="child", people="person", puppies="puppy", buses="bus")
    return irregular.get(word, word[:-1] if len(word) > 3 and word.endswith("s") else word)


def label_words(element):
    """The label without its number and filler words: "<flower head 1>" gives ["flower", "head"]."""
    words = [w for w in _words(element["label"]) if w not in FILLER and w not in {"i", "unit", "group", "part"}]
    return words or concept_words(element["label"])


def first_sentence(text):
    return re.split(r"(?<=[.!?。！？])\s+", text.strip(), maxsplit=1)[0].strip() or text.strip()


def keywords(element, count):
    """`count` words of the description, in their order there.

    A word of the label that the description uses comes first, so that the thing itself is named; the rest are the
    most frequent words, colours before others, earlier before later.
    """
    words = [w for w in _words(element["desc"]) if w not in FILLER]
    if not words:
        return " ".join(label_words(element)[:count]) or element["desc"]
    frequency = collections.Counter(_singular(w) for w in words)
    first, original = {}, {}
    for i, word in enumerate(words):
        first.setdefault(_singular(word), i)
        original.setdefault(_singular(word), word)
    named = [w for w in map(_singular, label_words(element)) if w in first and w not in COLORS]
    selected = named[-1:]
    for word in sorted(first, key=lambda w: (-frequency[w], w not in COLORS, first[w])):
        if word not in selected:
            selected.append(word)
        if len(selected) >= count:
            break
    return " ".join(original[w] for w in sorted(selected, key=first.get))


def describe(element, style):
    """The description of an element in one of the STYLES."""
    if style == "full":
        return element["desc"]
    if style == "first_sentence":
        return first_sentence(element["desc"])
    if style == "label":
        return " ".join(label_words(element)) or first_sentence(element["desc"])
    return keywords(element, int(style[-1]))


def usable(elements):
    """(the elements a query can be made from, every element's box and concept words).

    A query needs a description and a label with a concept word; elements with the same box and the same concept
    words count once.
    """
    regions = [{"bbox": list(e["bbox"]), "words": concept_words(e["label"])} for e in elements]
    kept, seen = [], set()
    for element, region in zip(elements, regions):
        key = (tuple(region["bbox"]), tuple(region["words"]))
        if element["desc"].strip() and region["words"] and key not in seen:
            seen.add(key)
            kept.append({**region, "label": element["label"], "desc": element["desc"].strip()})
    return kept, regions


def widen(box, rng):
    """The window of a query: the tight box one time in three, else a box 5 to 90% wider and taller that contains it."""
    if rng.random() < 1 / 3:
        return list(box)
    x0, y0, x1, y1 = box
    growth = rng.uniform(0.05, 0.35) if rng.random() < 0.6 else rng.uniform(0.35, 0.9)
    extra_w, extra_h = (x1 - x0) * growth, (y1 - y0) * growth
    left, top = rng.random() * extra_w, rng.random() * extra_h
    window = [
        max(0, math.floor(x0 - left)),
        max(0, math.floor(y0 - top)),
        min(1000, math.ceil(x1 + extra_w - left)),
        min(1000, math.ceil(y1 + extra_h - top)),
    ]
    # a window over most of the image no longer says where the thing is
    return list(box) if (window[2] - window[0]) * (window[3] - window[1]) > 850000 else window


def move(window, forbidden, rng):
    """A window of the same size that touches none of the forbidden boxes, or None after 48 random tries."""
    w, h = window[2] - window[0], window[3] - window[1]
    for _ in range(48):
        x, y = rng.randint(0, 1000 - w), rng.randint(0, 1000 - h)
        if all(min(x + w, b[2]) <= max(x, b[0]) or min(y + h, b[3]) <= max(y, b[1]) for b in forbidden):
            return [x, y, x + w, y + h]
    return None


def make_queries(elements, rng):
    """The queries of one draw of an image, [{"text", "box", "moved"}]: four with their own windows, then the moved
    windows of the first two. Empty for an image with fewer than two usable elements.

    A moved window stays off the element's tight box and off every element of the same kind; when no such place is
    found, the query gets none.
    """
    kept, regions = usable(elements)
    if len(kept) < 2:
        return []
    order = list(range(len(kept)))
    rng.shuffle(order)
    queries, moved = [], []
    for slot in range(4):
        element = kept[order[slot % len(order)]]
        window = widen(element["bbox"], rng)
        # SigLIP2 was trained on lowercase text
        text = describe(element, rng.choices(STYLES, weights=ODDS)[0]).lower()
        queries.append({"text": text, "box": window, "moved": False})
        if slot < 2:
            same_kind = [r["bbox"] for r in regions if set(r["words"]) & set(element["words"])]
            elsewhere = move(window, same_kind + [element["bbox"]], rng)
            if elsewhere:
                moved.append({"text": text, "box": elsewhere, "moved": True})
    return queries + moved


def parquet_files(data):
    """The Parquet files of a folder, or of a dataset on the Hub."""
    if not Path(data).exists():
        from huggingface_hub import snapshot_download

        data = snapshot_download(data, repo_type="dataset", allow_patterns="*.parquet")
    files = sorted(Path(data).rglob("*.parquet")) if Path(data).is_dir() else [Path(data)]
    assert files, f"no Parquet files under {data}"
    return files


class Examples(torch.utils.data.Dataset):
    """Annotated images as training samples. An item is asked for as (image number, epoch) and holds the image's
    tensors and the queries of that draw, the same whenever it is asked for again.

    An image that cannot be read, or that gives no query, becomes a grey stand-in with the id -1: it keeps the shape
    of the batch and enters no pair. A row group is read whole when one of its images is drawn, which suits small
    sets; a large set needs draws that stay within a file for a while.
    """

    def __init__(self, files, processor, text_length, seed=0):
        import pyarrow.parquet as pq

        self.groups = [(str(f), g) for f in files for g in range(pq.ParquetFile(f).num_row_groups)]
        self.ends = np.cumsum([pq.ParquetFile(f).metadata.row_group(g).num_rows for f, g in self.groups])
        self.processor, self.text_length, self.seed = processor, text_length, seed
        self.cached = (None, None)

    def __len__(self):
        return int(self.ends[-1])

    def row(self, index):
        import pyarrow.parquet as pq

        k = int(np.searchsorted(self.ends, index, side="right"))
        if self.cached[0] != k:
            file, group = self.groups[k]
            self.cached = (k, pq.ParquetFile(file).read_row_group(group, columns=["image", "elements"]))
        table = self.cached[1]
        return table.slice(index - (int(self.ends[k]) - table.num_rows), 1).to_pylist()[0]

    def __getitem__(self, ticket):
        index, epoch = ticket
        queries, image = [], None
        try:
            row = self.row(index)
            queries = make_queries(row["elements"], random.Random(f"{self.seed}/{epoch}/{index}"))
            if queries:
                ids = self.processor.tokenizer(
                    [q["text"] for q in queries], padding="max_length", max_length=self.text_length, truncation=False
                )["input_ids"]
                # a description longer than the text encoder reads is skipped, never truncated
                queries = [{**q, "input_ids": i} for q, i in zip(queries, ids) if len(i) == self.text_length]
                image = rgb_on_white(Image.open(io.BytesIO(row["image"]["bytes"])))
        except Exception as e:  # an unreadable image must not stop a long run
            print("skip", index, type(e).__name__, str(e)[:120], flush=True)
            queries = []
        if not queries:
            index, image = -1, Image.new("RGB", (64, 64), (127, 127, 127))
        pixels = self.processor.image_processor(images=image, max_num_patches=PATCHES, return_tensors="pt")
        return {"image": {k: v[0] for k, v in pixels.items()}, "id": index, "queries": queries}


class Draws(torch.utils.data.Sampler):
    """Endless (image number, epoch) tickets of one GPU: every epoch is a new order of all images, dealt out between
    the GPUs. The first `skip` tickets are passed over, which is how a resumed run finds its place."""

    def __init__(self, size, seed=0, rank=0, world=1, skip=0):
        assert size >= world, "fewer images than GPUs"
        self.size, self.seed, self.rank, self.world, self.skip = size, seed, rank, world, skip

    def __iter__(self):
        epoch, skip = 0, self.skip
        while True:
            order = np.random.default_rng([self.seed, epoch]).permutation(self.size)[self.rank :: self.world]
            for index in order[skip:]:
                yield int(index), epoch
            skip = max(0, skip - len(order))
            epoch += 1


def collate(samples):
    """A batch: the images, their ids, and all their queries with the id of the image each was made from."""
    queries = [(s["id"], q) for s in samples for q in s["queries"]]
    return {
        "images": {k: torch.stack([s["image"][k] for s in samples]) for k in samples[0]["image"]},
        "image_ids": torch.tensor([s["id"] for s in samples]),
        "input_ids": torch.tensor([q["input_ids"] for _, q in queries]),
        "boxes": torch.tensor([q["box"] for _, q in queries]),
        "query_image": torch.tensor([i for i, _ in queries]),
        "moved": torch.tensor([q["moved"] for _, q in queries]),
    }
