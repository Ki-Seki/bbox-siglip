"""Checks of the training queries and the loss, with no download.

Run with: pytest tests
"""

import random

import torch

from bbox_siglip.data import Draws, concept_words, describe, keywords, make_queries, move, usable, widen
from bbox_siglip.train import sigmoid_loss

ROSE = [
    {"label": "<woman 1>", "bbox": [0, 0, 584, 1000], "desc": "A woman shown from the chest up on the left side."},
    {"label": "<rose 1>", "bbox": [447, 345, 755, 1000], "desc": "A single red rose held in the lower right."},
    {
        "label": "<flower head 1>",
        "bbox": [447, 345, 735, 747],
        "desc": "The deep red bloom of the rose, with dense, velvety petals catching soft light.",
    },
    {"label": "<stem 1>", "bbox": [481, 627, 755, 1000], "desc": "The green stem and leaves of the rose."},
]


def test_concept_words():
    assert concept_words("<flower head 1>") == ["flower", "head"]
    assert concept_words("<lips 1>") == ["lip"]
    assert concept_words("<group of the dogs 2>") == ["dog"]


def test_the_four_styles():
    head = ROSE[2]
    assert describe(head, "full") == head["desc"]
    assert describe(ROSE[0] | {"desc": "A woman. She smiles."}, "first_sentence") == "A woman."
    assert describe(head, "label") == "flower head"
    assert keywords(head, 3) == "deep red bloom"
    # a word of the label that the description uses is always among the keywords
    assert "rose" in keywords(ROSE[1], 2).split()


def test_usable_elements():
    extra = [
        {"label": "<rose 1>", "bbox": [447, 345, 755, 1000], "desc": "The same box and name again."},
        {"label": "<1>", "bbox": [0, 0, 10, 10], "desc": "A label without a word."},
        {"label": "<leaf 1>", "bbox": [500, 700, 600, 800], "desc": " "},
    ]
    kept, regions = usable(ROSE + extra)
    assert [e["label"] for e in kept] == [e["label"] for e in ROSE]
    assert len(regions) == 7 and regions[-1]["words"] == ["leaf"]


def test_windows():
    rng = random.Random(0)
    box = [447, 345, 735, 747]
    for _ in range(200):
        w = widen(box, rng)
        assert w[0] <= box[0] and w[1] <= box[1] and w[2] >= box[2] and w[3] >= box[3]
        assert 0 <= w[0] and w[2] <= 1000 and (w[2] - w[0]) * (w[3] - w[1]) <= 850000
        m = move(w, [box], rng)
        if m:
            assert (m[2] - m[0], m[3] - m[1]) == (w[2] - w[0], w[3] - w[1])
            assert m[2] <= box[0] or m[0] >= box[2] or m[3] <= box[1] or m[1] >= box[3]
    assert move([0, 0, 900, 900], [[400, 400, 600, 600]], rng) is None


def test_queries_of_an_image():
    queries = make_queries(ROSE, random.Random(1))
    own, moved = [q for q in queries if not q["moved"]], [q for q in queries if q["moved"]]
    assert len(own) == 4 and len(moved) <= 2 and queries == own + moved
    assert all(q["text"] == q["text"].lower() for q in queries)
    assert all(q["text"] in [o["text"] for o in own[:2]] for q in moved)
    assert make_queries(ROSE, random.Random(1)) == queries
    assert make_queries(ROSE[:1], random.Random(1)) == []


def test_loss_by_hand():
    # two images; image 0 has a query with its own window and a moved one, image 1 a query with its own window
    queries = torch.nn.functional.normalize(torch.randn(3, 8), dim=-1)
    images = torch.nn.functional.normalize(torch.randn(2, 8), dim=-1)
    scale, bias = torch.tensor(10.0), torch.tensor(-1.0)
    z = queries @ images.T * scale + bias
    softplus = torch.nn.functional.softplus
    # pairs: (q0, i0) match, (q0, i1) no, (q1 moved, i0) no, (q2, i1) match, (q2, i0) no; (q1, i1) is not used
    by_hand = (softplus(-z[0, 0]) + softplus(z[0, 1]) + softplus(z[1, 0]) + softplus(-z[2, 1]) + softplus(z[2, 0])) / 5
    args = (torch.tensor([0, 0, 1]), torch.tensor([0, 1]), torch.tensor([False, True, False]))
    assert torch.allclose(sigmoid_loss(queries, images, scale, bias, *args), by_hand, atol=1e-6)
    # a stand-in image enters no pair
    with_stand_in = (torch.tensor([0, 0, 1]), torch.tensor([0, 1, -1]), torch.tensor([False, True, False]))
    more = torch.cat((images, torch.randn(1, 8)))
    assert torch.allclose(sigmoid_loss(queries, more, scale, bias, *with_stand_in), by_hand, atol=1e-6)


def test_draws():
    first = Draws(10, seed=3, rank=0, world=2)
    second = Draws(10, seed=3, rank=1, world=2)
    a, b = iter(first), iter(second)
    epoch = [next(a)[0] for _ in range(5)] + [next(b)[0] for _ in range(5)]
    assert sorted(epoch) == list(range(10))  # the two GPUs share out every image of an epoch
    assert next(a)[1] == 1
    full, resumed = iter(Draws(10, seed=3)), iter(Draws(10, seed=3, skip=13))
    assert [next(full) for _ in range(20)][13:] == [next(resumed) for _ in range(7)]
