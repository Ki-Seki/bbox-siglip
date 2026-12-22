"""Checks of the model code on a tiny random SigLIP2, with no download.

Run with: pytest tests
"""

import torch
from transformers import Siglip2Config

from bbox_siglip.encode import json_query
from bbox_siglip.modeling_bbox_siglip import BBoxSiglipModel, box_features


def tiny():
    tower = {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4}
    torch.manual_seed(0)
    config = Siglip2Config(text_config={**tower, "vocab_size": 100, "projection_size": 32}, vision_config=tower)
    return BBoxSiglipModel(config).eval()


def test_box_features_keep_the_two_edges_apart():
    f = box_features(torch.tensor([[0.0, 0.0, 0.5, 0.5], [0.5, 0.0, 1.0, 0.5]]))
    assert f.shape == (2, 68)
    assert torch.allclose(f[:, :4], torch.tensor([[0.0, 0.0, 0.5, 0.5], [0.5, 0.0, 1.0, 0.5]]))
    # x = 0 and x = 1 have the same sines and cosines; only the raw coordinate tells them apart
    edges = box_features(torch.tensor([[0.0, 0.0, 1.0, 1.0]]))[0]
    sines, cosines = edges[4:36].view(4, 8), edges[36:].view(4, 8)
    assert torch.allclose(sines[0], sines[2], atol=1e-4) and torch.allclose(cosines[0], cosines[2], atol=1e-4)


def test_untrained_model_is_siglip2_itself():
    model = tiny()
    ids = torch.randint(0, 100, (3, 64))
    boxes = torch.tensor([[100, 100, 400, 400], [500, 500, 900, 900], [0, 0, 1000, 1000]])
    with torch.no_grad():
        plain = model.get_text_features(input_ids=ids)
        plain = plain if torch.is_tensor(plain) else plain.pooler_output
        plain = torch.nn.functional.normalize(plain, dim=-1)
        assert torch.allclose(model.encode_queries(ids, boxes), plain, atol=1e-6)


def test_box_changes_the_query_once_the_fusion_is_trained():
    model = tiny()
    torch.nn.init.normal_(model.fusion[2].weight, std=0.1)
    ids = torch.randint(0, 100, (1, 64)).repeat(2, 1)
    with torch.no_grad():
        q = model.encode_queries(ids, torch.tensor([[0, 0, 500, 500], [500, 500, 1000, 1000]]))
    assert torch.allclose(q.norm(dim=-1), torch.ones(2), atol=1e-5)
    assert not torch.allclose(q[0], q[1], atol=1e-4)


def test_saved_model_loads_back_and_new_layers_survive_a_siglip2_checkpoint(tmp_path):
    model = tiny()
    torch.nn.init.normal_(model.fusion[2].weight, std=0.1)
    model.save_pretrained(tmp_path / "bbox")
    again = BBoxSiglipModel.from_pretrained(tmp_path / "bbox")
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), again.state_dict().values()))
    # A plain SigLIP2 checkpoint has no box encoder: the new layers are initialised, the last one at zero.
    plain = {k: v for k, v in model.state_dict().items() if not k.startswith(("box_encoder.", "fusion."))}
    from safetensors.torch import save_file

    (tmp_path / "plain").mkdir()
    model.config.save_pretrained(tmp_path / "plain")
    save_file(plain, tmp_path / "plain" / "model.safetensors")
    fresh = BBoxSiglipModel.from_pretrained(tmp_path / "plain")
    assert not fresh.fusion[2].weight.any() and not fresh.fusion[2].bias.any()
    assert fresh.box_encoder[0].weight.std() > 0.01


def test_json_query_is_the_compact_form():
    assert json_query("A Dog", [500.0, 612, 765, 898]) == '{"bbox":[500,612,765,898],"description":"A Dog"}'
