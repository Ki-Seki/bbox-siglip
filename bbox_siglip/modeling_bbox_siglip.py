"""BBox-SigLIP: SigLIP2 with a box encoder on the query side.

A query is a description and a box. The description goes through the SigLIP2 text encoder, the box through a small
MLP, and a fusion MLP turns the pair into a correction that is added to the text embedding. An image goes through
the SigLIP2 image encoder as it is, with no box, so a gallery stores one vector per image.

This file is also the model's code on the Hugging Face Hub, where `AutoModel.from_pretrained(...,
trust_remote_code=True)` loads it; it imports nothing but torch and transformers. Without it a BBox-SigLIP repository
still loads as a plain SigLIP2 model, which is all the image side needs.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn
from transformers import Siglip2Model

FREQUENCIES = 8  # sines and cosines of 1, 2, 4, ..., 128 periods per coordinate
BOX_WIDTH = 256


def box_features(boxes):
    """[N, 4] boxes (x1, y1, x2, y2 in 0-1) to [N, 68]: the coordinates, then their sines and cosines.

    Sines and cosines alone cannot tell the left edge of the frame from the right one, so the raw coordinates stay.
    """
    phase = boxes[..., None] * (2.0 ** torch.arange(FREQUENCIES, device=boxes.device)) * (2 * math.pi)
    return torch.cat((boxes, phase.sin().flatten(1), phase.cos().flatten(1)), -1)


def _pooled(output):  # get_*_features returns a tensor in transformers 4 and an output object in 5
    return output if torch.is_tensor(output) else output.pooler_output


class BBoxSiglipModel(Siglip2Model):
    def __init__(self, config):
        super().__init__(config)
        width = config.text_config.projection_size
        self.box_encoder = nn.Sequential(
            nn.Linear(4 + 8 * FREQUENCIES, BOX_WIDTH), nn.GELU(), nn.Linear(BOX_WIDTH, BOX_WIDTH)
        )
        self.fusion = nn.Sequential(nn.Linear(width + BOX_WIDTH, width), nn.GELU(), nn.Linear(width, width))
        nn.init.zeros_(self.fusion[2].weight)
        nn.init.zeros_(self.fusion[2].bias)

    def _init_weights(self, module):
        """The two MLPs keep PyTorch's default initialisation, and the last fusion layer starts at zero: loaded from
        a SigLIP2 checkpoint, BBox-SigLIP gives exactly SigLIP2's text embedding whatever the box."""
        new = [m for part in (getattr(self, "box_encoder", ()), getattr(self, "fusion", ())) for m in part]
        if not any(module is m for m in new):
            return super()._init_weights(module)
        if isinstance(module, nn.Linear):
            module.reset_parameters()
            if module is new[-1]:
                nn.init.zeros_(module.weight)
                nn.init.zeros_(module.bias)

    def encode_images(self, pixel_values, pixel_attention_mask, spatial_shapes):
        """One unit vector per image, [N, d], from the image processor's tensors. The image is encoded whole."""
        out = self.get_image_features(
            pixel_values=pixel_values, pixel_attention_mask=pixel_attention_mask, spatial_shapes=spatial_shapes
        )
        return F.normalize(_pooled(out).float(), dim=-1)

    def encode_queries(self, input_ids, boxes, attention_mask=None):
        """One unit vector per query, [N, d].

        boxes: [N, 4], each x1, y1, x2, y2 in thousandths of the image's width and height (0 to 1000).
        """
        text = _pooled(self.get_text_features(input_ids=input_ids, attention_mask=attention_mask))
        text = F.normalize(text.float(), dim=-1)
        features = box_features(boxes.to(text.device, torch.float32) / 1000)
        box = self.box_encoder(features.to(self.box_encoder[0].weight.dtype))
        delta = self.fusion(torch.cat((text, F.normalize(box.float(), dim=-1)), -1))
        return F.normalize(text + delta.float(), dim=-1)

    def forward(self, input_ids, boxes, pixel_values, pixel_attention_mask, spatial_shapes, attention_mask=None):
        """Image and query vectors with SigLIP's scale and bias, for the training loss."""
        images = self.encode_images(pixel_values, pixel_attention_mask, spatial_shapes)
        queries = self.encode_queries(input_ids, boxes, attention_mask)
        return images, queries, self.logit_scale.exp(), self.logit_bias
