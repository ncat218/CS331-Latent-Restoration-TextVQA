"""Đồ giả cho test notebook 02b (CPU, không tải model): LM nhỏ + vision tower mini + processor/tokenizer giả."""
import os
import sys
from types import SimpleNamespace

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from fakes02 import FakeQwenProcessor, TinyVisual  # noqa: E402
from transformers.modeling_outputs import BaseModelOutputWithPooling  # noqa: E402

IMG, IM_END, BOS, VOCAB = 3, 1, 2, 128


class TinyVisualMO(TinyVisual):
    """Như TinyVisual nhưng trả ``BaseModelOutputWithPooling`` (giống transformers 5.x)."""

    def forward(self, pixel_values, grid_thw):
        t = super().forward(pixel_values, grid_thw)
        return BaseModelOutputWithPooling(last_hidden_state=t, pooler_output=t)


def make_visual_mo(d=64):
    v = TinyVisualMO(d)
    for p in v.parameters():
        p.requires_grad_(False)
    return v.eval()


class FakeTok:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [8 + (ord(c) - 32 if 32 <= ord(c) < 127 else 31) for c in text]}

    def convert_tokens_to_ids(self, t):
        return IM_END

    def decode(self, ids):
        return "".join(chr(int(i) - 8 + 32) for i in ids if int(i) >= 8)


class FakeLLMProcessor(FakeQwenProcessor):
    image_token_id = IMG

    def __init__(self):
        super().__init__()
        self.tokenizer = FakeTok()

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "<chat>"

    def __call__(self, text=None, images=None, return_tensors="pt"):
        o = self.image_processor(images=list(images), return_tensors="pt")
        ids = [BOS]
        for t, h, w in o["image_grid_thw"].tolist():
            ids += [IMG] * (t * h * w // 4) + [5]
        ids += [6, 7]
        ids = torch.tensor([ids])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "pixel_values": o["pixel_values"],
                "image_grid_thw": o["image_grid_thw"], "mm_token_type_ids": (ids == IMG).int()}

    def batch_decode(self, ids, skip_special_tokens=True):
        return [self.tokenizer.decode(r) for r in ids.tolist()]


class FakeLM(nn.Module):
    """Frozen LM giả: embedding -> trung bình cộng dồn (nhân quả) -> tanh(Linear) -> lm_head. Phụ thuộc token ảnh nên gradient chảy vào ảnh."""

    def __init__(self, visual, d=64, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.visual = visual
        self.embed, self.mix, self.lm_head = nn.Embedding(VOCAB, d), nn.Linear(d, d), nn.Linear(d, VOCAB)
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()
        self.device = torch.device("cpu")

    def _embeds(self, input_ids, pixel_values, image_grid_thw):
        e = self.embed(input_ids)
        if pixel_values is not None:
            out = self.visual(pixel_values, grid_thw=image_grid_thw)
            img = (out.pooler_output if hasattr(out, "pooler_output") else out).to(e.dtype)
            e = e.masked_scatter((input_ids == IMG).unsqueeze(-1), img)
        return e

    def _hidden(self, e):
        cs = e.cumsum(1) / torch.arange(1, e.shape[1] + 1, dtype=e.dtype).view(1, -1, 1)
        return torch.tanh(self.mix(cs))

    def forward(self, input_ids, attention_mask=None, pixel_values=None, image_grid_thw=None, mm_token_type_ids=None,
                use_cache=None, logits_to_keep=0):
        h = self._hidden(self._embeds(input_ids, pixel_values, image_grid_thw))
        if torch.is_tensor(logits_to_keep):
            h = h[:, logits_to_keep]
        return SimpleNamespace(logits=self.lm_head(h))

    @torch.no_grad()
    def generate(self, input_ids, attention_mask=None, pixel_values=None, image_grid_thw=None, mm_token_type_ids=None,
                 max_new_tokens=8, do_sample=False, num_beams=1):
        e = self._embeds(input_ids, pixel_values, image_grid_thw)
        ids = input_ids
        for _ in range(max_new_tokens):
            nxt = self.lm_head(self._hidden(e))[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat([ids, nxt], 1)
            e = torch.cat([e, self.embed(nxt)], 1)
            if int(nxt) == IM_END:
                break
        return ids


def make_tiny_llm(d=64, tensor_visual=False):
    from fakes02 import make_tiny_visual
    vis = make_tiny_visual(d) if tensor_visual else make_visual_mo(d)
    return FakeLM(vis, d), FakeLLMProcessor()
