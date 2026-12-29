import copy

import pytest
import torch

from mvgpt.model import GPT, MODERN, GPTConfig
from mvgpt.train.lora import LoRALinear, add_lora, merge


def tiny(modern):
    torch.manual_seed(0)
    config = GPTConfig(vocab_size=50, block_size=32, n_layer=2, n_head=6, n_embd=48, dropout=0.0, rope=True,
                       **(MODERN if modern else {}))
    return GPT(config).eval()


def train(model, steps):
    # The optimizer of train/lora.py, on random tokens.
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.0)
    for _ in range(steps):
        _, loss = model(torch.randint(50, (4, 16)), torch.randint(50, (4, 16)))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()


@pytest.mark.parametrize("modern", [False, True])
def test_fresh_adapters_leave_the_logits_as_they_were(modern):
    model = tiny(modern)
    idx = torch.randint(50, (2, 16))
    before, _ = model(idx)
    add_lora(model)
    assert any(isinstance(m, LoRALinear) for m in model.modules())
    assert torch.equal(model(idx)[0], before)


@pytest.mark.parametrize("modern", [False, True])
def test_training_changes_the_adapters_and_nothing_else(modern):
    model = add_lora(tiny(modern))

    def changed_by(steps):
        before = copy.deepcopy(model.state_dict())
        train(model, steps)
        return {name for name, w in model.state_dict().items() if not torch.equal(w, before[name])}

    a = {name for name in model.state_dict() if name.endswith(".A")}
    b = {name for name in model.state_dict() if name.endswith(".B")}
    # The gradient of A goes through B, which is zero until the first step is taken.
    assert changed_by(1) == b
    assert changed_by(1) == a | b


@pytest.mark.parametrize("modern", [False, True])
def test_the_merged_model_matches_the_one_with_adapters(modern):
    model = tiny(modern)
    idx = torch.randint(50, (2, 16))
    pretrained, _ = model(idx)
    names = set(model.state_dict())
    add_lora(model)
    train(model, 5)
    adapted, _ = model(idx)
    # The adapters have moved the logits, or a merge that does nothing would pass.
    assert (adapted - pretrained).abs().max() > 1e-2
    merge(model)
    assert set(model.state_dict()) == names
    assert (model(idx)[0] - adapted).abs().max() < 1e-5
