import pytest
import torch

from mvgpt.model import GPT, GPTConfig


@pytest.mark.parametrize("use_cache", [True, False])
def test_temperature_zero_takes_the_likeliest_token(use_cache):
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=32, block_size=8, n_layer=1, n_head=2, n_embd=16)).eval()
    prompt = torch.tensor([[1, 2], [3, 4]])
    expected = prompt
    for _ in range(8):
        logits, _ = model(expected[:, -8:])
        token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        expected = torch.cat([expected, token], dim=1)

    actual = model.generate(prompt, 8, temperature=0, use_cache=use_cache)
    assert torch.equal(actual, expected)


def test_negative_temperature_raises():
    model = GPT(GPTConfig(vocab_size=32, block_size=8, n_layer=1, n_head=2, n_embd=16)).eval()
    with pytest.raises(ValueError, match="temperature"):
        model.generate(torch.tensor([[1, 2]]), 1, temperature=-0.1)
