import numpy as np
import pytest
import torch

from sleepwalker.models.SleepTransformer import EncoderLayer, SinusoidalPositionalEncoding, SleepTransformer, TransformerBlock


CLASSES = ["W", "N1", "N2", "N3", "REM"]


def test_positional_encoding_matches_the_paper():
    dim, length = 128, 29
    angles = np.array([[pos / np.power(10000, (i - i % 2) / dim) for i in range(dim)] for pos in range(length)])
    expected = np.where(np.arange(dim) % 2 == 0, np.sin(angles), np.cos(angles))
    assert torch.allclose(SinusoidalPositionalEncoding(dim, max_len=length).pe, torch.tensor(expected, dtype=torch.float32), atol=1e-5)


@pytest.mark.parametrize(("attention_out_proj", "expected"), [(False, 3_701_893), (True, 3_833_989)])
def test_parameter_count_with_and_without_the_attention_output_projection(attention_out_proj, expected):
    model = SleepTransformer(classes=CLASSES, n_channels=1, attention_out_proj=attention_out_proj)
    assert sum(parameter.numel() for parameter in model.parameters()) == expected


def test_input_scaling_multiplies_before_the_positional_encoding():
    x = torch.randn(2, 5, 16)
    scaled = TransformerBlock(16, max_len=5, num_layers=0, num_heads=4, d_ff=32, dropout=0.0, input_scaling=True)
    plain = TransformerBlock(16, max_len=5, num_layers=0, num_heads=4, d_ff=32, dropout=0.0)
    pe = plain.pos_enc.pe[:5]
    assert torch.allclose(scaled(x), x * 4 + pe)
    assert torch.allclose(plain(x), x + pe)


def test_encoder_layer_with_out_proj_equals_pytorch_transformer_layer():
    torch.manual_seed(0)
    ours = EncoderLayer(16, num_heads=4, d_ff=32, dropout=0.1, attention_out_proj=True).eval()
    for norm in (ours.norm1, ours.norm2):
        torch.nn.init.normal_(norm.weight)
        torch.nn.init.normal_(norm.bias)
    reference = torch.nn.TransformerEncoderLayer(16, 4, 32, dropout=0.1, batch_first=True, layer_norm_eps=1e-8).eval()
    with torch.no_grad():
        reference.self_attn.in_proj_weight.copy_(torch.cat([ours.query.weight, ours.key.weight, ours.value.weight]))
        reference.self_attn.in_proj_bias.copy_(torch.cat([ours.query.bias, ours.key.bias, ours.value.bias]))
        reference.self_attn.out_proj.weight.copy_(ours.out_proj.weight)
        reference.self_attn.out_proj.bias.copy_(ours.out_proj.bias)
        for theirs, mine in ((reference.linear1, ours.ff1), (reference.linear2, ours.ff2), (reference.norm1, ours.norm1), (reference.norm2, ours.norm2)):
            theirs.weight.copy_(mine.weight)
            theirs.bias.copy_(mine.bias)
        x = torch.randn(3, 7, 16)
        assert torch.allclose(ours(x), reference(x), atol=1e-5)


def test_encoder_layer_applies_dropout_after_the_second_layer_norm():
    torch.manual_seed(0)
    layer = EncoderLayer(16, num_heads=4, d_ff=32, dropout=0.5, attention_out_proj=False).train()
    assert (layer(torch.randn(8, 10, 16)) == 0).float().mean() > 0.3
