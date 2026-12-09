"""
Unit tests for the Qwen4-Exp ZeRO-3 n-gram offload (service/training/core/qwen4_exp_ngram.py).

The full-size behaviour (95 GiB table, 2-GPU ZeRO-3 LoRA) can only be checked on the
real checkpoint; these pin the pieces that do not need it: the gate leaves every other
model alone, the sharded lookup equals a plain embedding, and the memmap reads the
safetensors bytes it claims to.
"""

from unittest import mock

import pytest
import torch
from safetensors.torch import save_file

from service.training.core import qwen4_exp_ngram as ngram

pytestmark = pytest.mark.finetune


@pytest.mark.parametrize("model_type", [None, "llama", "qwen3_5_moe", "qwen3_5_moe_text", "gemma4"])
def test_gate_is_off_for_other_models_even_under_zero3(model_type):
    with mock.patch(
        "transformers.integrations.deepspeed.is_deepspeed_zero3_enabled", return_value=True
    ):
        assert ngram.needs_ngram_offload(model_type) is False


@pytest.mark.parametrize("model_type", ["qwen4_exp", "qwen4_exp_text"])
def test_gate_follows_zero3_for_qwen4_exp(model_type):
    target = "transformers.integrations.deepspeed.is_deepspeed_zero3_enabled"
    with mock.patch(target, return_value=True):
        assert ngram.needs_ngram_offload(model_type) is True
    with mock.patch(target, return_value=False):
        assert ngram.needs_ngram_offload(model_type) is False


def test_sharded_lookup_matches_a_plain_embedding():
    torch.manual_seed(0)
    table = torch.randn(103, 8).to(torch.bfloat16)  # uneven last shard
    emb = ngram.ShardedCPUEmbedding(list(table.split(25)))
    ids = torch.randint(0, 103, (2, 5, 3))
    assert emb.num_embeddings == 103 and emb.embedding_dim == 8
    assert torch.equal(emb(ids), torch.nn.functional.embedding(ids, table))
    assert emb.weight.device.type == "cpu"
    assert list(emb.parameters()) == [] and list(emb.buffers()) == []


def test_sharded_lookup_rejects_ragged_middle_shards():
    with pytest.raises(ValueError):
        ngram.ShardedCPUEmbedding([torch.zeros(4, 2), torch.zeros(3, 2), torch.zeros(4, 2)])


def test_memmap_reads_the_safetensors_tensor(tmp_path):
    a = torch.randn(7, 4).to(torch.bfloat16)
    b = torch.randn(3, 4).to(torch.bfloat16)
    path = tmp_path / "shard.safetensors"
    save_file({"x.a": a, "x.b": b}, str(path))
    headers: dict = {}
    assert torch.equal(ngram._memmap_bf16(path, "x.b", headers), b)
    assert torch.equal(ngram._memmap_bf16(path, "x.a", headers), a)


def test_memmap_refuses_non_bf16(tmp_path):
    path = tmp_path / "shard.safetensors"
    save_file({"w": torch.zeros(2, 2, dtype=torch.float32)}, str(path))
    with pytest.raises(ValueError, match="BF16"):
        ngram._memmap_bf16(path, "w", {})


def test_text_class_names_meet_checkpoint_names():
    ckpt = "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets"
    text_class = "model.layers.1.ple.ple_embedding.ngram_heads_offsets"
    assert ngram._normalize(ckpt) == ngram._normalize(text_class) == text_class
    assert ngram._normalize("mtp.fc_hidden.weight") == "mtp.fc_hidden.weight"
