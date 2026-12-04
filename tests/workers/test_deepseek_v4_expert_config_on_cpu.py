from types import SimpleNamespace

import pytest

from verl.experimental.deepseek_v4_batch_invariant.expert_config import layer_expert_config


def test_heterogeneous_counts_do_not_mutate_shared_config():
    config = SimpleNamespace(
        num_hidden_layers=4,
        num_experts_per_tok=6,
        n_routed_experts=32,
        num_local_experts=32,
        num_experts_per_layer=[256, 256, 256, 32],
    )
    assert layer_expert_config(config, 0).num_local_experts == 256
    assert layer_expert_config(config, 3).n_routed_experts == 32
    assert config.num_local_experts == config.n_routed_experts == 32


@pytest.mark.parametrize("counts", [[32], [256, 2], [256, -1], [256, True], [256, 32.0]])
def test_invalid_counts_rejected(counts):
    config = SimpleNamespace(num_hidden_layers=2, num_experts_per_tok=6, num_experts_per_layer=counts)
    with pytest.raises(ValueError):
        layer_expert_config(config, 0)


def test_uniform_config_unchanged():
    config = SimpleNamespace(n_routed_experts=256)
    assert layer_expert_config(config, 0) is config


def test_uncovered_mtp_layer_rejected():
    config = SimpleNamespace(num_hidden_layers=1, num_experts_per_tok=6, num_experts_per_layer=[32])
    with pytest.raises(ValueError):
        layer_expert_config(config, 1)
