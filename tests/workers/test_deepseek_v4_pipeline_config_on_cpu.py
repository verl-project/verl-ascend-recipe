import pytest

from verl.workers.config.rollout import RolloutConfig


def test_pipeline_requires_explicit_opt_in():
    with pytest.raises(NotImplementedError):
        RolloutConfig(name="vllm", tensor_model_parallel_size=1, pipeline_model_parallel_size=8)


def test_single_tensor_rank_pipeline_opt_in():
    config = RolloutConfig(
        name="vllm", tensor_model_parallel_size=1, pipeline_model_parallel_size=8, experimental_pipeline_parallel=True
    )
    assert config.pipeline_model_parallel_size == 8


@pytest.mark.parametrize(
    "overrides", [{"data_parallel_size": 2}, {"tensor_model_parallel_size": 2}, {"name": "sglang"}]
)
def test_other_pipeline_topologies_rejected(overrides):
    values = dict(
        name="vllm", tensor_model_parallel_size=1, pipeline_model_parallel_size=8, experimental_pipeline_parallel=True
    )
    values.update(overrides)
    with pytest.raises((ValueError, AssertionError)):
        RolloutConfig(**values)
