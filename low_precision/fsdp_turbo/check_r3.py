"""CPU smoke test for the optional FSDPTurbo R3 patch, using the installed package."""

import torch
from fsdp_turbo.rl_accelerate.router_replay import RouterReplayPlanConfig, resolve_router_replay, router_replay_modules
from torch import nn


class Router(nn.Module):
    def forward(self, ids):
        return resolve_router_replay(ids)


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Router()])

    def forward(self, ids):
        return self.layers[0](ids)


def check_replay():
    model = ToyModel()
    plan = RouterReplayPlanConfig(mode="rollout_routing_replay", apply_modules=["layers.{*}"], num_experts=256)
    controller = router_replay_modules(model, plan)
    native = torch.tensor([[2, 3], [1, 3], [4, 5], [0, 1]])
    # Valid route, duplicate, padding sentinel and out-of-range expert.
    routes = torch.tensor([[[[55, 32]], [[7, 7]], [[-1, -1]], [[256, 2]]]])
    expected = native.clone()
    expected[0] = torch.tensor([55, 32])
    assert torch.equal(model(native), native)
    assert torch.equal(model(native, routed_experts=routes), expected)
    snapshot = controller.capture_replay_context(model.layers[0])
    routes.zero_()
    assert torch.equal(model(native), native)
    with snapshot:
        assert torch.equal(model.layers[0](native), expected)
    assert not controller.is_active
    assert torch.equal(model.layers[0](native), native)
    assert controller.resolve_count == 2


if __name__ == "__main__":
    check_replay()
    print("R3 route order, fallback and checkpoint snapshot checks passed")
