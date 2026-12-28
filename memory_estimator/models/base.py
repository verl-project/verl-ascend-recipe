"""Parameter counts for a wrapped module on one rank."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Group:
    name: str
    logical: int
    padded: int
    owned: int
    expert: int
    expert_shard: int

    @property
    def local(self):
        return self.owned + self.expert_shard
