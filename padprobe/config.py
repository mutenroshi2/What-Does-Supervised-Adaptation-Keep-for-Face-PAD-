from dataclasses import dataclass, field

from .heads import TrainConfig


@dataclass
class Config:
    seeds: int = 5               # seeds 1337, 1338, ... (same as the paper)
    seed0: int = 1337
    head_frac: float = 0.5       # fraction of subjects used to train heads
    cell_n: int = None           # samples per (nuisance, task) cell; None = smallest cell
    task_values: list = None     # task labels in the crossed design; None = all
    min_probe: int = 200         # skip a seed if the crossed probe set is smaller
    train: TrainConfig = field(default_factory=TrainConfig)
    out: str = None              # directory for JSON results

    @property
    def seed_list(self):
        return [self.seed0 + s for s in range(self.seeds)]
