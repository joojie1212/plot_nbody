from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Snapshot:
    """保存一个 snapshot 中常用的粒子数据。"""

    pos: np.ndarray
    vel: np.ndarray
    mass: np.ndarray
    t: float = 0.0
    pot: np.ndarray | None = None
    source: Path | None = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.pos = np.asarray(self.pos, dtype=float)
        self.vel = np.asarray(self.vel, dtype=float)
        self.mass = np.asarray(self.mass, dtype=float)
        if self.pot is not None:
            self.pot = np.asarray(self.pot, dtype=float)
        if self.source is not None:
            self.source = Path(self.source)

        if self.pos.ndim != 2 or self.pos.shape[1] != 3:
            raise ValueError("pos 必须是形状为 (N, 3) 的数组")
        if self.vel.shape != self.pos.shape:
            raise ValueError("vel 必须和 pos 形状相同")
        if self.mass.shape != (len(self.pos),):
            raise ValueError("mass 必须是一维数组，长度等于粒子数")
        if self.pot is not None and self.pot.shape != self.mass.shape:
            raise ValueError("pot 必须和 mass 形状相同")

    def __len__(self):
        return len(self.mass)


@dataclass
class Center:
    """保存中心位置和中心速度。"""

    x: np.ndarray
    v: np.ndarray
    indices: np.ndarray


@dataclass
class UnitSystem:
    """默认单位：质量 Msun，速度 km/s，长度 pc。"""

    UnitMass_in_g: float = 1.989e33
    UnitVelocity_in_cm_per_s: float = 1.0e5
    UnitLength_in_cm: float = 3.085677581e18

    @property
    def UnitTime_in_s(self):
        return self.UnitLength_in_cm / self.UnitVelocity_in_cm_per_s

    @property
    def G(self):
        G_cgs = 6.67430e-8
        return G_cgs * (
            self.UnitMass_in_g * self.UnitTime_in_s**2 / self.UnitLength_in_cm**3
        )
