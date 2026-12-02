"""Immutable snapshot of all identified objects, used as a cache key."""
from dataclasses import dataclass, field
from beartype import beartype

from hashing import hash_dataclass
from stacks.composite_stack import StacksDict, CalibrationStacksDict
from stacks.dust_runs import DustEpochs
from light_pollution.model import SiteModels
from targets.types import TargetsDict
from mosaics.types import MosaicsDict
from allsky.sky import SkiesDict


@beartype
@dataclass(frozen=True)
class Objects:
    """Snapshot of all identified stacks, targets, mosaics, and calibration stacks."""
    stacks: StacksDict
    targets: TargetsDict
    mosaics: MosaicsDict
    calibration_stacks: CalibrationStacksDict
    skies: SkiesDict = field(default_factory=SkiesDict)
    dust_epochs: DustEpochs = field(default_factory=DustEpochs.empty)
    site_models: SiteModels = field(default_factory=SiteModels.empty)

    def __hash__(self):
        return hash_dataclass(self)
