"""Fine-tuning policies selectable by training presets."""
from .joint import Joint
from .frozen import Frozen
from .parameter_selection import ParameterSelection
from .contrastive_readout import ReadoutAfterContrastive
from .progressive import Progressive
from .scheduled_readout import ScheduledReadout


FINE_TUNING = {
    "joint": Joint,
    "frozen": Frozen,
    "selected": ParameterSelection,
    "contrastive_readout": ReadoutAfterContrastive,
    "progressive": Progressive,
    "scheduled_readout": ScheduledReadout,
}
