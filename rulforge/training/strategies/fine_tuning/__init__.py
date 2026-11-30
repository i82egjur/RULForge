"""Policy for selecting the trainable parameters during fine-tuning."""
from .joint import Joint
from .frozen import Frozen
from .parameter_selection import ParameterSelection
from .contrastive_readout import ReadoutAfterContrastive
from .progressive import Progressive
from .scheduled_readout import ScheduledReadout
from .registry import FINE_TUNING
