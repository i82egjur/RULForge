"""Contrastive RUL methods."""
from rulforge.methods.representation_learning.metric_learning.ssl.ssl import SSL
from rulforge.methods.representation_learning.metric_learning.usl import USL
from rulforge.methods.representation_learning.metric_learning.cbhrl import CBHRL
from rulforge.methods.representation_learning.metric_learning.siamese.siamese import Siamese

__all__ = ['SSL', 'USL', 'CBHRL', 'Siamese']
from .kidm.kidm import KIDM
from .koopman_vae.koopman_vae import KoopmanVAE

__all__ += ["KIDM", "KoopmanVAE"]
