.. _loss-sampled_kl:

.. _loss-standard_kl_scale:

sampled_kl
----------

Overview
~~~~~~~~

Uses empirical latent mean and variance to regularize a draw set toward a standard normal.

.. dropdown:: Named objective settings

   * ``sampled_kl``. Sum over latent channels, mean over observations. Options are ``epsilon``.

Examples
~~~~~~~~

.. code-block:: python

   import torch
   from rulforge.components.generic.losses.gaussian import sampled_kl

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])

   score = sampled_kl(torch.stack((p[:, None], y[:, None])))
   score.mean().backward()

Notes and limitations
~~~~~~~~~~~~~~~~~~~~~

Uses population variance over draws and adds epsilon to the variance. It scores fitted Gaussian moments of the draw set.

References
~~~~~~~~~~

See `Conference paper <https://arxiv.org/abs/1312.6114>`__.

See also
~~~~~~~~

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.


standard_kl_scale
-----------------

Overview
~~~~~~~~

Regularizes a diagonal Gaussian specified by mean and standard deviation toward a standard normal.

.. dropdown:: Named objective settings

   * ``standard_kl_scale``. Sum over latent channels, mean over observations.

Examples
~~~~~~~~

.. code-block:: python

   import torch
   from rulforge.components.generic.losses.gaussian import standard_kl_scale

   p = torch.tensor([0.4, 1.5], requires_grad=True)
   y = torch.tensor([0.5, 1.0])
   std = torch.ones_like(p)
   score = standard_kl_scale(p[:, None], std[:, None])
   score.mean().backward()

Notes and limitations
~~~~~~~~~~~~~~~~~~~~~

Sum over the last dimension, then average over the leading dimensions. Supply positive standard deviations.

References
~~~~~~~~~~

See `Conference paper <https://arxiv.org/abs/1312.6114>`__.

See also
~~~~~~~~

:doc:`Training </components/training/index>` and :doc:`Evaluation </models/index>`.
