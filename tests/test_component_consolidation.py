"""Contract checks for the component consolidation."""
import unittest

import torch
from torch import nn

from rulforge.components._registry import build_encoder
from rulforge.components.direct_regression.masked_gaussian import MaskedVariationalLSTM
from rulforge.components.generic.decoders.convolutional import Decoder, TemporalConvDecoder
from rulforge.components.generic.encoders.convolutional import Encoder, TemporalConvEncoder
from rulforge.components.representation_learning.fine_tuning.frozen import Frozen
from rulforge.components.representation_learning.fine_tuning.parameter_selection import ParameterSelection


class ComponentConsolidationTest(unittest.TestCase):
    def test_mask_sentinel_preserves_values_and_input_gradients(self):
        torch.manual_seed(7)
        legacy = MaskedVariationalLSTM(3, 5, 2).eval()
        configured = MaskedVariationalLSTM(3, 5, 2, mask_value=-123.).eval()
        configured.load_state_dict(legacy.state_dict())
        x = torch.randn(3, 5, 3)
        x[0, 2] = -99.
        x[1] = -99.
        y = torch.where(x == -99., torch.full_like(x, -123.), x)
        x.requires_grad_()
        y.requires_grad_()
        legacy_parts, configured_parts = legacy(x), configured(y)
        for old, new in zip(legacy_parts, configured_parts):
            self.assertTrue(torch.equal(old, new))
        sum(part.sum() for part in legacy_parts).backward()
        sum(part.sum() for part in configured_parts).backward()
        self.assertTrue(torch.equal(x.grad, y.grad))
        self.assertEqual(x.grad[1].abs().sum().item(), 0.)

    def test_inception_selections_preserve_benchmark_and_allow_custom_geometry(self):
        torch.manual_seed(7)
        legacy = build_encoder("inception_conv2d", window_shape=(11, 18))
        canonical = build_encoder("devol_inception", window_shape=(11, 18))
        canonical.load_state_dict(legacy.state_dict())
        x = torch.randn(2, 11, 18)
        self.assertTrue(torch.equal(legacy.eval()(x), canonical.eval()(x)))
        with self.assertRaisesRegex(ValueError, "exactly 18"):
            build_encoder("inception_conv2d", window_shape=(11, 3))
        adapted = build_encoder("devol_inception", window_shape=(11, 3))
        self.assertEqual(tuple(adapted(torch.zeros(2, 11, 3)).shape), (2, 64))

    def test_python_aliases_resolve_canonical_classes(self):
        self.assertIs(Encoder, TemporalConvEncoder)
        self.assertIs(Decoder, TemporalConvDecoder)

    def test_frozen_policy_preserves_selection_order_and_existing_freeze(self):
        encoder = nn.Linear(3, 2)
        regressor = nn.Linear(2, 1)
        regressor.bias.requires_grad_(False)
        model = nn.Module()
        model.encoder, model.regressor = encoder, regressor
        self.assertEqual([id(p) for p in Frozen()(model)], [id(regressor.weight)])
        self.assertTrue(all(not p.requires_grad for p in encoder.parameters()))
        self.assertEqual([id(p) for p in ParameterSelection((regressor,), (encoder,))(model)],
                         [id(regressor.weight)])

    def test_similarity_objective_weight_aliases_preserve_configuration(self):
        from rulforge.methods import Similarity

        legacy = Similarity(omega_1=0.25, omega_2=0.75)
        canonical = Similarity(reconstruction_weight=0.25, supervision_weight=0.75)
        self.assertEqual(legacy._config, canonical._config)
        with self.assertRaisesRegex(ValueError, "reconstruction_weight"):
            Similarity(omega_1=0.25, reconstruction_weight=0.75)

    def test_temporal_conv_length_for_odd_layers_and_even_kernels(self):
        for layers, kernel in ((3, 3), (4, 4), (3, 4)):
            with self.subTest(layers=layers, kernel=kernel):
                encoder = TemporalConvEncoder(3, 4, kernel, layers, 4, 12, 0., False).eval()
                decoder = TemporalConvDecoder(3, 4, kernel, layers, 4, 12, 0.).eval()
                x = torch.randn(2, 12, 3)
                with torch.no_grad():
                    encoded = encoder(x)
                    self.assertEqual(tuple(encoded.shape), (2, 4))
                    self.assertEqual(tuple(decoder(encoded).shape), (2, 3, 12))
