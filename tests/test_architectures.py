"""Architecture contracts, alternative pairings and device/checkpoint coverage."""
import io
import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

from rulforge.components.direct_regression.diffusion import DiffusionRegressor
from rulforge.components._registry import (
    DECODERS,
    ENCODERS,
    REGRESSORS,
    build_decoder,
    build_encoder,
    build_regressor,
    selection_name,
)
from rulforge.configs import load_config
from rulforge.data.features import FeatureExtractor
from tools._legacy import train_method


def tensors(output):
    if torch.is_tensor(output):
        yield output
    else:
        for value in output:
            yield from tensors(value)


class ArchitectureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def check_module(self, builder, name, settings, args, expected, device, width=None):
        module = builder(name, **settings).to(device)
        original = dict(module.named_parameters())
        independent = builder(name, **settings).to(device)
        self.assertTrue(original)
        self.assertEqual(list(original), list(dict(independent.named_parameters())))
        self.assertTrue(all(a is not b for a, b in zip(module.parameters(), independent.parameters())))
        self.assertTrue(all(p.device.type == device for p in original.values()))
        if width is not None:
            self.assertEqual(module.output_size, width)
        values = list(tensors(module(*args)))
        self.assertEqual([tuple(x.shape) for x in values], expected)
        self.assertTrue(all(torch.isfinite(x).all().item() for x in values))
        sum(x.float().pow(2).mean() for x in values).backward()
        active = [p.grad for p in module.parameters() if p.grad is not None]
        self.assertTrue(active)
        self.assertTrue(all(torch.isfinite(g).all().item() for g in active))
        self.assertTrue(any(g.abs().sum().item() > 0 for g in active))
        with io.BytesIO() as stream:
            torch.save(module.state_dict(), stream)
            stream.seek(0)
            independent.load_state_dict(torch.load(stream, map_location=device), strict=True)
        for key, value in module.state_dict().items():
            self.assertTrue(torch.equal(value, independent.state_dict()[key]), key)
        module.eval()
        independent.eval()
        torch.manual_seed(17)
        reference = list(tensors(module(*args)))
        torch.manual_seed(17)
        restored = list(tensors(independent(*args)))
        for a, b in zip(reference, restored):
            self.assertTrue(torch.allclose(a, b), name)

    def check_architectures(self, device):
        torch.manual_seed(31)
        signal = torch.randn(3, 8, 4, device=device)
        vector = torch.randn(3, 4, device=device)
        column = (3, 1)
        vector_shape, sequence, distribution = [(3, 4)], [(3, 8, 4)], [(3, 4), (3, 4)]
        normal = [column, column]
        cnn = dict(in_channels=4, base_filters=4, kernel_size=3, num_layers=2,
                   seq_len=8, latent_dim=4, dropout=0.1)
        encoders = {
            "gated_transformer": (dict(seq_size=8, in_chans=4, embed_dim=8, head_output=4,
                                       depth=1, num_heads=2), (signal,), vector_shape, 4),
            "stacked_lstm": (dict(hidden_sizes=(5, 4)), (signal,), vector_shape, 4),
            "lstm": (dict(hidden_dim=4), (signal,), vector_shape, 4),
            "bidirectional_lstm": (dict(hidden_dim=2), (signal,), vector_shape, 4),
            "bayesian_lstm": (dict(hidden_dim=4), (signal, False), sequence, 4),
            "masked_variational_lstm": (dict(hidden_dim=6, latent_dim=4), (signal,), distribution, 4),
            "probabilistic_lstm": (dict(seq_len=8, num_hidden2_lstm=4, attention=True), (signal,), distribution, 4),
            "diffusion_lstm": (dict(seq_len=8), (signal,), distribution, 4),
            "lstm_state": (dict(input_dim=4, num_layers=2, hidden_dim=4),
                            (signal,), [(3, 8, 4), (2, 3, 4), (2, 3, 4)], 4),
            "projected_state_lstm": (dict(projection_dim=4, hidden_dim=8), (signal,), vector_shape, 4),
            "pooled_conv": (dict(embed_dim=4), (signal,), vector_shape, 4),
            "convolutional": (dict(cnn, norm_outputs=True), (signal.transpose(1, 2),), vector_shape, 4),
            "convolutional_rbm": (dict(channels=4, filters=5), (signal,), [(3, 5, 6)], 5),
            "feature_sequence_mlp": (dict(latent_dim=4), (signal,), sequence * 2, 4),
            "variational_dense": (dict(latent_dim=4), (signal,), sequence * 2, 4),
            "sam_bigru": (dict(hidden_dim=4), (signal,), sequence * 2, 4),
            "similarity_attention": (dict(hidden_dims=[6, 4], num_heads=2), (signal,), sequence, 4),
        }
        catalog_widths = {"CNLSTM": 50, "InceptionTime": 128, "MVCNN": 200}
        for method, width in catalog_widths.items():
            config = load_config(method)
            selection = config["architectures"]["encoder"]
            options = dict(config["architecture"], input_shape=(8, 4))
            if method == "MVCNN":
                options.pop("dropout")  # Applied by the dense readout.
            if isinstance(selection, dict):
                options.update(selection["hyperparameters"])
            name = selection_name(selection)
            encoders[name] = (options, (signal,), [(3, width)], width)
        bayesrul_signal = torch.randn(3, 11, 18, device=device)
        encoders["inception_conv2d"] = (dict(input_shape=(11, 18)), (bayesrul_signal,), [(3, 64)], 64)
        if "qdr_temporal" in ENCODERS:
            encoders["qdr_temporal"] = (dict(input_shape=(8, 4), bottleneck="mlp"),
                                        (signal,), vector_shape, 4)
        self.assertLessEqual(set(encoders), set(ENCODERS))
        for name, (options, args, expected, width) in encoders.items():
            with self.subTest(device=device, encoder=name):
                if not any(key in options for key in ("input_shape", "input_size", "in_channels", "channels", "in_chans")):
                    options["input_dim"] = 4
                self.check_module(build_encoder, name, options, args, expected, device, width)

        regressors = {
            "linear": ({}, (vector,), [column]),
            "mlp": (dict(hidden_dims=[]), (vector,), [column]),
            "mlp_vector": (dict(hidden_dims=[6], activation="tanh"), (vector,), [(3,)]),
            "dense_column": (dict(hidden_dims=[6]), (vector,), [column]),
            "affine": ({}, (vector,), [column]),
            "tanh_mlp": ({}, (vector,), [column]),
            "convolutional_mlp": ({}, (vector,), [(3,)]),
            "sigmoid_linear": ({}, (vector,), [column]),
            "evidential": ({}, (vector,), [column] * 4),
            "recurrent_mlp": ({}, (vector,), [(3,)]),
            "contrastive_mlp": (dict(hidden_dims=(6, 3), dropout=.1), (vector,), [(3,)]),
            "siamese_mlp": ({}, (vector,), [(3,)]),
            "bayesian_mlp": ({}, (vector, False), normal),
            "gaussian_mlp": (dict(output_dim=1), (vector,), normal),
            "positive_gaussian": ({}, (vector,), normal),
            "gaussian_linear": ({}, (vector, vector.abs()), [(3,), (3,)]),
            "gru": ({}, (signal,), [column]),
            "lstm_readout": ({}, (signal,), [column]),
            "masked_linear": ({}, (signal,), [(3, 8, 1)]),
        }
        self.assertLessEqual(set(regressors), set(REGRESSORS))
        for name, (options, args, expected) in regressors.items():
            with self.subTest(device=device, regressor=name):
                self.check_module(build_regressor, name, dict(options, input_dim=4), args, expected, device)

        hidden_state = tuple(torch.randn(2, 3, 4, device=device) for _ in range(2))
        decoders = {
            "recurrent": (dict(latent_dim=4, seq_len=8, output_dim=4), (vector,), sequence),
            "koopman_lstm": (dict(latent_dim=4, seq_len=8, output_dim=4), (vector,), sequence),
            "seq2seq_lstm": (dict(input_size=4, num_layers=2, num_hidden=4, seq_len=8, attention_size=4),
                             (signal[:, -1:], signal, hidden_state), [column, (3, 8)]),
            "convolutional": (cnn, (vector,), [(3, 4, 8)]),
            "variational_mlp": (dict(latent_dim=4, output_dim=4), (signal,), sequence),
            "one_hidden_sequence_mlp": (dict(latent_dim=4, output_dim=4), (signal,), sequence),
            "conditional_generator": (dict(n_features=4, seq_len=8, noise_dim=4),
                                      (vector, vector[:, 0]), [(3, 4, 8)]),
            "gaussian_mlp": (dict(input_dim=4, output_dim=4), (vector,), distribution),
            "similarity_attention": (dict(latent_dim=4, output_dim=4, hidden_dims=[4, 6], num_heads=2),
                                     (signal,), sequence),
        }
        self.assertLessEqual(set(decoders), set(DECODERS))
        for name, (options, args, expected) in decoders.items():
            with self.subTest(device=device, decoder=name):
                self.check_module(build_decoder, name, options, args, expected, device)

    def test_cpu_architectures(self):
        self.check_architectures("cpu")


    def test_projected_recurrence_with_and_without_convolution(self):
        signal = torch.randn(3, 8, 4)
        for layers in (0, 1):
            with self.subTest(convolution_layers=layers):
                options = dict(input_shape=(8, 4), recurrent_widths=[4, 3], projection_shape=(4, 5),
                               dropout=.2, dense_widths=[6], dense_activation="elu")
                if layers:
                    options.update(convolution_layers=layers, convolution_width=4, kernel_size=2, pool_size=2)
                encoder = build_encoder("recurrent_projection", **options)
                result = encoder(signal)
                self.assertEqual(tuple(result.shape), (3, 6))
                result.sum().backward()
                self.assertTrue(all(torch.isfinite(p.grad).all().item() for p in encoder.parameters()))

    def test_point_vector_rejects_multioutput_geometry(self):
        for option in ("mlp", "mlp_vector", "tanh_mlp"):
            with self.subTest(option=option):
                with self.assertRaisesRegex(ValueError, "out_dim"):
                    build_regressor(option, input_dim=4, out_dim=2, validate_only=True)

    def test_gaussian_scale_and_temporal_diffusion_gradients(self):
        signal = torch.randn(3, 8, 4)
        settings = dict(input_dim=4, seq_len=8, num_layers_1_lstm=1,
                        num_hidden_1_lstm=5, num_hidden2_lstm=3)
        gaussian = build_encoder("probabilistic_lstm", **settings)
        raw = torch.tensor([-20., 0., 10.])
        with torch.no_grad():
            gaussian.log_sigma_head.weight.zero_()
            gaussian.log_sigma_head.bias.copy_(raw)
        _, scale = gaussian(signal)
        self.assertTrue(torch.allclose(scale, (raw.clamp(-10., 5.).exp() + 1e-4).expand_as(scale)))
        scale.sum().backward()
        self.assertTrue(torch.equal(gaussian.log_sigma_head.bias.grad, torch.tensor([0., 3., 0.])))

        diffusion = build_encoder("diffusion_lstm", **settings).eval()
        head = build_regressor("gaussian_linear", input_dim=3)
        raw_diffusion = torch.tensor([-4., 0., 3.])
        with torch.no_grad():
            diffusion.beta_head.weight.zero_()
            diffusion.beta_head.bias.copy_(raw_diffusion)
            head.linear.weight.fill_(0.5)
            head.linear.bias.fill_(50.)
        model = DiffusionRegressor(diffusion, head).eval()
        _, beta = diffusion(signal)
        self.assertTrue(torch.allclose(beta, torch.nn.functional.softplus(raw_diffusion).expand_as(beta)))
        _, short = model(signal, horizon=1.)
        _, long = model(signal, horizon=4.)
        self.assertTrue(torch.allclose(long, 2 * short))
        _, inferred = model(signal)
        inferred.sum().backward()
        self.assertIsNone(diffusion.mu_head.bias.grad)
        self.assertIsNone(head.linear.bias.grad)
        self.assertTrue((diffusion.beta_head.bias.grad > 0).all().item())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device is unavailable")
    def test_cuda_architectures(self):
        self.check_architectures("cuda")

    def test_registry_rejects_invalid_configurations(self):
        with self.assertRaisesRegex(ValueError, "Unknown architecture"):
            build_encoder("made_up", input_dim=4)
        with self.assertRaisesRegex(ValueError, "unexpected keyword"):
            build_encoder("stacked_lstm", input_dim=4, typo=0)
        with self.assertRaisesRegex(ValueError, "dropout"):
            build_encoder("stacked_lstm", input_dim=4, dropout=-0.1)
        with self.assertRaisesRegex(ValueError, "must contain positive"):
            build_encoder("stacked_lstm", input_dim=4, hidden_sizes=[])
        with self.assertRaisesRegex(ValueError, "requires vector"):
            build_regressor("linear", input_dim=4, input_kind="normal")
        with self.assertRaisesRegex(ValueError, "returns point_column"):
            build_regressor("linear", input_dim=4, prediction_kind="normal")
        with self.assertRaisesRegex(ValueError, "out_dim"):
            build_regressor("affine", input_dim=4, out_dim=2)
        with self.assertRaisesRegex(ValueError, "out_dim"):
            build_regressor({"name": "affine", "hyperparameters": {"out_dim": 2}}, input_dim=4)
        with self.assertRaisesRegex(ValueError, "latent_dim"):
            build_decoder({"name": "recurrent", "hyperparameters": {"latent_dim": 8}},
                          latent_dim=4, seq_len=8, output_dim=4)
        with self.assertRaisesRegex(ValueError, "Unknown configuration key"):
            load_config("lstm", overrides={"architectures": {"unknown_role": "linear"}})

    def test_alternative_architectures_through_dispatch(self):
        x, y = torch.randn(4, 32, 2), torch.rand(4)
        loader = DataLoader(TensorDataset(x, y), batch_size=4)
        extractor = FeatureExtractor(features=["rms"], patch_size=8)
        feature_calls = []
        extractor.register_forward_hook(lambda *args: feature_calls.append(1))
        config = {"architectures": {
            "encoder": {"name": "bidirectional_lstm", "hyperparameters": {"hidden_dim": 5}},
            "regressor": {"name": "contrastive_mlp", "hyperparameters": {"hidden_dims": [8], "dropout": 0.0}},
        }}
        model = train_method(loader, loader, None, "lstm", config=config,
                             feature_extractor=extractor, load_architecture=True)
        prediction, representation = model.predict_with_representation(x)
        self.assertEqual(tuple(prediction.shape), (4,))
        self.assertEqual(tuple(representation.shape), (4, 10))
        self.assertEqual(feature_calls, [1])
        prediction.sum().backward()
        self.assertTrue(any(p.grad is not None for p in model.encoder.parameters()))

        settings = {"architectures": {
            "encoder": {"name": "probabilistic_lstm", "hyperparameters": {"num_hidden2_lstm": 6}},
            "regressor": {"name": "tanh_mlp", "hyperparameters": {"hidden_dims": [8]}},
        }}
        vae_loader = DataLoader(TensorDataset(x, y, y), batch_size=4)
        vae = train_method(vae_loader, vae_loader, None, "rvae", config=settings, load_architecture=True)
        self.assertEqual(vae.encoder.output_size, 6)
        reconstructed, mu, scale = vae.reconstruct(x, sample=False)
        self.assertEqual(tuple(reconstructed.shape), tuple(x.shape))
        self.assertEqual(tuple(mu.shape), tuple(scale.shape))
        pred, latent = vae(x, n_samples=3)
        self.assertEqual(tuple(pred.shape), (3, 4))
        self.assertEqual(tuple(latent.shape), (3, 4, 6))
        pred.mean().backward()
        self.assertTrue(any(p.grad is not None for p in vae.regressor.parameters()))

    def test_graph_readout_through_dispatch(self):
        samples = torch.randn(4, 12, 3)
        partition = {"samples": samples, "labels": torch.rand(4)}
        config = {"architecture": {"top_k": 3}, "architectures": {
            "regressor": {"name": "dense_column", "hyperparameters": {"hidden_dims": [5]}}}}
        algorithm = train_method(partition, partition, None, "STGNN", config=config, load_architecture=True)
        prediction, representation = algorithm.model.predict_with_representation(samples.transpose(1, 2))
        self.assertEqual(tuple(prediction.shape), (4, 1))
        self.assertEqual(representation.shape[1], algorithm.model.output_size)
        self.assertEqual(algorithm.model.fc[0].out_features, 5)
        prediction.sum().backward()
        self.assertIsNotNone(algorithm.model.fc[0].weight.grad)

    def test_sequential_vae_configures_label_and_latent_networks(self):
        x, y = torch.randn(4, 8, 2), torch.rand(4, 8)
        loader = DataLoader(TensorDataset(x, y), batch_size=4)
        options = {"architecture": {"hidden_dim": 5, "latent_dim": 2}, "architectures": {
            "label_encoder": {"name": "sam_bigru", "hyperparameters": {"hidden_dim": 3}},
            "prior": {"name": "gaussian_latent_mlp", "hyperparameters": {"hidden_dim": 7}},
            "posterior": {"name": "gaussian_latent_mlp", "hyperparameters": {"hidden_dim": 6}},
        }}
        model = train_method((loader, loader), loader, None, "sam_svae",
                             config=options, load_architecture=True)
        supervised, unsupervised = model.supervised, model.unsupervised
        self.assertEqual(supervised.label_encoder.output_size, 3)
        self.assertEqual(supervised.prior.net[0].in_features, 13)
        self.assertEqual(supervised.prior.net[0].out_features, 7)
        self.assertEqual(supervised.posterior.net[0].out_features, 6)
        self.assertIsNot(supervised.prior.net[0].weight, unsupervised.prior.net[0].weight)
        result = model(x, y)
        self.assertEqual(tuple(result["mu"].shape), (4, 8, 1))
        (result["mu"].mean() + result["mu_p"].mean()).backward()
        self.assertIsNotNone(supervised.label_encoder.gru_forward.weight_ih_l0.grad)
        self.assertIsNotNone(supervised.posterior.net[0].weight.grad)
        model.eval()
        self.assertEqual(tuple(model(x)["mu"].shape), (4, 8, 1))

    def test_rgcnu_scale_readout_is_configurable(self):
        samples = torch.randn(4, 12, 3)
        partition = {"samples": samples, "labels": torch.rand(4)}
        options = {"architectures": {
            "scale_regressor": {"name": "dense_column", "hyperparameters": {"hidden_dims": [5]}}}}
        algorithm = train_method(partition, partition, None, "RGCNU", config=options, load_architecture=True)
        point, scale = algorithm.model(samples.transpose(1, 2), train=True)
        self.assertEqual(tuple(point.shape), (4, 1))
        self.assertEqual(tuple(scale.shape), (4, 1))
        self.assertEqual(algorithm.model.fusion.fc2[0].out_features, 5)
        scale.sum().backward()
        self.assertIsNotNone(algorithm.model.fusion.fc2[0].weight.grad)


if __name__ == "__main__":
    unittest.main()
