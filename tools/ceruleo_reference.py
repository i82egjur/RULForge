"""Optional equivalent-weight CPU tests against a local CeRULEo Git checkout.

Run with the existing test environment containing TensorFlow 2.x. TensorFlow
is imported here only and is never required by RULForge.
"""
import argparse
import ast
import importlib.util
from pathlib import Path
import re
import sys
import subprocess
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from rulforge import load_config
from rulforge import models
from rulforge.architectures.components.keras_compat import CatalogLSTM
from rulforge.losses.multitask import RULFailureLoss
from rulforge.trainers._state import binary_event_targets


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _historical_symbols(checkout, tree_path, symbols, namespace):
    code = subprocess.check_output(["git", "-C", str(checkout), "show", tree_path], text=True)
    tree = ast.parse(code, filename=tree_path)
    tree.body = [statement for statement in tree.body if getattr(statement, "name", None) in symbols]
    assert len(tree.body) == len(symbols)
    exec(compile(tree, tree_path, "exec"), namespace)
    return namespace


def _multitask_support(checkout, keras, tf):
    losses = ModuleType("ceruleo.models.keras.losses")
    losses.__dict__.update(_historical_symbols(
        checkout, "0e18ac3dbd7a1bf377b2584f70819481479f52bf:ceruleo/models/keras/losses.py",
        {"weighted_binary_cross_entropy", "time_to_failure_rul"},
        dict(K=keras.backend, tf=tf, mse=keras.losses.mse)))
    dataset = ModuleType("ceruleo.models.keras.dataset")
    # The pinned catalog only uses the historic base to hold the data shape
    # and call compile before applying the specialized objective.
    class ReferenceTrainable:
        def __init__(self, window, batch_size, step, transformer, *args, **kwargs):
            self.window = window
            self.transformer = transformer

        def compile(self):
            self.model.compile(optimizer=keras.optimizers.Adam(lr=0.001), loss="mse")

    dataset.KerasTrainableModel = ReferenceTrainable
    sys.modules[losses.__name__] = losses
    sys.modules[dataset.__name__] = dataset
    from sklearn.base import BaseEstimator, TransformerMixin

    transformer = _historical_symbols(
        checkout, "9c0b5cfe685c1173a9c615ccabbb7faf7c618eda:rul_pm/transformation/target.py",
        {"TTEBinarizer"}, dict(BaseEstimator=BaseEstimator, TransformerMixin=TransformerMixin))
    labels = np.array([0., 0.199, 0.2, 0.201, 1.], dtype="float32")
    expected = transformer["TTEBinarizer"]().transform(labels)
    actual = binary_event_targets(torch.from_numpy(labels), {"failure": .2})
    np.testing.assert_array_equal(expected, actual[:, 1].numpy())
    sample = np.array([[.31, 0.], [.34, .7], [.45, .3], [.6, .8], [.1, 1.]], dtype="float32")
    native = torch.tensor(sample, requires_grad=True)
    actual_loss = RULFailureLoss()(native, actual)
    actual_loss.backward()
    tf_sample = tf.convert_to_tensor(sample)
    with tf.GradientTape() as tape:
        tape.watch(tf_sample)
        expected_loss = losses.time_to_failure_rul({0: 1., 1: 2.})(tf.convert_to_tensor(actual.numpy()), tf_sample)
    np.testing.assert_allclose(actual_loss.item(), expected_loss.numpy(), atol=1e-6)
    np.testing.assert_allclose(native.grad.numpy(), tape.gradient(expected_loss, tf_sample).numpy(), atol=1e-6)
    print("MultiTaskRUL historical target, composite loss and loss gradient match", flush=True)


def _recurrent_dropout(tf, native, reference, sample, keras_layers):
    rng = np.random.RandomState(71)
    masks = [(rng.random_sample((sample.shape[0], layer.units)) >= .2).astype("float32") / .8
             for layer in keras_layers for _ in range(4)]
    for index, layer in enumerate(keras_layers):
        group = [tf.convert_to_tensor(mask) for mask in masks[index * 4:(index + 1) * 4]]
        layer.cell.get_recurrent_dropout_mask_for_cell = (
            lambda inputs, training, count, group=group: group)
    mask_stream = iter(masks)
    with patch("rulforge.architectures.components.keras_compat.F.dropout",
               side_effect=lambda *args, **kwargs: torch.from_numpy(next(mask_stream))):
        actual = native.train()(torch.from_numpy(sample)).detach().numpy()
    assert next(mask_stream, None) is None
    expected = reference(sample, training=True).numpy()
    np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=1e-5)
    print("MultiTaskRUL fixed recurrent masks, training output_max_error={:.9g}".format(
        np.max(np.abs(actual - expected))), flush=True)


def _groups(keras, model, name):
    groups = {}
    seen = set()

    def visit(container):
        for layer in container.layers:
            if id(layer) in seen:
                continue
            seen.add(id(layer))
            if isinstance(layer, keras.layers.Bidirectional):
                groups.setdefault("lstm", []).extend((layer.forward_layer, layer.backward_layer))
            elif isinstance(layer, keras.Model):
                visit(layer)
            elif layer.__class__.__name__ == "ResidualShrinkageBlock":
                for block in (*layer.blocks, layer.shrinkage):
                    visit(block)
            elif layer.weights:
                groups.setdefault(layer.__class__.__name__.lower(), []).append(layer)

    def creation_order(layer):
        suffix = re.search(r"_(\d+)$", layer.name)
        return int(suffix.group(1)) if suffix else 0

    visit(model)
    for kind, values in groups.items():
        if kind != "lstm" and name != "MSWRLRCN":
            values.sort(key=creation_order)
    return groups


def _native_groups(model):
    groups = {}
    for layer in model.modules():
        if isinstance(layer, CatalogLSTM):
            kind = "lstm"
        elif isinstance(layer, nn.Conv1d):
            kind = "conv1d"
        elif isinstance(layer, nn.Conv2d):
            kind = "conv2d"
        elif isinstance(layer, nn.Linear):
            kind = "dense"
        elif hasattr(layer, "running_mean"):
            kind = "batchnormalization"
        else:
            continue
        groups.setdefault(kind, []).append(layer)
    # CatalogLSTM owns internal affine projections. Keras exposes them as
    # one recurrent weight bundle instead of separate dense layers.
    projections = {id(p) for lstm in groups.get("lstm", ())
                   for p in (lstm.input_projection, lstm.recurrent_projection)}
    groups["dense"] = [layer for layer in groups["dense"] if id(layer) not in projections]
    return groups


def _weights(rng, arrays, kind):
    result = [rng.normal(0., .08, value.shape).astype(value.dtype) for value in arrays]
    if kind == "batchnormalization":
        result[0] += 1.
        result[3] = np.abs(result[3]) + .5
    if kind == "dense" and len(result) == 2 and result[1].size == 1:
        result[1] += .4
    return result


def _copy(layer, arrays, kind):
    def assign(destination, array):
        assert tuple(destination.shape) == array.shape, (kind, destination.shape, array.shape)
        destination.copy_(torch.from_numpy(np.ascontiguousarray(array)))

    if kind == "lstm":
        input_kernel, recurrent_kernel, bias = arrays
        assign(layer.input_projection.weight, input_kernel.T)
        assign(layer.recurrent_projection.weight, recurrent_kernel.T)
        assign(layer.input_projection.bias, bias)
    elif kind == "batchnormalization":
        for value, array in zip((layer.weight, layer.bias, layer.running_mean, layer.running_var), arrays):
            assign(value, array)
    else:
        permutation = {"dense": (1, 0), "conv1d": (2, 1, 0), "conv2d": (3, 2, 0, 1)}
        assign(layer.weight, arrays[0].transpose(permutation[kind]))
        if len(arrays) == 2:
            assign(layer.bias, arrays[1])


def compare(keras, tf, name, native, reference, shape, explain=None):
    """Compare outputs, input gradients and independent parameter counts."""
    rng = np.random.RandomState(307)
    keras_groups, native_groups = _groups(keras, reference, name), _native_groups(native)
    assert set(keras_groups) == set(native_groups), (keras_groups.keys(), native_groups.keys())
    expected_count = int(sum(np.prod(value.shape) for value in reference.trainable_weights))
    assert expected_count == sum(p.numel() for p in native.parameters())
    with torch.no_grad():
        for kind, layers in keras_groups.items():
            assert len(layers) == len(native_groups[kind]), (kind, len(layers), len(native_groups[kind]))
            for keras_layer, torch_layer in zip(layers, native_groups[kind]):
                values = _weights(rng, keras_layer.get_weights(), kind)
                keras_layer.set_weights(values)
                _copy(torch_layer, values, kind)
    if name in ("MSWRLRCN", "MultiScaleConvolutional"):
        actual = sum(layer.regularization_loss() for layer in native.modules()
                     if hasattr(layer, "regularization_loss"))
        np.testing.assert_allclose(actual.item(), tf.add_n(reference.losses).numpy(),
                                   atol=1e-7, rtol=1e-6)
    sample = rng.normal(size=(3,) + shape).astype("float64" if name == "MVCNN" else "float32")
    # Ensure the ReLU readout exposes the trunk's signal and gradient.
    if name not in ("MVCNN", "MultiTaskRUL"):
        final = keras_groups["dense"][-1]
        expected = reference(sample, training=False).numpy()
        if (expected <= 0.).any():
            kernel, bias = final.get_weights()
            bias += 10.
            final.set_weights((kernel, bias))
            with torch.no_grad():
                _copy(native_groups["dense"][-1], (kernel, bias), "dense")
        assert (reference(sample, training=False).numpy() > 0.).all()
    x = torch.from_numpy(sample).requires_grad_()
    output = native.eval()(x)
    if isinstance(output, tuple):
        output = torch.cat(output, dim=1)
    output.sum().backward()
    xt = tf.convert_to_tensor(sample)
    with tf.GradientTape() as tape:
        tape.watch(xt)
        expected = reference(xt, training=False)
        loss = tf.reduce_sum(expected)
    grad = tape.gradient(loss, xt).numpy()
    np.testing.assert_allclose(output.detach().numpy(), expected.numpy(), atol=3e-6, rtol=1e-5)
    np.testing.assert_allclose(x.grad.numpy(), grad, atol=3e-6, rtol=1e-4)
    print("{} {} parameters={} output_max_error={:.9g} gradient_max_error={:.9g}".format(
        name, shape, expected_count, np.max(np.abs(output.detach().numpy() - expected.numpy())),
        np.max(np.abs(x.grad.numpy() - grad))), flush=True)
    if explain is not None:
        for actual_map, expected_map in zip(native.explain(torch.from_numpy(sample[0])),
                                            explain(sample[0])):
            np.testing.assert_allclose(actual_map.numpy(), expected_map, atol=3e-6, rtol=1e-4)
        print("XCM signed spatial and temporal explanation maps match", flush=True)
    if name == "MultiTaskRUL":
        targets = binary_event_targets(torch.tensor([0.1, 0.2, 0.6]), {"failure": .2})
        compiled = reference.compiled_loss(tf.convert_to_tensor(targets.numpy()), expected)
        np.testing.assert_allclose(RULFailureLoss()(output, targets).item(), compiled.numpy(), atol=1e-6)
        _recurrent_dropout(tf, native, reference, sample, keras_groups["lstm"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    import tensorflow as tf

    keras = tf.keras
    torch.set_num_threads(2)
    # Some catalog files use the standalone import spelling. Use the bundled
    # Keras implementation from this reference environment for both spellings.
    sys.modules.update({"keras": keras, "keras.layers": keras.layers, "keras.backend": keras.backend})
    if not hasattr(keras, "__version__"):
        keras.__version__ = "2"
    base = args.checkout / "ceruleo" / "models" / "keras"
    _load(base / "layers.py", "ceruleo.models.keras.layers")
    name = args.model
    if name == "MultiTaskRUL":
        _multitask_support(args.checkout, keras, tf)
    source = base / "catalog" / (name + ".py")
    upstream = _load(source, "ceruleo_reference_model")
    arch = load_config(name)["architecture"]
    original_factory = getattr(upstream, name, None) or getattr(upstream, name + "Model")
    for shape in ((30, 14), (40, 22)):
        keras.backend.clear_session()
        keras.backend.set_floatx("float32")
        factory = original_factory
        if name == "MVCNN":
            try:
                factory(shape, **arch)
            except ValueError as error:
                assert "size" in str(error).lower(), str(error)
            else:
                raise AssertionError("The original MVCNN reshape unexpectedly succeeded")
            old = "Reshape((input_shape[0], input_shape[1], window))"
            new = "Reshape((input_shape[0], input_shape[1], 1))"
            code = source.read_text()
            assert code.count(old) == 1
            keras.backend.clear_session()
            exec(compile(code.replace(old, new), str(source), "exec"), upstream.__dict__)
            keras.backend.set_floatx("float64")
            factory = upstream.MVCNN
        if name == "MultiTaskRUL":
            wrapper = factory(arch["layers_lstm"], arch["layers_dense"], shape[0], 32, 1,
                              SimpleNamespace(n_features=shape[1]), True, None)
            wrapper.model = wrapper.build_model()
            wrapper.compile()
            reference = wrapper.model
        else:
            reference = factory(shape, **arch)
        explain = None
        if name == "XCM":
            reference, extras = reference
            explain = lambda window: upstream.explain(extras, window)
        native = getattr(models, name)(shape, **arch)
        if name == "MVCNN":
            native = native.double()
        compare(keras, tf, name, native, reference, shape, explain=explain)


if __name__ == "__main__":
    main()
