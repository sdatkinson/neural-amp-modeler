"""Compact weight JSON must recover the original float32 bits."""

import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from nam.hooks import ExportModelDictPostHook
from nam.models.content_hash import weights_hash
from nam.models.exportable import Exportable, _compact_model_weights


class _Model(Exportable):
    def __init__(self, weights):
        super().__init__()
        self.weights = weights
        self.training = True

    def eval(self):
        self.train(False)

    def train(self, training):
        self.training = training

    def _export_weights(self):
        return self.weights

    def _export_config(self):
        return {"head_scale": 1.2345678901234567}

    def _export_input_output(self):
        return np.zeros(2), np.zeros(2)


def _dumps(model_dict):
    return json.dumps(_compact_model_weights(model_dict))


class TestExportJson(unittest.TestCase):
    def assert_float32_bits_equal(self, actual, expected):
        np.testing.assert_array_equal(
            np.asarray(actual, dtype=np.float32).view(np.uint32),
            expected.view(np.uint32),
        )

    def test_float32_bit_patterns(self):
        rng = np.random.default_rng(20261203)
        bits = np.concatenate(
            [
                np.array(
                    [
                        0,
                        0x80000000,
                        1,
                        0x80000001,
                        0x007FFFFF,
                        0x00800000,
                        0x7F7FFFFF,
                        0xFF7FFFFF,
                        0x3F800001,
                        0x3F7FFFFF,
                    ],
                    dtype=np.uint32,
                ),
                rng.integers(0, 2**32, 100000, dtype=np.uint32),
            ]
        )
        weights = bits.view(np.float32)
        weights = weights[np.isfinite(weights)]
        model_dict = _Model(weights)._get_export_dict()
        original = copy.deepcopy(model_dict)
        decoded = json.loads(_dumps(model_dict))
        self.assert_float32_bits_equal(decoded["weights"], weights)
        self.assertEqual(model_dict, original)

    def test_export_is_smaller_without_changing_other_numbers(self):
        weights = np.random.default_rng(42).standard_normal(4096).astype(np.float32)
        for extension in (".nam",):
            with self.subTest(extension=extension), TemporaryDirectory() as tmpdir:
                model = _Model(weights)
                model.FILE_EXTENSION = extension
                metadata = {"measurement": 0.12345678901234567, "name": 'Amp "A"'}
                model.export(tmpdir, other_metadata=metadata)
                text = Path(tmpdir, "model" + extension).read_text()
                decoded = json.loads(text)
                baseline = {**decoded, "weights": weights.tolist()}
                old_text = json.dumps(baseline)
                self.assertLess(len(text), 0.65 * len(old_text))
                self.assert_float32_bits_equal(decoded["weights"], weights)
                self.assertEqual(decoded["config"], model._export_config())
                for key, value in metadata.items():
                    self.assertEqual(decoded["metadata"][key], value)
                self.assertEqual(decoded["metadata"]["weights_hash"], weights_hash(decoded))
                self.assertEqual(weights_hash(decoded), weights_hash(baseline))
                self.assertIsInstance(decoded["weights"][0], float)
                self.assertTrue(model.training)

    def test_float64_weights_keep_full_precision(self):
        # Even float64 values originating in float32 must stay exact as float64.
        weights = np.array([np.float32(0.1), np.pi, 1e-100, 1e100], dtype=np.float64)
        decoded = json.loads(_dumps(_Model(weights)._get_export_dict()))
        np.testing.assert_array_equal(
            np.asarray(decoded["weights"], dtype=np.float64).view(np.uint64),
            weights.view(np.uint64),
        )

    def test_hooks_see_original_values_and_keep_their_extra_precision(self):
        weights = np.array([0.1, 0.2], dtype=np.float32)
        model = _Model(weights)
        calls = []

        class ScaleHook(ExportModelDictPostHook):
            def apply(self, model_dict):
                calls.append(model_dict["weights"][:])
                model_dict["weights"][-1] *= 1.2345678901234567
                return {**model_dict, "hooked": True}

        model.export_model_dict_post_hooks.append(ScaleHook())
        with TemporaryDirectory() as tmpdir:
            model.export(tmpdir)
            decoded = json.loads(Path(tmpdir, "model.nam").read_text())
        self.assertEqual(calls, [weights.tolist()])
        self.assertTrue(decoded["hooked"])
        self.assertEqual(decoded["metadata"]["weights_hash"], weights_hash(decoded))
        self.assertEqual(
            decoded["weights"][-1], float(weights[-1]) * 1.2345678901234567
        )
        self.assert_float32_bits_equal(decoded["weights"][:1], weights[:1])

    def test_nested_models_and_metadata(self):
        weights = np.array([0.1, -0.2], dtype=np.float32)
        child = _Model(weights)._get_export_dict()
        container = {
            "architecture": "SlimmableContainer",
            "config": {"submodels": [{"max_value": 1.0, "model": child}]},
            "weights": [],
            # A user metadata object resembling a model must not be compacted.
            "metadata": {"reference": copy.deepcopy(child)},
        }
        original = copy.deepcopy(container)
        decoded = json.loads(_dumps(container))
        self.assertEqual(
            decoded["config"]["submodels"][0]["model"]["weights"], [0.1, -0.2]
        )
        self.assertEqual(decoded["metadata"], original["metadata"])
        self.assertEqual(container, original)
        finalized = _Model(weights)._finalize_export_model_dict(container)
        self.assertEqual(finalized["metadata"]["weights_hash"], weights_hash(original))
        self.assertEqual(weights_hash(finalized), weights_hash(original))

    def test_sequential_preserves_child_dtypes_and_hash(self):
        weights32 = np.array([0.1, -0.2], dtype=np.float32)
        weights64 = np.array([np.float32(0.1), np.pi], dtype=np.float64)
        container = {
            "architecture": "Sequential",
            "config": {"models": [
                _Model(weights32)._get_export_dict(),
                _Model(weights64)._get_export_dict(),
            ]},
            "metadata": {},
            "weights": [],
        }
        original_hash = weights_hash(container)
        finalized = _Model(weights32)._finalize_export_model_dict(container)
        decoded = json.loads(json.dumps(finalized))
        children = decoded["config"]["models"]
        self.assert_float32_bits_equal(children[0]["weights"], weights32)
        np.testing.assert_array_equal(
            np.asarray(children[1]["weights"], dtype=np.float64).view(np.uint64),
            weights64.view(np.uint64),
        )
        self.assertEqual(decoded["metadata"]["weights_hash"], original_hash)
        self.assertEqual(weights_hash(decoded), original_hash)

    def test_empty_and_nonfinite_weights(self):
        self.assertEqual(
            json.loads(
                _dumps(_Model(np.array([], dtype=np.float32))._get_export_dict())
            )["weights"],
            [],
        )
        weights = np.array([np.nan, np.inf, -np.inf], dtype=np.float32)
        decoded = json.loads(_dumps(_Model(weights)._get_export_dict()))
        np.testing.assert_array_equal(decoded["weights"], weights)


if __name__ == "__main__":
    unittest.main()
