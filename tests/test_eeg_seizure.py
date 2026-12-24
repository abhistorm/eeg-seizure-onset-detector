"""Unit tests: simulator, features, model, evaluation. Run: python -m pytest tests/ -q
(also runnable with python -m unittest discover -s tests)."""
import unittest

import numpy as np

from eeg_seizure.evaluate import (alarms_from_predictions, event_metrics,
                                  roc_auc, window_metrics)
from eeg_seizure.features import (FEATURE_NAMES, band_power, channel_features,
                                  extract_dataset, extract_windows, hjorth,
                                  line_length, spectral_entropy, window_features)
from eeg_seizure.model import (MLP, BandPowerThresholdBaseline, StandardScaler,
                               gradient_check, sigmoid)
from eeg_seizure.synth import (FS, N_CHANNELS, Recording, Seizure,
                               generate_cohort, generate_recording,
                               make_patient_params, patient_split)


class TestSynth(unittest.TestCase):
    def test_recording_shape_and_dtype(self):
        rng = np.random.default_rng(0)
        rec = generate_recording(rng, 0, make_patient_params(rng), duration_s=120)
        self.assertEqual(rec.signal.shape, (N_CHANNELS, 120 * FS))
        self.assertEqual(rec.signal.dtype, np.float32)
        self.assertAlmostEqual(rec.duration_s, 120.0)

    def test_seizures_inside_recording(self):
        recs = generate_cohort(n_patients=3, recordings_per_patient=2,
                               duration_s=180, seed=1)
        for rec in recs:
            self.assertGreaterEqual(len(rec.seizures), 1)
            for sz in rec.seizures:
                self.assertGreaterEqual(sz.onset_s, 0)
                self.assertLess(sz.onset_s, sz.offset_s)
                self.assertLessEqual(sz.offset_s, rec.duration_s + 1e-6)
                self.assertGreater(sz.start_freq_hz, sz.end_freq_hz)  # slowing

    def test_deterministic_with_seed(self):
        a = generate_cohort(2, 1, duration_s=60, seed=42)
        b = generate_cohort(2, 1, duration_s=60, seed=42)
        np.testing.assert_array_equal(a[0].signal, b[0].signal)

    def test_different_seed_differs(self):
        a = generate_cohort(2, 1, duration_s=60, seed=42)
        b = generate_cohort(2, 1, duration_s=60, seed=43)
        self.assertFalse(np.array_equal(a[0].signal, b[0].signal))

    def test_signal_finite_and_plausible_scale(self):
        recs = generate_cohort(2, 1, duration_s=120, seed=2)
        sig = recs[0].signal
        self.assertTrue(np.all(np.isfinite(sig)))
        self.assertGreater(sig.std(), 5)      # microvolt scale, not normalised away
        self.assertLess(sig.std(), 200)

    def test_extra_noise_increases_variance(self):
        clean = generate_cohort(2, 1, duration_s=60, seed=3)
        noisy = generate_cohort(2, 1, duration_s=60, seed=3, extra_noise_uv=20.0)
        self.assertGreater(noisy[0].signal.std(), clean[0].signal.std())

    def test_patient_split_disjoint_and_complete(self):
        split = patient_split(24, seed=11)
        sets = [set(split[k]) for k in ("train", "val", "test")]
        self.assertEqual(set.union(*sets), set(range(24)))
        self.assertEqual(sum(len(s) for s in sets), 24)  # no overlap

    def test_patient_split_sizes(self):
        split = patient_split(24, seed=11)
        self.assertEqual(len(split["test"]), 4)
        self.assertEqual(len(split["val"]), 4)
        self.assertEqual(len(split["train"]), 16)


class TestFeatures(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.window = rng.standard_normal((N_CHANNELS, 2 * FS)) * 20

    def test_window_feature_size_matches_names(self):
        feats = window_features(self.window, FS)
        self.assertEqual(feats.shape, (len(FEATURE_NAMES),))
        self.assertTrue(np.all(np.isfinite(feats)))

    def test_channel_features_shape(self):
        per_ch = channel_features(self.window, FS)
        self.assertEqual(per_ch.shape[0], N_CHANNELS)
        self.assertEqual(per_ch.shape[1] * 3, len(FEATURE_NAMES))

    def test_band_power_of_pure_tone(self):
        t = np.arange(2 * FS) / FS
        x = np.sin(2 * np.pi * 10 * t)[None, :] * 10  # 10 Hz -> alpha
        per_ch = channel_features(x, FS)
        names = [n[len("mean_"):] for n in FEATURE_NAMES[:len(FEATURE_NAMES) // 3]]
        rel_alpha = per_ch[0, names.index("rel_power_alpha")]
        rel_delta = per_ch[0, names.index("rel_power_delta")]
        self.assertGreater(rel_alpha, 0.8)
        self.assertLess(rel_delta, 0.05)

    def test_band_power_integration(self):
        freqs = np.linspace(0, 100, 201)  # df = 0.5
        psd = np.ones_like(freqs)
        self.assertAlmostEqual(band_power(psd, freqs, 8, 13), 5.0, places=6)

    def test_hjorth_sine_mobility(self):
        t = np.arange(2 * FS) / FS
        x = np.sin(2 * np.pi * 10 * t)[None, :]
        mobility, complexity = hjorth(x)
        expected = 2 * np.sin(np.pi * 10 / FS)  # discrete derivative ratio
        self.assertAlmostEqual(mobility[0], expected, delta=0.01)
        self.assertAlmostEqual(complexity[0], 1.0, delta=0.05)

    def test_line_length_constant_signal(self):
        x = np.ones((2, 100))
        np.testing.assert_allclose(line_length(x), 0.0)

    def test_spectral_entropy_bounds(self):
        flat = np.ones((1, 64))
        peaked = np.zeros((1, 64)); peaked[0, 0] = 1.0
        self.assertAlmostEqual(spectral_entropy(flat)[0], 1.0, places=6)
        self.assertLess(spectral_entropy(peaked)[0], 0.01)

    def test_extract_windows_labels(self):
        recs = generate_cohort(1, 1, duration_s=180, seed=5)
        X, y, starts = extract_windows(recs[0])
        self.assertEqual(X.shape[0], len(y))
        self.assertEqual(len(starts), len(y))
        self.assertGreater(y.sum(), 0)                 # some ictal windows
        self.assertLess(y.sum(), len(y))               # and some background
        self.assertAlmostEqual(starts[1] - starts[0], 1.0)  # 1 s stride

    def test_extract_dataset_recording_index(self):
        recs = generate_cohort(2, 2, duration_s=90, seed=6)
        X, y, starts, rec_idx = extract_dataset(recs)
        self.assertEqual(set(rec_idx.tolist()), {0, 1, 2, 3})
        self.assertEqual(X.shape[1], len(FEATURE_NAMES))


class TestModel(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.X = rng.standard_normal((200, 12))
        self.y = (self.X[:, 0] + self.X[:, 1] > 0).astype(int)

    def test_sigmoid_bounds(self):
        out = sigmoid(np.array([-100.0, 0.0, 100.0]))
        self.assertAlmostEqual(out[1], 0.5)
        self.assertTrue(np.all((out >= 0) & (out <= 1)))

    def test_scaler_standardises(self):
        scaler = StandardScaler().fit(self.X * 5 + 3)
        Z = scaler.transform(self.X * 5 + 3)
        np.testing.assert_allclose(Z.mean(axis=0), 0, atol=1e-9)
        np.testing.assert_allclose(Z.std(axis=0), 1, atol=1e-9)

    def test_scaler_constant_column_safe(self):
        X = np.column_stack([self.X, np.ones(len(self.X))])
        Z = StandardScaler().fit_transform(X)
        self.assertTrue(np.all(np.isfinite(Z)))

    def test_gradient_check(self):
        model = MLP(12, hidden=(16, 8), seed=1)
        err = gradient_check(model, self.X[:48], self.y[:48])
        self.assertLess(err, 1e-5)

    def test_mlp_learns_separable_problem(self):
        model = MLP(12, hidden=(32, 16), seed=2)
        history = model.fit(self.X, self.y, epochs=40)
        self.assertLess(history[-1], history[0])
        acc = np.mean((model.predict_proba(self.X) >= 0.5).astype(int) == self.y)
        self.assertGreater(acc, 0.9)

    def test_predict_proba_range(self):
        model = MLP(12, hidden=(8, 4), seed=0)
        p = model.predict_proba(self.X)
        self.assertEqual(p.shape, (len(self.X),))
        self.assertTrue(np.all((p >= 0) & (p <= 1)))

    def test_pos_weight_default_handles_imbalance(self):
        y = np.zeros(200, dtype=int); y[:10] = 1
        model = MLP(12, hidden=(16, 8), seed=0)
        history = model.fit(self.X, y, epochs=5)  # must not crash / NaN
        self.assertTrue(np.all(np.isfinite(history)))

    def test_baseline_fits_and_predicts(self):
        base = BandPowerThresholdBaseline(feature_index=0).fit(self.X, self.y)
        pred = base.predict(self.X)
        self.assertEqual(set(pred.tolist()) <= {0, 1}, True)
        self.assertGreater(base.train_f1_, 0.5)


class TestEvaluate(unittest.TestCase):
    def test_roc_auc_perfect_and_random(self):
        y = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])), 1.0)
        self.assertAlmostEqual(roc_auc(y, np.array([0.9, 0.8, 0.2, 0.1])), 0.0)
        self.assertAlmostEqual(roc_auc(y, np.array([0.5, 0.5, 0.5, 0.5])), 0.5)

    def test_window_metrics_counts(self):
        y = np.array([1, 1, 0, 0]); pred = np.array([1, 0, 1, 0])
        m = window_metrics(y, pred)
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["tn"]), (1, 1, 1, 1))
        self.assertAlmostEqual(m["f1"], 0.5)

    def test_alarms_require_consecutive(self):
        starts = np.arange(10, dtype=float)
        pred = np.array([1, 1, 0, 1, 1, 1, 0, 0, 1, 1])
        self.assertEqual(alarms_from_predictions(starts, pred, 3, 30.0), [5.0])

    def test_alarms_refractory_suppression(self):
        starts = np.arange(100, dtype=float)
        pred = np.ones(100, dtype=int)
        alarms = alarms_from_predictions(starts, pred, 3, 30.0)
        self.assertTrue(all(b - a >= 30 for a, b in zip(alarms, alarms[1:])))

    def _toy_recording(self):
        sig = np.zeros((N_CHANNELS, 300 * FS), dtype=np.float32)
        return Recording(patient_id=0, signal=sig, fs=FS,
                         seizures=[Seizure(100.0, 140.0, (2, 3), 12.0, 3.0, 80.0)])

    def test_event_metrics_detected_with_latency(self):
        rec = self._toy_recording()
        starts = np.arange(299, dtype=float)
        pred = ((starts >= 105) & (starts <= 130)).astype(int)
        m = event_metrics([rec], [(starts, pred)])
        self.assertEqual(m["detected"], 1)
        self.assertEqual(m["sensitivity"], 1.0)
        self.assertAlmostEqual(m["median_latency_s"], 7.0)  # alarm at 107
        self.assertEqual(m["false_alarms"], 0)

    def test_event_metrics_false_alarm_and_miss(self):
        rec = self._toy_recording()
        starts = np.arange(299, dtype=float)
        pred = ((starts >= 10) & (starts <= 20)).astype(int)  # only pre-onset
        m = event_metrics([rec], [(starts, pred)])
        self.assertEqual(m["detected"], 0)
        self.assertGreaterEqual(m["false_alarms"], 1)
        self.assertGreater(m["false_alarms_per_hour"], 0)

    def test_event_metrics_no_predictions(self):
        rec = self._toy_recording()
        starts = np.arange(299, dtype=float)
        m = event_metrics([rec], [(starts, np.zeros(299, dtype=int))])
        self.assertEqual(m["sensitivity"], 0.0)
        self.assertEqual(m["false_alarms_per_hour"], 0.0)
        self.assertIsNone(m["median_latency_s"])


if __name__ == "__main__":
    unittest.main()
