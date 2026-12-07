import hashlib
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import model
import train
from analysis_worker import AnalysisWorker


def sample_data(path, seed=17, first_game=0, policy_point=7 * 15 + 8):
    boards = np.zeros((4, 15, 15), dtype=np.int8)
    boards[:, 2, 9] = 1
    masks = (boards == 0).reshape(-1, 225)
    policies = np.zeros((4, 225), dtype=np.float32)
    policies[:, policy_point] = 2
    np.savez(path, boards=boards, players=[-1] * 4, last_moves=[[2, 9]] * 4,
             legal_masks=masks, policies=policies, outcomes=[0, 2, 1, 1],
             game_ids=[f'freestyle:s{seed}:g{first_game}'] * 2 + [f'freestyle:s{seed}:g{first_game + 1}'] * 2,
             rules='freestyle',
             generation_spec=json.dumps({'rules': 'freestyle', 'seed': seed, 'depth': 1}))


class ModelContractTests(unittest.TestCase):
    def test_desktop_auto_selects_directml_or_reports_cpu_fallback(self):
        execution = []

        def create_session(path, sess_options, providers):
            execution.append((providers, sess_options))
            active = ['CPUExecutionProvider'] if len(execution) == 2 else providers
            def node(name, dims):
                return SimpleNamespace(name=name, shape=['batch', *dims], type='tensor(float)')
            return SimpleNamespace(
                get_providers=lambda: active,
                get_modelmeta=lambda: SimpleNamespace(custom_metadata_map=model.artifact_metadata('renju', 'max')),
                get_inputs=lambda: [node('features', [5, 15, 15])],
                get_outputs=lambda: [node('policy_logits', [225]), node('wdl_logits', [3])],
            )

        runtime = SimpleNamespace(
            get_available_providers=lambda: ['DmlExecutionProvider', 'CPUExecutionProvider'],
            InferenceSession=create_session, SessionOptions=SimpleNamespace,
            ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL='sequential'),
        )
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, onnxruntime=runtime), \
                patch.object(sys, 'platform', 'win32'):
            path = Path(folder) / 'renju-max.onnx'
            path.touch()
            directml = model.OnnxModel(path, 'renju', 'max', provider='auto')
            self.assertEqual(directml.provider, 'directml')
            self.assertIsNone(directml.provider_error)
            self.assertEqual(execution[0][1].execution_mode, 'sequential')
            self.assertFalse(execution[0][1].enable_mem_pattern)
            directml._session.get_providers = lambda: ['CPUExecutionProvider']
            self.assertEqual(directml.provider, 'cpu')
            self.assertIn('switched from directml to cpu', directml.provider_error)
            fallback = model.OnnxModel(path, 'renju', 'max', provider='auto')
            self.assertEqual(fallback.provider, 'cpu')
            self.assertIn('DmlExecutionProvider', fallback.provider_error)
            self.assertEqual(execution[2][0], ['CPUExecutionProvider'])
            with self.assertRaisesRegex(RuntimeError, 'CUDAExecutionProvider'):
                model.OnnxModel(path, 'renju', 'max', provider='cuda')

    def test_desktop_model_status_keeps_missing_custom_path_and_detects_arrival(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'renju-max.onnx'
            worker = AnalysisWorker('max', path, model_rules='renju')
            self.addCleanup(worker.close)
            self.assertEqual(worker.model_status('renju', 'max'), {'path': path, 'exists': False, 'explicit': True})
            self.assertIsNone(worker.model_file('renju', 'max'))
            self.assertIn(str(path), worker.load_model('renju')[1])
            path.touch()
            predictor = SimpleNamespace(provider='cpu')
            with patch('analysis_worker.OnnxModel', return_value=predictor):
                self.assertEqual(worker.load_model('renju'), (predictor, None))
            self.assertTrue(worker.model_status('renju', 'max')['exists'])
            self.assertFalse(worker.model_status('freestyle', 'max')['explicit'])

    def test_desktop_portable_weight_takes_precedence_over_user_install(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            appdata = root / 'user'
            exe = root / 'portable' / 'AlphaGoStyleGomoku.exe'
            user = appdata / 'AlphaGoStyleGomoku' / 'models' / 'renju-max.onnx'
            portable = exe.parent / 'models' / user.name
            worker = AnalysisWorker('max')
            self.addCleanup(worker.close)
            with patch.dict('os.environ', LOCALAPPDATA=str(appdata)), patch.object(sys, 'frozen', True, create=True), \
                    patch.object(sys, 'executable', str(exe)):
                self.assertEqual(worker.model_status('renju', 'max')['path'], user)
                user.parent.mkdir(parents=True, exist_ok=True)
                user.touch()
                self.assertEqual(worker.model_file('renju', 'max'), user)
                portable.parent.mkdir(parents=True)
                portable.touch()
                self.assertEqual(worker.model_file('renju', 'max'), portable)

    def test_distilled_slot_uses_its_own_file_and_native_architecture(self):
        with tempfile.TemporaryDirectory() as folder:
            models = Path(folder)
            ordinary = models / 'freestyle-light.onnx'
            student = models / 'freestyle-distilled-light.onnx'
            ordinary.touch()
            worker = AnalysisWorker('distilled-light')
            self.addCleanup(worker.close)
            with patch('analysis_worker.install_model_directory', return_value=models), \
                    patch('analysis_worker.OnnxModel') as loader:
                self.assertIsNone(worker.model_file('freestyle', 'distilled-light'))
                self.assertEqual(worker.model_file('freestyle', 'light'), ordinary)
                student.touch()
                self.assertIsNone(worker.model_file('renju', 'distilled-light'))
                worker.load_model('freestyle')
                loader.assert_called_once_with(student, 'freestyle', 'light', provider='cpu')

    def test_desktop_disabled_model_hint_keeps_loaded_max_session(self):
        worker = AnalysisWorker('max')
        self.addCleanup(worker.close)
        predictor = SimpleNamespace(provider='cpu')
        worker.model = predictor
        worker.model_key = ('renju', 'max')
        with patch.object(worker, 'load_model', wraps=worker.load_model) as load:
            worker.start(np.zeros((15, 15), dtype=np.int8), 1, 1, .1, rules='renju', allow_model=False)
            worker.future.result(timeout=3)
        load.assert_not_called()
        self.assertIs(worker.model, predictor)
        self.assertIsNone(worker.poll()['model_provider'])

    def test_features_keep_absolute_color_and_x_y_index(self):
        board = np.zeros((15, 15), dtype=np.int8)
        board[2, 9], board[11, 1] = 1, -1
        legal = board.reshape(225) == 0
        legal[6 * 15 + 10] = False
        features = model.encode_position(board, 1, legal, (11, 1))
        # Hand-placed black, white, last move and one extra masked point.
        self.assertEqual(features.shape, (5, 15, 15))
        self.assertEqual(features[0, 2, 9], 1)
        self.assertEqual(features[1, 11, 1], 1)
        self.assertTrue(features[2].all())
        self.assertEqual(np.argwhere(features[3]).tolist(), [[11, 1]])
        self.assertEqual(features[4, 6, 10], 0)
        self.assertTrue(np.array_equal(model.encode_position(board, -1, legal)[0], features[0]))
        self.assertFalse(model.encode_position(board, -1, legal)[2].any())

    def test_policy_softmax_masks_before_exponentiation(self):
        logits = np.full(225, 5000.0)
        legal = np.zeros(225, dtype=bool)
        legal[[2, 10]] = True
        logits[[2, 10]] = [1000.0, 1000.0 + np.log(3)]
        policy, wdl = model.normalize_predictions(logits, np.log([2, 1, 1]), legal)
        # Softmax over the two legal actions with a 1:3 weight ratio.
        np.testing.assert_allclose(policy[[2, 10]], [0.25, 0.75])
        self.assertFalse(policy[~legal].any())
        np.testing.assert_allclose(wdl, [0.5, 0.25, 0.25])

    def test_batched_inference_keeps_each_leaf_mask_and_mover(self):
        class HandScoredGraph:
            def run(self, output, inputs):
                features = inputs['features']
                policy = np.zeros((len(features), 225))
                logits = np.zeros((len(features), 3))
                logits[np.arange(len(features)), (features[:, 2, 0, 0] == 0).astype(int)] = np.log(2)
                return policy, logits

        runner = model.OnnxModel.__new__(model.OnnxModel)
        runner._session = HandScoredGraph()
        runner._temperature = 1.0
        boards = np.zeros((2, 15, 15), dtype=np.int8)
        boards[1, 0, 5] = 1
        masks = np.zeros((2, 225), dtype=bool)
        masks[0, [15, 8]], masks[1, [2, 17]] = True, True
        policy, wdl = runner.predict_batch(boards, [1, -1], masks, [[-1, -1], [0, 5]])
        # Uniform policy logits have exactly half the mass on each of the two allowed cells.
        np.testing.assert_allclose(policy, masks.astype(float) / 2)
        np.testing.assert_allclose(wdl, [[0.5, 0.25, 0.25], [0.25, 0.5, 0.25]])

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch is not installed')
    def test_torch_predictor_cpu_batch_reloads_weights_and_applies_calibration(self):
        import torch

        torch.set_num_threads(1)
        network = train.build_network('light').eval()
        with torch.no_grad():
            for weight in network.parameters():
                weight.zero_()
            network.wdl[-1].bias[:] = torch.log(torch.tensor([9., 1., 4.]))
        metadata = model.artifact_metadata('renju', 'light')
        metadata.update(calibration='temperature-scaled', wdl_temperature='2.0', calibration_report_sha256='a' * 64)
        boards = np.zeros((2, 15, 15), dtype=np.int8)
        boards[0, 3, 3] = 1
        masks = np.zeros((2, 225), dtype=bool)
        masks[0, [8, 15]], masks[1, [17, 31, 32]] = True, True
        moves = [[3, 3], [-1, -1]]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.pt'
            torch.save({'model': network.state_dict(), 'metadata': metadata}, path)
            predictor = train.TorchPredictor(path, 'renju', 'light', provider='cpu')
            policy, wdl = predictor.predict_batch(boards, [-1, 1], masks, moves)
            # Zero logits are uniform on each legal set. Temperature 2 square-roots WDL odds 9:1:4.
            np.testing.assert_allclose(policy, masks / np.array([[2], [3]]))
            np.testing.assert_allclose(wdl, [[1 / 2, 1 / 6, 1 / 3]] * 2, atol=1e-7)
            singleton = predictor.predict(boards[0], -1, masks[0], moves[0])
            np.testing.assert_allclose(singleton[0], policy[0])
            np.testing.assert_allclose(singleton[1], wdl[0])
            self.assertEqual(predictor.device.type, 'cpu')
            with self.assertRaisesRegex(ValueError, 'rules'):
                train.TorchPredictor(path, 'freestyle')
            with self.assertRaisesRegex(ValueError, 'CUDA'):
                train.TorchPredictor(path, 'renju', precision='bf16')

    def test_occupied_cell_cannot_be_legal(self):
        board = np.zeros((15, 15), dtype=np.int8)
        board[4, 5] = 1
        with self.assertRaisesRegex(ValueError, 'occupied'):
            model.encode_position(board, -1, np.ones(225, dtype=bool))

    def test_model_load_declines_metadata_for_wrong_rules(self):
        metadata = model.artifact_metadata('freestyle', 'light')
        with self.assertRaisesRegex(ValueError, 'rules'):
            model.validate_metadata(metadata, 'renju')
        self.assertEqual(model.validate_metadata(metadata, 'freestyle')['calibration'], 'unvalidated')

    def test_game_split_never_separates_positions_from_same_game(self):
        ids = np.array(['a', 'b', 'a', 'c', 'b', 'd'])
        valid = train.validation_games(ids, seed=257, fraction=0.4)
        self.assertEqual(valid, train.validation_games(ids[::-1], seed=257, fraction=0.4))
        # 40% of four distinct games, rounded to two, independent of row order.
        self.assertEqual(len(valid), 2)
        self.assertTrue(set(valid) <= set(ids))

    def test_fixture_shard_preserves_dimensions_and_policy_mass(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'games.npz'
            sample_data(path)
            data = train.load_shard(path, 'freestyle')
            self.assertEqual(data['boards'].shape, (4, 15, 15))
            # The fixture supplies weight 2 to one move at x=7, y=8.
            np.testing.assert_allclose(data['policies'].sum(axis=1), np.ones(4))
            self.assertTrue((np.argmax(data['policies'], axis=1) == 113).all())
            with self.assertRaisesRegex(ValueError, 'rules'):
                train.load_shard(path, 'renju')

    def test_spatial_augmentation_moves_features_and_policy_together(self):
        features = np.zeros((1, 5, 15, 15), dtype=np.float32)
        features[0, 3, 2, 9] = 1
        policy = np.zeros((1, 225), dtype=np.float32)
        policy[0, 2 * 15 + 9] = 1
        rotated, target = train.augment(features, policy, transform=1)
        # NumPy 90-degree counter-clockwise rotation maps (x, y) to (14-y, x).
        self.assertEqual(np.argwhere(rotated[0, 3]).tolist(), [[5, 2]])
        self.assertEqual(np.argmax(target[0]), 77)

    def test_bounded_shuffle_mixes_shards_and_repeats_sample_order(self):
        def write_shard(path, group):
            count = 8
            policy = np.zeros((count, 225), dtype=np.float32)
            policy[np.arange(count), np.arange(count) + group * count] = 1
            np.savez(path, boards=np.zeros((count, 15, 15), dtype=np.int8), players=[1] * count,
                     last_moves=[[-1, -1]] * count, legal_masks=np.ones((count, 225), dtype=bool),
                     policies=policy, outcomes=[0] * count, game_ids=['held-out' if group % 2 else 'train'] * 2 +
                     ['train'] * 6, rules='freestyle')

        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f'{group}.npz' for group in range(4)]
            for group, path in enumerate(paths):
                write_shard(path, group)

            def policies(seed, training):
                rng = np.random.default_rng(seed) if training else None
                return [np.argmax(batch['policies'], axis=1).tolist()
                        for batch in train.iter_batches(paths, 'freestyle', 4, 16,
                                                        held_out={'held-out'}, rng=rng)]

            first = policies(178, True)
            self.assertEqual(policies(178, True), first)
            self.assertNotEqual(policies(179, True), first)
            held_out = [8, 9, 24, 25]  # First two targets in each odd-numbered shard.
            self.assertEqual(sorted(sum(first, [])), sorted(set(range(32)) - set(held_out)))
            self.assertEqual(sum(policies(178, False), []), held_out)
            self.assertTrue(all(1 <= len(batch) <= 4 for batch in first))
            self.assertTrue(any(len({target // 8 for target in batch}) > 1 for batch in first))

    def test_temperature_fit_matches_observed_multiclass_proportions(self):
        logits = np.repeat([[np.log(20), 0, 0]], 10, axis=0)
        outcomes = np.repeat([0, 1, 2], [6, 2, 2])
        temperature = train.fit_temperature(logits, outcomes)
        # With fixed logits, the NLL optimum for outcomes 60/20/20 has W:D odds 3:1.
        self.assertAlmostEqual(temperature, np.log(20) / np.log(3))
        np.testing.assert_allclose(model.wdl_probabilities(logits[0], temperature), [0.6, 0.2, 0.2])

    def test_reliability_reports_outcome_frequencies_and_proper_scores(self):
        probabilities = np.array([[0.8, 0.1, 0.1], [0.2, 0.5, 0.3]])
        report = train.wdl_metrics(probabilities, np.array([0, 1]))
        # Observed outcomes have probability .8 and .5, and squared WDL errors .06 and .38.
        self.assertAlmostEqual(report['nll'], -np.log(0.8 * 0.5) / 2)
        self.assertAlmostEqual(report['brier'], 0.22)
        self.assertEqual(report['outcomes'], [1, 1, 0])
        self.assertEqual(report['reliability']['win'][8]['observed'], 1.0)
        self.assertEqual(report['reliability']['win'][2]['observed'], 0.0)

    def test_holdout_rejects_training_seed_overlap_and_different_generators(self):
        spec = {'seed': 3, 'rules': 'renju', 'depth': 2}
        cal = [(Path('fit.npz'), {'renju:s3:g0'}, 20, spec)]
        test = [(Path('test.npz'), {'renju:s4:g0'}, 20, dict(spec, seed=4))]
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            train.calibration_groups(cal, test, [3], 1)
        with self.assertRaisesRegex(ValueError, 'same generator'):
            different = [(Path('test.npz'), {'renju:s4:g0'}, 20, dict(spec, seed=4, depth=4))]
            train.calibration_groups(cal, different, [1], 1)
        fit_seeds, test_seeds, reference = train.calibration_groups(cal, test, [1], 1)
        self.assertEqual((fit_seeds, test_seeds), ([3], [4]))
        self.assertEqual(reference, {'rules': 'renju', 'depth': 2})

    def test_calibrated_model_requires_temperature_evidence_metadata(self):
        metadata = model.artifact_metadata('renju', 'refined')
        metadata['calibration'] = 'temperature-scaled'
        with self.assertRaisesRegex(ValueError, 'calibration'):
            model.validate_metadata(metadata, 'renju')
        metadata.update(wdl_temperature='1.5', calibration_report_sha256='a' * 64)
        self.assertEqual(model.validate_metadata(metadata, 'renju')['wdl_temperature'], '1.5')

    def test_refined_identity_rejects_smaller_trunk_dimensions(self):
        metadata = model.artifact_metadata('renju', 'refined')
        self.assertEqual((metadata['residual_blocks'], metadata['channels']), ('32', '384'))
        metadata.update(residual_blocks='10', channels='128')
        with self.assertRaisesRegex(ValueError, 'residual_blocks|channels'):
            model.validate_metadata(metadata, 'renju')

    def test_max_identity_is_separate_and_uses_conservative_default_rate(self):
        metadata = model.artifact_metadata('renju', 'max')
        self.assertEqual((metadata['residual_blocks'], metadata['channels']), ('48', '512'))
        self.assertEqual(model.validate_metadata(metadata, 'renju')['profile'], 'max')
        with self.assertRaisesRegex(ValueError, 'profile'):
            model.validate_metadata(metadata, 'renju', 'refined')
        args = SimpleNamespace(profile='max', learning_rate=None, warmup_steps=None, decay_steps=None,
                               min_lr_ratio=None, grad_clip=None)
        peak, _ = train._training_schedule(args, None)
        self.assertEqual(peak, 1e-4)

    def test_ultra_profile_has_independent_identity_and_default_rate(self):
        metadata = model.artifact_metadata('renju', 'ultra')
        self.assertEqual((metadata['residual_blocks'], metadata['channels']), ('64', '640'))
        self.assertEqual(model.validate_metadata(metadata, 'renju')['profile'], 'ultra')
        with self.assertRaisesRegex(ValueError, 'profile'):
            model.validate_metadata(metadata, 'renju', 'max')
        args = SimpleNamespace(profile='ultra', learning_rate=None, warmup_steps=None, decay_steps=None,
                               min_lr_ratio=None, grad_clip=None)
        peak, schedule = train._training_schedule(args, None)
        self.assertEqual(peak, 5e-5)
        self.assertLess(train.rate_for_update(peak, schedule, 0), peak)

    def test_refined_context_requires_matching_architecture_metadata(self):
        metadata = model.artifact_metadata('renju', 'refined-context')
        self.assertEqual((metadata['residual_blocks'], metadata['channels']), ('32', '384'))
        self.assertEqual(metadata['global_context_interval'], '8')
        self.assertNotIn('global_context_interval', model.artifact_metadata('renju', 'refined'))
        metadata.pop('global_context_interval')
        with self.assertRaisesRegex(ValueError, 'global_context_interval'):
            model.validate_metadata(metadata, 'renju')

    def test_update_lr_warmup_decay_and_floor(self):
        schedule = {'warmup_steps': 4, 'decay_steps': 10, 'min_lr_ratio': 0.1, 'grad_clip': 1.0}
        # Steps 1/4/9/14 reach one quarter, peak, cosine midpoint, and floor.
        for completed, rate in ((0, 0.000025), (3, 0.0001), (8, 0.000055), (13, 0.00001), (70, 0.00001)):
            self.assertAlmostEqual(train.rate_for_update(0.0001, schedule, completed), rate)
        self.assertEqual(train.rate_for_update(0.001, None, 70), 0.001)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch is not installed')
    def test_residual_start_matches_identity_and_output_heads_are_small(self):
        import torch

        torch.manual_seed(17)
        torch.set_num_threads(1)
        network = train.build_network('pilot').eval()
        trunk_input = torch.rand((2, 128, 15, 15))
        features = torch.rand((2, 5, 15, 15))
        with torch.inference_mode():
            realized = network.trunk[3:](trunk_input)
            policy, value = network(features)
        # Each zero-scaled residual branch is exactly zero after its last BatchNorm.
        torch.testing.assert_close(realized, trunk_input, atol=0, rtol=0)
        self.assertLess(float(policy.abs().max()), 0.05)
        self.assertLess(float(value.abs().max()), 0.05)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch is not installed')
    def test_all_trunk_sizes_construct_with_expected_parameter_counts(self):
        import torch

        with torch.device('meta'):
            actual = {profile: sum(parameter.numel() for parameter in train.build_network(profile).parameters())
                      for profile in ('light', 'pilot', 'large', 'refined', 'max', 'ultra', 'refined-context')}
        # Conv/BN/heads use 18BW² + 4BW + 64W + 1300 parameters, B blocks and W channels.
        self.assertEqual(actual, {'light': 77588, 'pilot': 2963732, 'large': 28353812,
                                  'refined': 85009684, 'max': 226624788, 'ultra': 472065300,
                                  'refined-context': 86190868})

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch is not installed')
    def test_refined_context_keeps_the_same_seeded_initial_function(self):
        import torch

        torch.set_num_threads(1)
        torch.manual_seed(17)
        features = torch.rand((1, 5, 15, 15))
        torch.manual_seed(19)
        baseline = train.build_network('refined').eval()
        torch.manual_seed(19)
        contextual = train.build_network('refined-context').eval()
        ordinary = baseline.state_dict()
        enriched = contextual.state_dict()
        self.assertEqual([int(key.split('.')[1]) - 2 for key in enriched if key.endswith('.context.weight')],
                         [8, 16, 24, 32])
        for name, value in ordinary.items():
            self.assertTrue(torch.equal(enriched[name], value), name)
        with torch.inference_mode():
            for expected, observed in zip(baseline(features), contextual(features)):
                torch.testing.assert_close(observed, expected, rtol=0, atol=0)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch is not installed')
    def test_context_projection_learns_with_checkpoint_recomputation_and_reloads(self):
        import torch

        torch.set_num_threads(1)
        torch.manual_seed(41)
        features = torch.rand((2, 5, 15, 15))
        with patch.dict(model.PROFILES, {'refined-context': (8, 24)}):
            direct = train.build_network('refined-context')
            checked = train.build_network('refined-context')
            checked.load_state_dict(direct.state_dict())
            checked.activation_checkpoint = True
            for network in (direct, checked):
                optimizer = torch.optim.SGD(network.parameters(), lr=0.01)
                policy, wdl = network(features)
                (policy.square().mean() + wdl.square().mean()).backward()
                self.assertTrue(torch.any(network.trunk[10].context.weight.grad != 0))
                optimizer.step()
            for name, value in direct.state_dict().items():
                torch.testing.assert_close(checked.state_dict()[name], value, rtol=0, atol=0)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'context.pt'
                torch.save({'model': checked.state_dict(), 'metadata': model.artifact_metadata('renju', 'refined-context')},
                           path)
                restored = train.TorchPredictor(path, 'renju', 'refined-context')
                torch.testing.assert_close(restored._network.trunk[10].context.weight,
                                           checked.trunk[10].context.weight, rtol=0, atol=0)

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ('torch', 'onnx', 'onnxruntime')),
                         'optional ONNX export dependencies are not installed')
    def test_context_profile_exports_and_matches_pytorch_logits(self):
        import torch

        torch.set_num_threads(1)
        with patch.dict(model.PROFILES, {'refined-context': (8, 24)}), tempfile.TemporaryDirectory() as tmp:
            checkpoint, output = (Path(tmp) / name for name in ('context.pt', 'context.onnx'))
            network = train.build_network('refined-context').eval()
            with torch.no_grad():
                network.trunk[10].context.weight.normal_(std=0.01)
            torch.save({'model': network.state_dict(), 'metadata': model.artifact_metadata('renju', 'refined-context')},
                       checkpoint)
            self.assertEqual(train.main(['export', '--checkpoint', str(checkpoint), '--output', str(output)]), 0)
            runtime = model.OnnxModel(output, 'renju', 'refined-context')
            predictor = train.TorchPredictor(checkpoint, 'renju', 'refined-context')
            board = np.zeros((15, 15), dtype=np.int8)
            board[7, 7] = 1
            legal = board.reshape(-1) == 0
            for actual, expected in zip(runtime.predict(board, -1, legal, (7, 7)),
                                        predictor.predict(board, -1, legal, (7, 7))):
                np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-6)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch is not installed')
    def test_fit_can_log_progress_by_optimizer_updates(self):
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            data, output = (Path(tmp) / filename for filename in ('data.npz', 'model.pt'))
            sample_data(data)
            stream = io.StringIO()
            with redirect_stdout(stream):
                self.assertEqual(train.main(['fit', '--data', str(data), '--rules', 'freestyle', '--profile', 'light',
                                             '--output', str(output), '--epochs', '1', '--batch-size', '1',
                                             '--device', 'cpu', '--cpu-threads', '1', '--log-every-updates', '1']), 0)
            checkpoint = torch.load(output, map_location='cpu', weights_only=True)
        rows = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual([row['event'] for row in rows], ['configuration', 'train_progress', 'train_progress', 'epoch'])
        self.assertEqual([row['optimizer_updates'] for row in rows[1:3]], [1, 2])
        self.assertEqual([row['positions'] for row in rows[1:3]], [1, 2])
        self.assertGreater(rows[1]['elapsed_seconds'], 0)
        self.assertEqual(rows[2]['learning_rate'], rows[3]['learning_rate'])
        self.assertAlmostEqual(rows[2]['policy_loss'], rows[3]['train']['policy_loss'])
        self.assertAlmostEqual(rows[2]['wdl_loss'], rows[3]['train']['wdl_loss'])
        self.assertNotIn('log_every_updates', checkpoint['settings'])

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch is not installed')
    def test_fit_budget_still_finishes_first_epoch_and_keeps_checkpoint(self):
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            data, output = (Path(tmp) / filename for filename in ('data.npz', 'model.pt'))
            sample_data(data)
            stream = io.StringIO()
            with redirect_stdout(stream):
                self.assertEqual(train.main(['fit', '--data', str(data), '--rules', 'freestyle', '--profile', 'light',
                                             '--output', str(output), '--epochs', '2', '--batch-size', '2',
                                             '--device', 'cpu', '--cpu-threads', '1', '--max-fit-seconds', '0.000001']), 0)
            checkpoint = torch.load(output, map_location='cpu', weights_only=True)
        rows = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual([row['event'] for row in rows], ['configuration', 'epoch', 'fit_budget_stop'])
        self.assertEqual(rows[-1]['completed_epoch'], 1)
        self.assertEqual(rows[-1]['next_epoch'], 2)
        self.assertGreater(rows[-1]['estimated_next_epoch_seconds'], 0)
        self.assertEqual(checkpoint['epoch'], 1)
        self.assertNotIn('max_fit_seconds', checkpoint['settings'])

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch is not installed')
    def test_external_validation_uses_all_training_games_and_rejects_seed_leakage(self):
        import torch

        common = ['--rules', 'freestyle', '--profile', 'light', '--batch-size', '2',
                  '--device', 'cpu', '--cpu-threads', '1']
        with tempfile.TemporaryDirectory() as tmp:
            training, validation, same_seed, newer, first, rejected = (
                Path(tmp) / name for name in ('train.npz', 'validation.npz', 'same-seed.npz', 'newer.npz',
                                             'first.pt', 'rejected.pt'))
            sample_data(training, seed=17)
            sample_data(validation, seed=18)
            sample_data(same_seed, seed=17, first_game=20)
            sample_data(newer, seed=19)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(train.main(['fit', *common, '--data', str(training), '--validation-data',
                                             str(validation), '--output', str(first)]), 0)
            snapshot = torch.load(first, map_location='cpu', weights_only=True)
            self.assertEqual(snapshot['training_generation_seeds'], [17])
            self.assertEqual(snapshot['settings']['validation_generation_seeds'], [18])
            self.assertEqual(snapshot['metrics']['train']['positions'], 4)
            self.assertEqual(snapshot['metrics']['validation']['positions'], 4)
            self.assertEqual(set(snapshot['validation_games']), {'freestyle:s18:g0', 'freestyle:s18:g1'})
            for fit_path, valid_path, source, reason in (
                    (training, training, [], 'game IDs'),
                    (training, same_seed, [], 'generation seeds'),
                    (newer, same_seed, ['--initialize-from', str(first)], 'generation seeds')):
                with self.subTest(fit=fit_path.name, validation=valid_path.name):
                    errors = io.StringIO()
                    with redirect_stderr(errors), self.assertRaises(SystemExit) as exit_error:
                        train.main(['fit', *common, '--data', str(fit_path), '--validation-data', str(valid_path),
                                    '--output', str(rejected), *source])
                    self.assertEqual(exit_error.exception.code, 1)
                    self.assertIn(reason, errors.getvalue())
            self.assertFalse(rejected.exists())

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch is not installed')
    def test_virtual_epoch_resume_preserves_optimizer_and_covers_every_pass(self):
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            inputs = [folder / f'train-{seed}.npz' for seed in (17, 19, 23)]
            for source, seed in zip(inputs, (17, 19, 23)):
                sample_data(source, seed=seed, policy_point=100 + seed)
            validation = folder / 'validation.npz'
            sample_data(validation, seed=29)
            options = ['--data', *map(str, inputs), '--validation-data', str(validation), '--rules', 'freestyle',
                       '--profile', 'light', '--batch-size', '3', '--device', 'cpu', '--cpu-threads', '1',
                       '--epochs', '2', '--warmup-steps', '4', '--decay-steps', '8']
            full, interrupted, resumed = (folder / f'{name}.pt' for name in ('full', 'partial', 'resumed'))
            full_output = io.StringIO()
            with redirect_stdout(full_output):
                self.assertEqual(train.main(['fit', *options, '--output', str(full), '--virtual-epoch-shards', '2']), 0)
            partial_output = io.StringIO()
            with redirect_stdout(partial_output):
                self.assertEqual(train.main(['fit', *options, '--output', str(interrupted), '--virtual-epoch-shards', '2',
                                             '--max-fit-seconds', '0.000001']), 0)
            changed_validation = folder / 'changed-validation.npz'
            sample_data(changed_validation, seed=29, policy_point=120)
            changed_options = [str(changed_validation) if value == str(validation) else value for value in options]
            errors = io.StringIO()
            with redirect_stderr(errors), self.assertRaises(SystemExit) as exit_error:
                train.main(['fit', *changed_options, '--output', str(resumed), '--resume', str(interrupted)])
            self.assertEqual(exit_error.exception.code, 1)
            self.assertIn('original data shards', errors.getvalue())
            with redirect_stdout(io.StringIO()):
                self.assertEqual(train.main(['fit', *options, '--output', str(resumed), '--resume', str(interrupted)]), 0)
            complete, stopped, continued = (torch.load(path, map_location='cpu', weights_only=True)
                                            for path in (full, interrupted, resumed))

        full_rows = [json.loads(line) for line in full_output.getvalue().splitlines()[1:]]
        self.assertEqual([row['event'] for row in full_rows], ['fit_interval'] * 4)
        self.assertEqual([row['train']['positions'] for row in full_rows], [8, 4, 8, 4])
        self.assertEqual([row['completed_corpus_passes'] for row in full_rows], [0, 1, 1, 2])
        self.assertEqual([row['shards_this_interval'] for row in full_rows], [2, 1, 2, 1])
        self.assertEqual([None if row['validation'] is None else row['validation']['positions'] for row in full_rows],
                         [None, 4, None, 4])
        self.assertEqual((stopped['epoch'], stopped['fit_interval'], stopped['optimizer_updates']), (0, 1, 3))
        event = json.loads(partial_output.getvalue().splitlines()[-1])
        self.assertEqual((event['event'], event['completed_epoch'], event['next_fit_interval']),
                         ('fit_budget_stop', 0, 2))
        self.assertEqual((continued['epoch'], continued['fit_interval'], continued['optimizer_updates']), (2, 4, 10))
        self.assertEqual(continued['metrics']['learning_rate'], complete['metrics']['learning_rate'])
        for name, param in complete['model'].items():
            torch.testing.assert_close(continued['model'][name], param, rtol=0, atol=0)
        for key, state in complete['optimizer']['state'].items():
            for name, value in state.items():
                torch.testing.assert_close(continued['optimizer']['state'][key][name], value, rtol=0, atol=0)

    def test_virtual_epoch_segments_cover_every_shard_once_per_pass(self):
        paths = list('abcdefghijk')
        for epoch in range(3):
            intervals = [train._fit_interval_paths(paths, 19, epoch, segment, 4) for segment in range(3)]
            self.assertEqual([len(segment) for segment in intervals], [4, 4, 3])
            self.assertEqual(sorted(path for interval in intervals for path in interval), paths)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch is not installed')
    def test_activation_recomputation_preserves_batches_gradients_and_running_statistics(self):
        import torch

        torch.manual_seed(19)
        torch.set_num_threads(1)
        ordinary = train.build_network('light')
        checked = train.build_network('light')
        checked.load_state_dict(ordinary.state_dict())
        checked.activation_checkpoint = True
        forwards = []
        hook = checked.trunk[3].layers[1].register_forward_hook(lambda *_: forwards.append(True))
        optimizers = [torch.optim.SGD(network.parameters(), lr=0.02) for network in (ordinary, checked)]
        for _ in range(2):
            features = torch.rand((3, 5, 15, 15))
            for network, optimizer in zip((ordinary, checked), optimizers):
                optimizer.zero_grad(set_to_none=True)
                policy, value = network(features)
                (policy.square().mean() + value.square().mean()).backward()
                optimizer.step()
            # The reference runs ordinary forward/backward from the same weights/inputs.
            for key, value in ordinary.state_dict().items():
                torch.testing.assert_close(checked.state_dict()[key], value, rtol=0, atol=0)
            for baseline, recomputed in zip(ordinary.parameters(), checked.parameters()):
                torch.testing.assert_close(recomputed.grad, baseline.grad, rtol=0, atol=0)
        hook.remove()
        # The first BN in a checked stage is called once in forward and again in backward.
        self.assertEqual(len(forwards), 4)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch is not installed')
    def test_fit_resume_and_model_identity(self):
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'games.npz'
            first, second, full = (Path(tmp) / f'{name}.pt' for name in ('first', 'second', 'full'))
            sample_data(path)
            options = ['--data', str(path), '--rules', 'freestyle', '--profile', 'light',
                       '--batch-size', '2', '--device', 'cpu', '--cpu-threads', '1']
            schedule = ['--learning-rate', '0.0002', '--warmup-steps', '4', '--decay-steps', '8', '--grad-clip', '0.001']
            self.assertEqual(train.main(['fit', *options, *schedule, '--output', str(first), '--epochs', '1']), 0)
            self.assertEqual(train.main(['fit', *options, '--output', str(second), '--epochs', '2',
                                         '--resume', str(first)]), 0)
            self.assertEqual(train.main(['fit', *options, *schedule, '--output', str(full), '--epochs', '2']), 0)
            resumed = torch.load(second, map_location='cpu', weights_only=True)
            uninterrupted = torch.load(full, map_location='cpu', weights_only=True)
            self.assertEqual(resumed['epoch'], 2)
            self.assertEqual(resumed['metadata']['rules'], 'freestyle')
            self.assertEqual(resumed['metadata']['calibration'], 'unvalidated')
            self.assertEqual(resumed['optimizer_updates'], 2)
            self.assertEqual(resumed['metrics']['learning_rate'], 0.0001)
            self.assertGreater(resumed['metrics']['train']['grad_norm_peak_before_clip'], 0.001)
            self.assertEqual(resumed['metrics']['train']['grad_clip_updates'], 1)
            self.assertGreater(resumed['metrics']['elapsed_seconds'], 0)
            for stage in ('train', 'validation'):
                stats = resumed['metrics'][stage]
                self.assertGreater(stats['positions_per_second'], 0)
                self.assertTrue(0 <= stats['policy_top1_target_argmax_accuracy'] <= 1)
                self.assertTrue(0 <= stats['wdl_accuracy'] <= 1)
            # Independent uninterrupted two-epoch execution of the same data and seed.
            for name, value in uninterrupted['model'].items():
                torch.testing.assert_close(resumed['model'][name], value, rtol=0, atol=0)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch is not installed')
    def test_legacy_checkpoint_resume_keeps_original_constant_rate(self):
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / 'games.npz'
            first, legacy, resumed = (Path(tmp) / f'{name}.pt' for name in ('first', 'legacy', 'resumed'))
            sample_data(corpus)
            options = ['fit', '--data', str(corpus), '--rules', 'freestyle', '--profile', 'light',
                       '--batch-size', '2', '--device', 'cpu', '--cpu-threads', '1']
            constant = ['--learning-rate', '0.001', '--warmup-steps', '0', '--decay-steps', '0', '--grad-clip', '0']
            self.assertEqual(train.main([*options, *constant, '--output', str(first)]), 0)
            checkpoint = torch.load(first, map_location='cpu', weights_only=True)
            for key in ('optimizer_schedule', 'initialization'):
                del checkpoint['settings'][key]
            del checkpoint['optimizer_updates']
            torch.save(checkpoint, legacy)
            self.assertEqual(train.main([*options, '--resume', str(legacy), '--output', str(resumed), '--epochs', '2']), 0)
            final = torch.load(resumed, map_location='cpu', weights_only=True)
            self.assertEqual(final['metrics']['learning_rate'], 0.001)
            self.assertNotIn('optimizer_schedule', final['settings'])
            self.assertNotIn('grad_clip_updates', final['metrics']['train'])
            self.assertEqual(final['optimizer_updates'], 2)

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch is not installed')
    def test_new_generation_initializes_weights_and_records_ancestral_seed(self):
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            corpus, newer = (Path(tmp) / f'{name}.npz' for name in ('initial', 'newer'))
            first, initialized = (Path(tmp) / f'{name}.pt' for name in ('initial', 'initialized'))
            sample_data(corpus, seed=17)
            sample_data(newer, seed=19)
            options = ['fit', '--rules', 'freestyle', '--profile', 'light', '--batch-size', '2', '--device', 'cpu']
            self.assertEqual(train.main([*options, '--data', str(corpus), '--output', str(first)]), 0)
            self.assertEqual(train.main([*options, '--data', str(newer), '--output', str(initialized),
                                         '--initialize-from', str(first)]), 0)
            checkpoint = torch.load(initialized, map_location='cpu', weights_only=True)
            self.assertEqual(checkpoint['epoch'], 1)
            self.assertEqual(checkpoint['initial_checkpoint_sha256'], hashlib.sha256(first.read_bytes()).hexdigest())
            self.assertEqual(checkpoint['training_generation_seeds'], [17, 19])
            self.assertEqual(checkpoint['settings']['generation_seeds'], [19])

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'optional PyTorch is not installed')
    def test_calibration_cli_marks_checkpoint_only_after_independent_test_gate(self):
        import torch

        def write_group(path, seed, with_draws=True):
            signals = np.repeat([0, 1, 2], 20)
            labels = np.concatenate([[signal] * 16 + [label for label in range(3)
                                                      if label != signal] * 2 for signal in range(3)])
            if not with_draws:
                labels[labels == 1] = 2
            boards = np.zeros((60, 15, 15), dtype=np.int8)
            boards[signals == 1, 7, 7] = 1
            boards[signals == 2, 7, 7] = -1
            policies = np.zeros((60, 225), dtype=np.float32)
            policies[:, 24] = 1
            np.savez(path, boards=boards, players=np.where(signals == 0, 1, -1), last_moves=[[-1, -1]] * 60,
                     legal_masks=(boards == 0).reshape(-1, 225), policies=policies, outcomes=labels,
                     game_ids=[f'freestyle:s{seed}:g{game}' for game in range(60)], rules='freestyle',
                     generation_spec=json.dumps({'rules': 'freestyle', 'seed': seed, 'depth': 1}))

        # Analytic overconfidence fixture. One plane signals each class, predicting ~95/2.5/2.5
        # where the observed proportions are exactly 80/10/10 on both independent seed groups.
        network = train.build_network('light')
        with torch.no_grad():
            for parameter in network.parameters():
                parameter.zero_()
            for layer in network.modules():
                if isinstance(layer, torch.nn.BatchNorm2d):
                    layer.weight.fill_(1)
            for channel, (plane, weight) in enumerate(((2, 1), (0, 225), (1, 225))):
                network.trunk[0].weight[channel, plane, 1, 1] = weight
                network.wdl[0].weight[channel, channel, 0, 0] = 1
                network.wdl[4].weight[channel, channel] = 1
                network.wdl[6].weight[channel, channel] = np.log(38)

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            groups = [directory / f'{seed}.npz' for seed in (21, 23, 25)]
            for path, seed in zip(groups, (21, 23, 25)):
                write_group(path, seed, with_draws=seed != 25)
            checkpoint = directory / 'base.pt'
            torch.save({'model': network.state_dict(), 'metadata': model.artifact_metadata('freestyle', 'light'),
                        'settings': {'generation_seeds': [17]}}, checkpoint)
            args = ['calibrate', '--checkpoint', str(checkpoint), '--calibration-data', str(groups[0]),
                    '--minimum-games', '60', '--device', 'cpu', '--batch-size', '8']
            report, qualified = directory / 'gate.json', directory / 'qualified.pt'
            self.assertEqual(train.main([*args, '--test-data', str(groups[1]), '--output', str(report),
                                         '--calibrated-checkpoint', str(qualified)]), 0)
            payload = json.loads(report.read_bytes())
            self.assertTrue(payload['accepted'])
            self.assertEqual(payload['phase']['opening']['after']['outcomes'], [20, 20, 20])
            self.assertLess(payload['overall']['after']['nll'], payload['overall']['before']['nll'])
            accepted = torch.load(qualified, map_location='cpu', weights_only=True)['metadata']
            self.assertEqual(accepted['calibration_report_sha256'], hashlib.sha256(report.read_bytes()).hexdigest())
            self.assertGreater(model.model_temperature(accepted), 1)
            rejected = directory / 'rejected.pt'
            self.assertEqual(train.main([*args, '--test-data', str(groups[2]),
                                         '--output', str(directory / 'reject.json'),
                                         '--calibrated-checkpoint', str(rejected)]), 3)
            self.assertFalse(rejected.exists())

    @unittest.skipUnless(all(importlib.util.find_spec(package) for package in ('torch', 'onnx', 'onnxruntime')),
                         'optional ONNX export dependencies are not installed')
    def test_export_loads_in_cpu_runtime_and_preserves_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'games.npz'
            checkpoint = Path(tmp) / 'model.pt'
            frozen = Path(tmp) / 'model.onnx'
            sample_data(path)
            self.assertEqual(train.main(['fit', '--data', str(path), '--rules', 'freestyle',
                                         '--profile', 'light', '--output', str(checkpoint), '--device', 'cpu']), 0)
            # Export checks PyTorch vs ONNX probabilities on two fixed probes before publishing.
            self.assertEqual(train.main(['export', '--checkpoint', str(checkpoint), '--output', str(frozen)]), 0)
            runner = model.OnnxModel(frozen, 'freestyle', 'light')
            self.assertEqual(runner.metadata['calibration'], 'unvalidated')
            board = np.zeros((15, 15), dtype=np.int8)
            legal = np.zeros(225, dtype=bool)
            legal[3 * 15 + 12] = True
            policy, wdl = runner.predict(board, 1, legal)
            # With a single legal point its entire policy mass is 1.
            self.assertEqual(np.flatnonzero(policy).tolist(), [57])
            self.assertAlmostEqual(policy[57], 1)
            self.assertAlmostEqual(sum(wdl), 1)


if __name__ == '__main__':
    unittest.main()
