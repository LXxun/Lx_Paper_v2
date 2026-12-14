#!/usr/bin/env python3
"""Single-GPU MLP capacity reference on the frozen 41-channel TEP features.

Run only in a project-local Python environment. No package/driver installation,
no second-device fallback, no feature acquisition or mechanism-method claim.
--self-test checks pure control logic without requiring torch or sklearn.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np

SEEDS = [11, 23, 47]
HIDDEN = [128, 64]
BATCH_SIZE = 128
MAX_EPOCHS = 100
PATIENCE = 15
MIN_DELTA = 1e-6
MIN_FREE_CUDA_BYTES = 512 * 1024**2
MEMORY_FRACTION = 0.1


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def utc_now():
    return datetime.now(timezone.utc).isoformat()


@dataclass
class EarlyStopper:
    patience: int = PATIENCE
    min_delta: float = MIN_DELTA
    best_nll: float = math.inf
    best_epoch: int = 0
    stale_epochs: int = 0

    def observe(self, epoch, val_nll):
        if epoch < 1 or not math.isfinite(val_nll):
            raise ValueError('Validation epoch/NLL is invalid; no test fallback is allowed.')
        improved = val_nll < self.best_nll - self.min_delta
        if improved:
            self.best_nll = float(val_nll)
            self.best_epoch = int(epoch)
            self.stale_epochs = 0
        else:
            self.stale_epochs += 1
        return improved, self.stale_epochs >= self.patience


def assert_project_environment(project_root, prefix=None, base_prefix=None):
    project_root = Path(project_root).resolve()
    prefix = Path(prefix or sys.prefix).resolve()
    base_prefix = Path(base_prefix or sys.base_prefix).resolve()
    if prefix == project_root or not prefix.is_relative_to(project_root):
        raise RuntimeError(f'Use an independent environment inside {project_root}; current sys.prefix={prefix}')
    # Project-local venvs have a different base_prefix; project-local conda
    # environments can legitimately have prefix==base_prefix.
    if prefix == base_prefix:
        conda_prefix = os.environ.get('CONDA_PREFIX')
        if not conda_prefix or Path(conda_prefix).resolve() != prefix or os.environ.get('CONDA_DEFAULT_ENV') == 'base':
            raise RuntimeError('No project-local venv/conda environment was detected.')
    return {'project_root': str(project_root), 'sys_prefix': str(prefix),
            'sys_base_prefix': str(base_prefix), 'python_executable': sys.executable}


def aggregate_seed_metrics(rows):
    metric_names = ['balanced_accuracy_observed_classes', 'macro_f1_observed_classes',
                    'macro_f1_fixed_28_zero_for_unsupported', 'nll_all_28_classes', 'accuracy']
    result = []
    for split in ['validation', 'test']:
        selected = [r for r in rows if r['split'] == split]
        if sorted(r['seed'] for r in selected) != SEEDS:
            raise ValueError(f'All three pre-specified seeds must be present for {split}.')
        result.append({'split': split, 'seeds': SEEDS, 'n_seeds': 3,
                       'interpretation': 'initialization/training-order variation on one fixed data split; not a confidence interval',
                       'metrics': {name: {'mean': float(np.mean([r[name] for r in selected])),
                                          'sample_sd': float(np.std([r[name] for r in selected], ddof=1))}
                                   for name in metric_names}})
    return result


def software_checks():
    checks = {}
    stop = EarlyStopper(patience=2, min_delta=1e-6)
    observed = [stop.observe(i + 1, v) for i, v in enumerate([2.0, 1.0, 1.0, 1.1])]
    checks['strict_validation_selection_and_patience'] = observed == [(True, False), (True, False), (False, False), (False, True)]
    checks['best_checkpoint_is_epoch2'] = stop.best_epoch == 2 and stop.best_nll == 1.0
    stop = EarlyStopper(patience=2)
    stop.observe(1, 2.0)
    checks['sub_min_delta_change_is_not_selected'] = stop.observe(2, 2.0 - 5e-7) == (False, False)
    stop.observe(3, 1.5)
    checks['improvement_resets_patience'] = stop.stale_epochs == 0
    try:
        stop.observe(4, float('nan'))
        checks['nonfinite_validation_rejected'] = False
    except ValueError:
        checks['nonfinite_validation_rejected'] = True
    root = Path.cwd() / 'outputs' / 'sci_minimal'
    try:
        assert_project_environment(root, root / '.venv_test', root.parent / 'base')
        checks['project_venv_accepted'] = True
    except RuntimeError:
        checks['project_venv_accepted'] = False
    try:
        assert_project_environment(root, root.parent / 'base', root.parent / 'base')
        checks['external_base_environment_rejected'] = False
    except RuntimeError:
        checks['external_base_environment_rejected'] = True
    names = ['balanced_accuracy_observed_classes', 'macro_f1_observed_classes',
             'macro_f1_fixed_28_zero_for_unsupported', 'nll_all_28_classes', 'accuracy']
    rows = [dict(split=s, seed=seed, **{k: float(i + 1) for k in names})
            for s in ['validation', 'test'] for i, seed in enumerate(SEEDS)]
    agg = aggregate_seed_metrics(rows)
    checks['seed_mean_and_sample_sd'] = all(x['metrics']['accuracy'] == {'mean': 2.0, 'sample_sd': 1.0} for x in agg)
    try:
        aggregate_seed_metrics(rows[:-1])
        checks['partial_seed_summary_rejected'] = False
    except ValueError:
        checks['partial_seed_summary_rejected'] = True
    from types import SimpleNamespace
    below_limit = SimpleNamespace(cuda=SimpleNamespace(mem_get_info=lambda device: (MIN_FREE_CUDA_BYTES - 1, 24 * 1024**3)))
    at_limit = SimpleNamespace(cuda=SimpleNamespace(mem_get_info=lambda device: (MIN_FREE_CUDA_BYTES, 24 * 1024**3)))
    try:
        check_cuda_free(below_limit, 'cuda:0')
        checks['insufficient_free_memory_rejected'] = False
    except RuntimeError:
        checks['insufficient_free_memory_rejected'] = True
    checks['memory_threshold_boundary_accepted'] = check_cuda_free(at_limit, 'cuda:0')['free_bytes'] == MIN_FREE_CUDA_BYTES
    return {'passed': all(checks.values()), 'checks': checks,
            'scope': 'pure software control checks; no TEP performance or actual CUDA execution'}


def build_model(torch):
    return torch.nn.Sequential(
        torch.nn.Linear(41, 128), torch.nn.GELU(), torch.nn.Dropout(0.1),
        torch.nn.Linear(128, 64), torch.nn.GELU(), torch.nn.Dropout(0.1),
        torch.nn.Linear(64, 28),
    )


def check_cuda_free(torch, device):
    free, total = torch.cuda.mem_get_info(device)
    if free < MIN_FREE_CUDA_BYTES:
        raise RuntimeError(f'CUDA free memory {free} bytes is below 512 MiB; stop without using another GPU.')
    return {'free_bytes': int(free), 'total_bytes': int(total)}


def infer_logits(torch, model, x_cpu, device):
    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(x_cpu), BATCH_SIZE):
            batch = x_cpu[start:start + BATCH_SIZE].to(device)
            outputs.append(model(batch).detach().cpu().numpy())
    logits = np.concatenate(outputs, axis=0)
    if logits.shape != (len(x_cpu), 28) or not np.isfinite(logits).all():
        raise RuntimeError('Invalid model logits; no partial performance report.')
    return logits.astype(np.float64)


def train_one_seed(torch, log_softmax, seed, train_x, train_y, val_x, val_y, device, seed_dir, protocol_sha):
    """Only training and validation data are accepted; no test argument exists."""
    seed_dir.mkdir(parents=True, exist_ok=True)
    memory_before = check_cuda_free(torch, device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats(device)
    model = build_model(torch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = torch.nn.CrossEntropyLoss()
    generator = torch.Generator(device='cpu').manual_seed(seed)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(train_x, train_y),
                                         batch_size=BATCH_SIZE, shuffle=True, generator=generator,
                                         num_workers=0, drop_last=False, pin_memory=False)
    stopper = EarlyStopper()
    history = []
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    checkpoint = seed_dir / 'best_validation_checkpoint.pt'
    validation_predictions = seed_dir / 'selected_validation_logits.npz'
    with (seed_dir / 'training_log.jsonl').open('w', encoding='utf-8') as log_file:
        for epoch in range(1, MAX_EPOCHS + 1):
            epoch_started = time.perf_counter()
            model.train()
            train_loss_sum = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(xb), yb)
                loss_value = float(loss.detach().item())
                if not math.isfinite(loss_value):
                    raise RuntimeError('Nonfinite training loss; stopping without test evaluation.')
                loss.backward()
                optimizer.step()
                train_loss_sum += loss_value * len(xb)
            val_logits = infer_logits(torch, model, val_x, device)
            val_logp = log_softmax(val_logits)
            val_nll = float(-val_logp[np.arange(len(val_y)), val_y].mean())
            improved, should_stop = stopper.observe(epoch, val_nll)
            if improved:
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                torch.save({'state_dict': state, 'seed': seed, 'epoch': epoch,
                            'validation_nll': val_nll, 'protocol_sha256': protocol_sha}, checkpoint)
                np.savez_compressed(validation_predictions, logits=val_logits)
            torch.cuda.synchronize(device)
            entry = {'epoch': epoch, 'train_cross_entropy': train_loss_sum / len(train_y),
                     'validation_nll': val_nll, 'selected_as_best': improved,
                     'stale_epochs': stopper.stale_epochs, 'epoch_wall_seconds': time.perf_counter() - epoch_started}
            history.append(entry)
            log_file.write(json.dumps(entry, allow_nan=False) + '\n')
            log_file.flush()
            if epoch == 1 or epoch % 10 == 0 or should_stop:
                print(f'seed={seed} epoch={epoch} val_nll={val_nll:.6f} best_epoch={stopper.best_epoch}', flush=True)
            if should_stop:
                break
    torch.cuda.synchronize(device)
    receipt = {'seed': seed, 'selected_epoch': stopper.best_epoch, 'best_validation_nll': stopper.best_nll,
               'epochs_run': len(history), 'stopped_by_patience': len(history) < MAX_EPOCHS,
               'training_and_validation_wall_seconds': time.perf_counter() - started,
               'parameter_count': sum(p.numel() for p in model.parameters()),
               'cuda_peak_allocated_bytes': int(torch.cuda.max_memory_allocated(device)),
               'cuda_peak_reserved_bytes': int(torch.cuda.max_memory_reserved(device)),
               'cuda_memory_before_training': memory_before,
               'checkpoint': str(checkpoint), 'checkpoint_sha256': sha(checkpoint),
               'selected_validation_logits': str(validation_predictions),
               'validation_logits_sha256': sha(validation_predictions), 'test_evaluation_passes': 0}
    dump(seed_dir / 'selection_receipt.json', receipt)
    del optimizer, model
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir')
    parser.add_argument('--output-dir')
    parser.add_argument('--project-root', default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        result = software_checks()
        print(json.dumps(result, indent=2))
        if not result['passed']:
            raise SystemExit(1)
        return
    if not args.data_dir or not args.output_dir:
        parser.error('--data-dir and --output-dir are required for an actual experiment.')
    environment_guard = assert_project_environment(args.project_root)
    project_root = Path(args.project_root).resolve()
    data, out = Path(args.data_dir).resolve(), Path(args.output_dir).resolve()
    if not data.is_relative_to(project_root) or not out.is_relative_to(project_root):
        raise RuntimeError('Input and output directories must remain inside this project.')
    if not args.device.startswith('cuda:') or not args.device.split(':')[1].isdigit():
        raise RuntimeError('An explicit single CUDA device such as cuda:0 is required; no CPU or second-GPU fallback.')
    # Set before importing/initializing CUDA; limited to this process.
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ['OMP_NUM_THREADS'] = '2'
    os.environ['MKL_NUM_THREADS'] = '2'
    import torch
    import sklearn
    from sklearn.preprocessing import StandardScaler
    from tep_baselines import load_and_check, metrics, log_softmax

    x, y, partition, source_rows, audit = load_and_check(data)
    if audit['source_records'] != 1680 or min(audit['class_counts']['train']) == 0:
        raise RuntimeError('Complete source coverage and all 28 training classes are required.')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable in the project environment; no driver change or CPU fallback is attempted.')
    device = torch.device(args.device)
    if device.index >= torch.cuda.device_count():
        raise RuntimeError(f'Requested {device} is not an available device.')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(device)
    memory_before = check_cuda_free(torch, device)
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION, device)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    props = torch.cuda.get_device_properties(device)
    device_info = {'device': str(device), 'name': props.name, 'total_memory_bytes': int(props.total_memory),
                   'compute_capability': list(torch.cuda.get_device_capability(device)),
                   'visible_device_count': int(torch.cuda.device_count()),
                   'cuda_visible_devices_environment': os.environ.get('CUDA_VISIBLE_DEVICES'),
                   'initial_mem_get_info': memory_before,
                   'allocator_fraction_cap': MEMORY_FRACTION,
                   'allocator_cap_is_not_a_total_process_or_CUDA_context_memory_cap': True}
    if hasattr(props, 'uuid'):
        device_info['uuid'] = str(props.uuid)
    protocol = {
        'version': 'tep_mlp_capacity_reference_v1', 'not_a_mechanism_method': True,
        'input': 'same frozen 41 channel means from [30,35) h; budget=41',
        'requested_source_positions': 1680, 'classes': 28, 'training_seeds': SEEDS,
        'architecture': {'input': 41, 'hidden': HIDDEN, 'activation': 'GELU', 'dropout': 0.1, 'output': 28},
        'training': {'loss': 'ordinary unweighted CrossEntropyLoss', 'optimizer': 'AdamW',
                     'lr': 1e-3, 'weight_decay': 1e-4, 'batch_size': BATCH_SIZE,
                     'max_epochs': MAX_EPOCHS, 'early_stop': 'validation NLL only',
                     'patience': PATIENCE, 'minimum_improvement': MIN_DELTA,
                     'scheduler': None, 'amp': False, 'dtype': 'float32',
                     'sequential_seeds': True, 'num_workers': 0, 'torch_num_threads': 2},
        'standardization': 'StandardScaler fit only on training samples; same input convention as logistic baseline',
        'test_policy': 'train and select ALL three validation checkpoints first; lock their hashes; one test pass per seed; never select best test seed',
        'metrics_source': 'same tep_baselines.metrics function, including supported-class versus fixed-28 coverage distinctions',
        'determinism': {'use_deterministic_algorithms': True, 'cudnn_benchmark': False,
                        'tf32': False, 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
                        'cross_version_or_hardware_bitwise_reproducibility_not_guaranteed': True},
        'inputs': {name: {'sha256': sha(data / name), 'bytes': (data / name).stat().st_size}
                   for name in ['baseline_arrays.npz', 'run_manifest.jsonl', 'extraction_summary.json', 'protocol_frozen_before_extraction.json']},
        'script_sha256': sha(__file__), 'shared_baseline_script_sha256': sha(Path(__file__).with_name('tep_baselines.py')),
        'environment': {**environment_guard, 'python': platform.python_version(), 'numpy': np.__version__,
                        'sklearn': sklearn.__version__, 'torch': torch.__version__,
                        'torch_compiled_cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version()},
        'device': {k: v for k, v in device_info.items() if k != 'initial_mem_get_info'},
    }
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = out / 'protocol_frozen_before_training.json'
    if protocol_path.exists():
        if json.loads(protocol_path.read_text(encoding='utf-8')) != protocol:
            raise RuntimeError('Existing protocol/fingerprint differs; use a fresh output directory.')
        if (out / 'selection_lock_before_test.json').exists():
            raise RuntimeError('This output already locked test evaluation. Use existing results; do not silently rerun test.')
    dump(protocol_path, protocol)
    dump(out / 'input_audit.json', audit)
    dump(out / 'cuda_environment.json', device_info)
    protocol_sha = sha(protocol_path)
    train_idx = np.flatnonzero(partition == 'train')
    val_idx = np.flatnonzero(partition == 'validation')
    test_idx = np.flatnonzero(partition == 'test')
    scaler = StandardScaler().fit(x[train_idx])
    np.savez_compressed(out / 'training_only_scaler.npz', mean=scaler.mean_, scale=scaler.scale_, variance=scaler.var_)
    train_x = torch.from_numpy(scaler.transform(x[train_idx]).astype(np.float32))
    train_y = torch.from_numpy(y[train_idx].astype(np.int64))
    val_x = torch.from_numpy(scaler.transform(x[val_idx]).astype(np.float32))
    all_started = time.perf_counter()
    selections = []
    for seed in SEEDS:
        selections.append(train_one_seed(torch, log_softmax, seed, train_x, train_y,
                                          val_x, y[val_idx], device, out / f'seed_{seed}', protocol_sha))
    lock = {'locked_at_utc': utc_now(), 'protocol_sha256': protocol_sha,
            'all_three_checkpoints_selected_before_any_test_prediction': True,
            'selection_metric': 'validation NLL only', 'selected_models': selections}
    dump(out / 'selection_lock_before_test.json', lock)
    # The test features enter model execution only after the selection lock.
    test_x = torch.from_numpy(scaler.transform(x[test_idx]).astype(np.float32))
    result_rows, test_receipts = [], []
    for selection in selections:
        seed = selection['seed']
        checkpoint = Path(selection['checkpoint'])
        if sha(checkpoint) != selection['checkpoint_sha256']:
            raise RuntimeError('Checkpoint changed after validation selection.')
        if sha(selection['selected_validation_logits']) != selection['validation_logits_sha256']:
            raise RuntimeError('Selected validation logits changed after selection.')
        memory = check_cuda_free(torch, device)
        model = build_model(torch).to(device)
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if state['protocol_sha256'] != protocol_sha or state['epoch'] != selection['selected_epoch']:
            raise RuntimeError('Loaded checkpoint provenance mismatch.')
        model.load_state_dict(state['state_dict'])
        with np.load(selection['selected_validation_logits'], allow_pickle=False) as saved:
            val_logp = log_softmax(saved['logits'])
        if not np.isclose(-val_logp[np.arange(len(val_idx)), y[val_idx]].mean(), selection['best_validation_nll'], rtol=0, atol=1e-10):
            raise RuntimeError('Selected validation NLL readback mismatch.')
        torch.cuda.synchronize(device)
        test_start = time.perf_counter()
        test_logits = infer_logits(torch, model, test_x, device)
        torch.cuda.synchronize(device)
        test_seconds = time.perf_counter() - test_start
        test_logp = log_softmax(test_logits)
        np.savez_compressed(out / f'seed_{seed}' / 'test_logits_once.npz', logits=test_logits)
        with (out / f'seed_{seed}' / 'predictions.jsonl').open('w', encoding='utf-8') as f:
            for split, indices, logp in [('validation', val_idx, val_logp), ('test', test_idx, test_logp)]:
                result = metrics(y[indices], logp)
                result.update(seed=seed, split=split, method='mlp_full_capacity_reference', budget=41,
                              selected_epoch=selection['selected_epoch'])
                result_rows.append(result)
                for j, original_idx in enumerate(indices):
                    source = source_rows[int(original_idx)]
                    record = {'split': split, 'model_training_seed': seed, 'array_row': int(original_idx),
                              'source_path': source['source_path'], 'source_seed_reference_only': source['seed'],
                              'source_run_id_reference_only': source['run_id'], 'budget': 41,
                              'true_fault_id': int(y[original_idx]) + 1,
                              'predicted_fault_id': int(np.argmax(logp[j])) + 1,
                              'probabilities_fault1_to_28': np.exp(logp[j]).tolist()}
                    f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
        receipt = {'seed': seed, 'test_passes': 1, 'test_samples': len(test_idx),
                   'test_inference_wall_seconds': test_seconds, 'cuda_memory_before_test': memory,
                   'selected_checkpoint_sha256': selection['checkpoint_sha256'],
                   'checkpoint_chosen_without_test_metric': True}
        test_receipts.append(receipt)
        dump(out / f'seed_{seed}' / 'test_receipt.json', receipt)
        del state, model
    aggregate = aggregate_seed_metrics(result_rows)
    dump(out / 'metrics_full.json', result_rows)
    dump(out / 'aggregate_three_seeds.json', aggregate)
    columns = ['seed', 'split', 'method', 'budget', 'selected_epoch', 'n', 'classes_with_truth_support',
               'is_complete_28_class_evaluation', 'accuracy', 'balanced_accuracy_observed_classes',
               'macro_f1_observed_classes', 'macro_f1_fixed_28_zero_for_unsupported', 'nll_all_28_classes']
    with (out / 'metrics.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows({k: r[k] for k in columns} for r in result_rows)
    summary = {'status': 'completed', 'finished_at_utc': utc_now(), 'protocol_sha256': protocol_sha,
               'input_audit_passed': True, 'training_seeds': SEEDS,
               'elapsed_training_selection_and_evaluation_seconds': time.perf_counter() - all_started,
               'cuda': device_info, 'selected_models': selections, 'test_evaluation_receipts': test_receipts,
               'aggregate': aggregate,
               'scope': 'more flexible full-feature capacity/engineering reference; not a representation upper bound or mechanism-method validation',
               'limitations': ['same fixed data split and 5-hour mean features as earlier baselines',
                               'three model initializations are not three independent data splits',
                               'early-stop checkpoint selection uses validation only',
                               'single mode, single magnitude, explicitly excluded incomplete windows',
                               'CUDA allocator cap does not include all driver/context memory']}
    dump(out / 'summary.json', summary)
    hashes = {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob('*'))
              if p.is_file() and p.name != 'checksums_sha256.json'}
    dump(out / 'checksums_sha256.json', hashes)
    print(json.dumps({'status': 'completed', 'output_dir': str(out), 'seeds': SEEDS,
                      'total_seconds': summary['elapsed_training_selection_and_evaluation_seconds']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
