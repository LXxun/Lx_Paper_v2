"""One project-local continuation: wait for frozen TEP baselines, run frozen MLP."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    root = Path(__file__).resolve().parents[1]
    if root != Path('/home/ubuntu/lx_project/industrial_fault_evidence') or Path.cwd().resolve() != root:
        raise RuntimeError('Project root guard failed')
    status = root / 'outputs/next_experiments_status.json'

    def update(phase, **extra):
        value = dict(phase=phase, updated_utc=datetime.now(timezone.utc).isoformat(), **extra)
        temp = status.with_suffix('.tmp')
        temp.write_text(json.dumps(value, indent=2), encoding='utf-8')
        temp.replace(status)

    if status.exists() and json.loads(status.read_text()).get('phase') == 'completed':
        raise RuntimeError('Existing completed experiment; do not rerun test')
    smoke = json.loads((root / 'outputs/environment/torch_gpu_check.json').read_text())
    if not smoke.get('passed') or not smoke.get('cuda_available'):
        raise RuntimeError('Actual project-environment CUDA smoke check must pass')
    deadline = time.monotonic() + 6 * 3600
    while True:
        upstream = json.loads((root / 'outputs/pilot_v1/tep_pipeline_status.json').read_text())
        if upstream['phase'] == 'completed':
            summary = json.loads((root / upstream['summary']).read_text())
            if summary.get('status') != 'completed' or not summary.get('input_audit_passed'):
                raise RuntimeError('TEP baseline completion or audit missing')
            break
        if upstream['phase'] in ['failed_extraction', 'failed_baselines', 'waiting_limit_reached']:
            update('stopped_upstream', upstream=upstream)
            return 2
        if time.monotonic() >= deadline:
            update('waiting_limit_reached', upstream=upstream)
            return 3
        update('waiting_for_tep', upstream=upstream)
        time.sleep(20)
    env = os.environ.copy()
    for key in ['LD_LIBRARY_PATH', 'LD_PRELOAD']:
        env.pop(key, None)
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               CUDA_VISIBLE_DEVICES='0', PYTORCH_NVML_BASED_CUDA_CHECK='0')
    command = [str(root / '.venv_torch/bin/python'), 'scripts/tep_torch_baseline.py',
               '--project-root', str(root), '--data-dir', 'data/tep/mode1_minimal_v1',
               '--output-dir', 'outputs/tep_mlp_v1', '--device', 'cuda:0']
    update('running_gpu_mlp', command=command)
    with (root / 'outputs/tep_mlp_v1.log').open('w') as log:
        result = subprocess.run(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        update('failed_gpu_mlp', returncode=result.returncode, log='outputs/tep_mlp_v1.log')
        return result.returncode
    summary = json.loads((root / 'outputs/tep_mlp_v1/summary.json').read_text())
    if summary.get('status') != 'completed' or not summary.get('input_audit_passed'):
        raise RuntimeError('MLP did not complete with passing audit')
    update('completed', summary='outputs/tep_mlp_v1/summary.json',
           note='Frozen baselines complete; mechanism hypothesis not decided by MLP performance')
    return 0


if __name__ == '__main__':
    sys.exit(main())
