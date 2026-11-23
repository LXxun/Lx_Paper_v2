"""Finish an already authorized TEP extraction and run its frozen baselines.

One project-local batch job, not a recurring system task. No model selection.
"""
from pathlib import Path
import argparse
from datetime import datetime, timezone
import json
import os
import subprocess
import sys
import time


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--existing-extractor-pid', type=int, required=True)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    if root != Path('/home/ubuntu/lx_project/industrial_fault_evidence') or Path.cwd().resolve() != root:
        raise RuntimeError('Project root guard failed')
    output = root / 'outputs/pilot_v1'
    status = output / 'tep_pipeline_status.json'
    data = root / 'data/tep/mode1_minimal_v1'
    expected_cmd = 'scripts/tep_window_subset.py'

    def update(phase, **fields):
        doc = {'phase': phase, 'updated_utc': now(), **fields}
        tmp = status.with_suffix('.tmp')
        tmp.write_text(json.dumps(doc, indent=2), encoding='utf-8')
        tmp.replace(status)

    def existing_is_ours_and_alive():
        proc = Path(f'/proc/{args.existing_extractor_pid}')
        try:
            cmd = (proc / 'cmdline').read_bytes().decode().replace('\0', ' ')
            if not cmd:
                return False
            if expected_cmd not in cmd or (proc / 'cwd').resolve() != root:
                raise RuntimeError('PID changed or no longer matches our extraction')
            return True
        except FileNotFoundError:
            return False

    deadline = time.monotonic() + 6 * 3600
    while existing_is_ours_and_alive() and not (data / 'extraction_summary.json').exists():
        update('extracting', extractor_pid=args.existing_extractor_pid,
               records_written=len(list((data / 'runs').glob('*.json'))), requested_records=1680)
        if time.monotonic() > deadline:
            update('waiting_limit_reached', note='Extraction process not terminated; inspect extraction logs')
            return 2
        time.sleep(20)
    # Retry transient transfer failures using the identical frozen data selection.
    # Completed, checksummed windows are reused by the extractor.
    for attempt in range(1, 3):
        if (data / 'extraction_summary.json').exists():
            break
        update('resuming_incomplete_extraction', attempt=attempt)
        with (output / f'tep_extraction_retry_{attempt}.log').open('w') as log:
            result = subprocess.run([sys.executable, 'scripts/tep_window_subset.py',
                                     '--out', 'data/tep/mode1_minimal_v1', '--cache', 'data/tep/http_cache',
                                     '--workers', '12'], cwd=root, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            update('extraction_attempt_failed', attempt=attempt, returncode=result.returncode)
    if not (data / 'extraction_summary.json').exists():
        update('failed_extraction', note='Frozen sample incomplete; no partial performance evaluation run')
        return 3
    update('running_baselines')
    with (output / 'tep_baselines.log').open('w') as log:
        result = subprocess.run([sys.executable, 'scripts/tep_baselines.py', '--data-dir',
                                 'data/tep/mode1_minimal_v1', '--output-dir', 'outputs/pilot_v1/tep'],
                                cwd=root, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        update('failed_baselines', returncode=result.returncode, log='outputs/pilot_v1/tep_baselines.log')
        return result.returncode
    update('completed', summary='outputs/pilot_v1/tep/summary.json')
    return 0


if __name__ == '__main__':
    sys.exit(main())
