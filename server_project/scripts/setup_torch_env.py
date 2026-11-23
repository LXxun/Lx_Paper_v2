"""Install a pinned project-only PyTorch environment; no host driver changes."""
from pathlib import Path
import subprocess
import sys
import json
from datetime import datetime, timezone
import importlib.metadata
import os


def main():
    root = Path(__file__).resolve().parents[1]
    if root != Path('/home/ubuntu/lx_project/industrial_fault_evidence') or Path.cwd().resolve() != root:
        raise RuntimeError('Project path guard failed')
    output = root / 'outputs/environment'
    output.mkdir(parents=True, exist_ok=True)
    env_path = root / '.venv_torch'
    if not env_path.exists():
        subprocess.run([sys.executable, '-m', 'venv', str(env_path)], check=True)
    interpreter = env_path / 'bin/python'
    prefix = subprocess.check_output([str(interpreter), '-c', 'import sys; print(sys.prefix)'], text=True).strip()
    if Path(prefix).resolve() != env_path.resolve():
        raise RuntimeError('pip target is not the project venv')
    versions = {name: importlib.metadata.version(name) for name in ['numpy', 'scipy', 'scikit-learn']}
    commands = [
        [str(interpreter), '-m', 'pip', '--isolated', '--cache-dir', str(root / '.cache/pip'),
         'install', 'torch==2.10.0', '--index-url', 'https://download.pytorch.org/whl/cu128',
         '--report', str(output / 'torch_install_report.json'), '--progress-bar', 'off'],
        [str(interpreter), '-m', 'pip', '--isolated', '--cache-dir', str(root / '.cache/pip'),
         'install', *[f'{name}=={version}' for name, version in versions.items()],
         '--index-url', 'https://pypi.org/simple', '--report', str(output / 'scientific_install_report.json'),
         '--progress-bar', 'off']]
    manifest = {'started_utc': datetime.now(timezone.utc).isoformat(), 'venv': str(env_path),
                'host_driver_modified': False, 'base_environment_modified': False,
                'scientific_package_pins_matching_existing_baselines': versions,
                'commands': commands,
                'official_reference': 'https://pytorch.org/get-started/previous-versions/'}
    (output / 'setup_manifest.json').write_text(json.dumps(manifest, indent=2))
    for command in commands:
        print('RUN', command, flush=True)
        subprocess.run(command, check=True)
    freeze = subprocess.check_output([str(interpreter), '-m', 'pip', 'freeze'], text=True)
    (output / 'requirements.lock.txt').write_text(freeze)
    subprocess.run([str(interpreter), '-m', 'pip', 'check'], check=True)
    manifest['completed_utc'] = datetime.now(timezone.utc).isoformat()
    manifest['status'] = 'installed'
    (output / 'setup_complete.json').write_text(json.dumps(manifest, indent=2))
    print('PROJECT TORCH ENVIRONMENT INSTALLED', flush=True)


if __name__ == '__main__':
    main()
