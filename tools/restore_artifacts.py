#!/usr/bin/env python3
"""Restore hash-addressed results from this repository's private GitHub Release.

No models or pickles are loaded or executed. Offline modes use only the standard
library. Online downloads additionally require requests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
from urllib.parse import quote, urljoin, urlparse


class RestoreError(Exception):
    pass


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def safe_target(root, relative):
    if not isinstance(relative, str) or not relative or '\\' in relative or ':' in relative:
        raise RestoreError('Manifest contains an invalid relative path')
    parts = PurePosixPath(relative).parts
    if PurePosixPath(relative).is_absolute() or any(p in {'.', '..', '.git'} for p in parts):
        raise RestoreError('Manifest path traversal or Git-internal path is not allowed')
    target = root.joinpath(*parts)
    if root not in target.resolve(strict=False).parents:
        raise RestoreError('Destination resolves outside the selected project root')
    for component in (target, *target.parents):
        if component == root:
            break
        try:
            info = component.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise RestoreError('Refusing a symlink or reparse point in a destination path')
    return target


def nonnegative_size(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def load_manifest(path, root):
    try:
        manifest = json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as exc:
        raise RestoreError('Cannot read the artifact manifest') from exc
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', manifest.get('repository', '')):
        raise RestoreError('Invalid GitHub repository in manifest')
    if not isinstance(manifest.get('release_tag'), str) or not manifest['release_tag']:
        raise RestoreError('Missing release tag')
    assets = {}
    for asset in manifest.get('assets', []):
        name = asset.get('name', '')
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*\.tar\.gz', name) or name in assets:
            raise RestoreError('Invalid or duplicate release asset name')
        if not re.fullmatch(r'[0-9a-f]{64}', asset.get('sha256', '')) or not nonnegative_size(asset.get('bytes')):
            raise RestoreError('Invalid asset size or SHA256')
        objects = asset.get('objects', [])
        if not isinstance(objects, list) or len(objects) != len(set(objects)):
            raise RestoreError('Duplicate or invalid object list')
        if not all(isinstance(x, str) and re.fullmatch(r'[0-9a-f]{64}', x) for x in objects):
            raise RestoreError('Invalid content-addressed object identifier')
        assets[name] = {**asset, 'expected_objects': {}}
    seen = set()
    files = manifest.get('files', [])
    if not isinstance(files, list):
        raise RestoreError('Invalid file list')
    for item in files:
        dest = safe_target(root, item.get('path'))
        norm = os.path.normcase(str(dest))
        if norm in seen:
            raise RestoreError('Duplicate destination in artifact manifest')
        seen.add(norm)
        digest = item.get('sha256', '')
        if not re.fullmatch(r'[0-9a-f]{64}', digest) or not nonnegative_size(item.get('bytes')):
            raise RestoreError('Invalid result size or SHA256')
        if item.get('object') != 'objects/' + digest or item.get('asset') not in assets:
            raise RestoreError('Invalid object-to-asset mapping')
        asset = assets[item['asset']]
        if digest not in asset['objects']:
            raise RestoreError('Result object is absent from its asset object list')
        previous = asset['expected_objects'].setdefault(digest, {'bytes': item['bytes'], 'files': []})
        if previous['bytes'] != item['bytes']:
            raise RestoreError('Conflicting sizes for one content-addressed object')
        previous['files'].append(item)
    for asset in assets.values():
        if set(asset['objects']) != set(asset['expected_objects']):
            raise RestoreError('An asset contains an unreferenced or missing object')
    return manifest, assets


def existing_state(root, item):
    path = safe_target(root, item['path'])
    if not path.exists():
        return 'missing'
    if not path.is_file() or path.stat().st_size != item['bytes'] or sha256(path) != item['sha256']:
        return 'different'
    return 'verified'


def token_from_environment_or_git(name, repository):
    token = os.environ.get(name, '').strip()
    if token:
        return token
    env = dict(os.environ, GIT_TERMINAL_PROMPT='0', GCM_INTERACTIVE='Never')
    try:
        result = subprocess.run(['git', 'credential', 'fill'],
                                input=f'protocol=https\nhost=github.com\npath={repository}.git\n\n',
                                capture_output=True, text=True, env=env, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RestoreError(f'No credential available; set {name} for this process or sign in with Git Credential Manager') from exc
    if result.returncode == 0:
        for line in result.stdout.splitlines():
            if line.startswith('password=') and line[9:]:
                return line[9:]
    raise RestoreError(f'No credential available; set {name} for this process or sign in with Git Credential Manager')


def valid_download_url(url):
    parsed = urlparse(url)
    host = (parsed.hostname or '').lower()
    try:
        port_ok = parsed.port in (None, 443)
    except ValueError:
        port_ok = False
    allowed = host in {'api.github.com', 'github.com'} or host.endswith('.githubusercontent.com')
    if parsed.scheme != 'https' or not port_ok or parsed.username or parsed.password or not allowed:
        raise RestoreError('Refusing a non-HTTPS or non-GitHub download redirect')
    return host


class GitHub:
    def __init__(self, token):
        try:
            import requests
        except ImportError as exc:
            raise RestoreError('Online restore requires requests: python -m pip install requests') from exc
        self.requests = requests
        self.session = requests.Session()
        # Prevent implicit .netrc credentials from reappearing on a media redirect.
        self.session.trust_env = False
        self.token = token

    def get(self, url, accept):
        valid_download_url(url)
        send_auth = True
        for _ in range(10):
            host = valid_download_url(url)
            headers = {'Accept': accept, 'User-Agent': 'Lx-Paper-v2-artifact-restore',
                       'X-GitHub-Api-Version': '2022-11-28'}
            if send_auth and host == 'api.github.com':
                headers['Authorization'] = 'Bearer ' + self.token
            try:
                response = self.session.get(url, headers=headers, stream=True,
                                            allow_redirects=False, timeout=(20, 120))
            except self.requests.RequestException as exc:
                raise RestoreError('HTTPS request failed; check connectivity and authentication') from exc
            if response.status_code in (301, 302, 303, 307, 308):
                location = response.headers.get('Location')
                response.close()
                if not location:
                    raise RestoreError('GitHub returned a redirect without a location')
                next_url = urljoin(url, location)
                next_host = valid_download_url(next_url)
                if next_host != host:
                    send_auth = False
                url = next_url
                continue
            if response.status_code != 200:
                status = response.status_code
                response.close()
                raise RestoreError(f'GitHub request returned HTTP {status}; check private-repository access and release availability')
            return response
        raise RestoreError('Too many GitHub download redirects')

    def json(self, url):
        response = self.get(url, 'application/vnd.github+json')
        try:
            return response.json()
        except ValueError as exc:
            raise RestoreError('GitHub returned invalid JSON metadata') from exc
        finally:
            response.close()

    def release_assets(self, repository, tag):
        base = 'https://api.github.com/repos/' + repository
        info = self.json(base)
        if info.get('private') is not True or str(info.get('full_name', '')).lower() != repository.lower():
            raise RestoreError('Repository identity/privacy check failed; expected the named private repository')
        release = self.json(base + '/releases/tags/' + quote(tag, safe=''))
        release_id = release.get('id')
        if not isinstance(release_id, int) or release.get('tag_name') != tag:
            raise RestoreError('Release identity check failed')
        assets = {}
        for page in range(1, 101):
            batch = self.json(f'{base}/releases/{release_id}/assets?per_page=100&page={page}')
            if not isinstance(batch, list):
                raise RestoreError('Invalid release asset list')
            for item in batch:
                name = item.get('name')
                if name in assets:
                    raise RestoreError('Duplicate asset names in GitHub release')
                assets[name] = item
            if len(batch) < 100:
                return base, assets
        raise RestoreError('Unexpectedly large release asset listing')

    def close(self):
        self.session.close()
        self.token = None


def check_cached(path, asset):
    if not path.is_file() or path.stat().st_size != asset['bytes'] or sha256(path) != asset['sha256']:
        raise RestoreError('Cached asset size/SHA256 mismatch: ' + asset['name'])


def download_asset(client, base, remote, asset, cache):
    if remote.get('size') != asset['bytes'] or not isinstance(remote.get('id'), int):
        raise RestoreError('Release asset metadata does not match manifest: ' + asset['name'])
    destination = safe_target(cache, asset['name'])
    fd, temp_name = tempfile.mkstemp(prefix=asset['name']+'.', suffix='.part', dir=cache)
    temp = Path(temp_name)
    response = None
    try:
        response = client.get(f'{base}/releases/assets/{remote["id"]}', 'application/octet-stream')
        digest = hashlib.sha256()
        count = 0
        output_stream = os.fdopen(fd, 'wb')
        fd = None
        with output_stream as output:
            for block in response.iter_content(chunk_size=1024*1024):
                if not block:
                    continue
                count += len(block)
                if count > asset['bytes']:
                    raise RestoreError('Downloaded asset exceeds its manifest size')
                digest.update(block)
                output.write(block)
        if count != asset['bytes'] or digest.hexdigest() != asset['sha256']:
            raise RestoreError('Downloaded asset failed its size/SHA256 check')
        if destination.exists():
            check_cached(destination, asset)
        else:
            os.link(temp, destination)  # Atomic create; never replaces an existing file.
    except client.requests.RequestException as exc:
        raise RestoreError('Asset download interrupted; no unverified archive was installed') from exc
    finally:
        if response is not None:
            response.close()
        # fd may still be open if the HTTP request failed before fdopen.
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        temp.unlink(missing_ok=True)
    return destination


def install_object(object_path, root, item):
    state = existing_state(root, item)
    if state == 'verified':
        return 0
    if state == 'different':
        raise RestoreError('Refusing to overwrite a different existing file: '+item['path'])
    destination = safe_target(root, item['path'])
    destination.parent.mkdir(parents=True, exist_ok=True)
    safe_target(root, item['path'])
    fd, temp_name = tempfile.mkstemp(prefix='.restore-', dir=destination.parent)
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, 'wb') as output, object_path.open('rb') as source:
            shutil.copyfileobj(source, output, 1024*1024)
        try:
            os.link(temp, destination)  # Atomic no-overwrite on Windows and POSIX.
        except FileExistsError:
            if existing_state(root, item) != 'verified':
                raise RestoreError('A different destination appeared during restore: '+item['path'])
            return 0
    finally:
        temp.unlink(missing_ok=True)
    return 1


def restore_archive(path, asset, root, cache):
    check_cached(path, asset)
    seen = set()
    restored = 0
    with tarfile.open(path, 'r:gz') as archive:
        for member in archive:
            if not member.isfile() or not re.fullmatch(r'objects/[0-9a-f]{64}', member.name):
                raise RestoreError('Archive contains a link, directory, traversal, or unexpected member')
            digest = member.name[8:]
            if digest in seen or digest not in asset['expected_objects']:
                raise RestoreError('Archive contains an unknown or duplicate object')
            seen.add(digest)
            expected = asset['expected_objects'][digest]
            if member.size != expected['bytes']:
                raise RestoreError('Object size differs from manifest')
            stream = archive.extractfile(member)
            if stream is None:
                raise RestoreError('Cannot read regular archive member')
            fd, temp_name = tempfile.mkstemp(prefix='.verified-object-', dir=cache)
            temp = Path(temp_name)
            try:
                h = hashlib.sha256()
                count = 0
                with os.fdopen(fd, 'wb') as output, stream:
                    for block in iter(lambda: stream.read(1024*1024), b''):
                        count += len(block)
                        if count > expected['bytes']:
                            raise RestoreError('Object exceeds its manifest size')
                        output.write(block)
                        h.update(block)
                if count != expected['bytes'] or h.hexdigest() != digest:
                    raise RestoreError('Object SHA256 verification failed')
                for item in expected['files']:
                    restored += install_object(temp, root, item)
            finally:
                temp.unlink(missing_ok=True)
    if seen != set(asset['expected_objects']):
        raise RestoreError('Archive is missing a manifest object')
    return restored


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1],
                        help='Destination repository root (defaults to this script\'s project)')
    parser.add_argument('--manifest', type=Path, help='Manifest path; default ROOT/artifacts/manifest.json')
    parser.add_argument('--cache-dir', type=Path, help='Cache directory; default ROOT/artifacts/cache')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--verify-only', action='store_true', help='Verify restored files without writes, credentials, or network')
    modes.add_argument('--from-cache', action='store_true', help='Restore verified cached assets without credentials or network')
    parser.add_argument('--token-env', default='GH_TOKEN', help='Environment variable containing a GitHub token; otherwise use Git Credential Manager')
    args = parser.parse_args(argv)
    root = args.root.resolve()
    manifest, assets = load_manifest(args.manifest or root/'artifacts/manifest.json', root)
    states = {item['path']: existing_state(root, item) for item in manifest['files']}
    conflicts = [name for name, state in states.items() if state == 'different']
    missing = [name for name, state in states.items() if state == 'missing']
    if conflicts:
        raise RestoreError('Refusing to overwrite different existing files: '+', '.join(conflicts[:8]))
    if args.verify_only:
        print(json.dumps({'status': 'PASS' if not missing else 'MISSING', 'verified': len(states)-len(missing),
                          'missing': len(missing), 'missing_paths_preview': missing[:8], 'network_used': False}))
        return 0 if not missing else 1
    if not missing:
        print(json.dumps({'status': 'PASS', 'verified': len(states), 'restored': 0, 'network_used': False}))
        return 0
    cache = (args.cache_dir or root/'artifacts/cache').resolve()
    cache.mkdir(parents=True, exist_ok=True)
    required = [asset for asset in assets.values() if any(states[f['path']] == 'missing'
                for obj in asset['expected_objects'].values() for f in obj['files'])]
    downloads = []
    for asset in required:
        path = safe_target(cache, asset['name'])
        if path.exists():
            check_cached(path, asset)
        elif args.from_cache:
            raise RestoreError('Required cached asset is missing: '+asset['name'])
        else:
            downloads.append(asset)
    client = None
    try:
        if downloads:
            client = GitHub(token_from_environment_or_git(args.token_env, manifest['repository']))
            base, remote_assets = client.release_assets(manifest['repository'], manifest['release_tag'])
            for asset in downloads:
                if asset['name'] not in remote_assets:
                    raise RestoreError('Release asset is missing: '+asset['name'])
                print('Downloading '+asset['name'], flush=True)
                download_asset(client, base, remote_assets[asset['name']], asset, cache)
        restored = 0
        for asset in required:
            print('Restoring '+asset['name'], flush=True)
            restored += restore_archive(safe_target(cache, asset['name']), asset, root, cache)
        if any(existing_state(root, item) != 'verified' for item in manifest['files']):
            raise RestoreError('Final restored-file verification failed')
        print(json.dumps({'status': 'PASS', 'verified': len(states), 'restored': restored,
                          'network_used': bool(downloads), 'cached_assets_used': len(required)}))
        return 0
    finally:
        if client is not None:
            client.close()


def main():
    try:
        return run()
    except (RestoreError, OSError, tarfile.TarError, ValueError, KeyError, TypeError) as exc:
        print('Restore failed: '+str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
