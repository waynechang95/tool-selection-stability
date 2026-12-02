"""Validation, provenance and process locking for local experiments."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
import math
import platform
import re
import shutil
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
SAFE_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}\Z')


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def write_json(path: Path, value: object) -> None:
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', encoding='utf-8') as handle:
        handle.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
        handle.flush()
    temp.replace(path)


def require_local_service(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if (parsed.scheme != 'http' or parsed.hostname not in {'127.0.0.1', 'localhost', '::1'}
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or parsed.path not in {'', '/'}):
        raise ValueError('service_url must be an HTTP localhost origin without credentials')
    if parsed.port is not None and not 1 <= parsed.port <= 65535:
        raise ValueError('Invalid service port')


def readiness(url: str, expected_device: str | None = None) -> dict:
    require_local_service(url)
    with urllib.request.urlopen(url.rstrip('/') + '/health', timeout=10) as response:
        info = json.load(response)
    if info.get('status') != 'ok' or 'english' not in info.get('loaded', []):
        raise RuntimeError('Local Laya service must be ready with english loaded')
    actual = info.get('checkpoint_devices', {}).get('english', info.get('device'))
    if expected_device and actual != expected_device:
        raise RuntimeError(f'Expected device {expected_device}, got {actual}')
    return info


def positive_int(value: object, field: str, maximum: int) -> int:
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f'{field} must be an integer in [1, {maximum}]')
    return value


def safe_id(value: object, field: str) -> None:
    if not isinstance(value, str) or not SAFE_ID.fullmatch(value):
        raise ValueError(f'{field} must be a safe nonempty ID (letters, numbers, _, ., -)')


def validate_suite(suite: dict, tasks: list[dict]) -> None:
    from state_templates import TEMPLATES
    if suite.get('state_template', 'current') not in TEMPLATES:
        raise ValueError('Unknown state_template')
    safe_id(suite.get('name'), 'name')
    require_local_service(suite.get('service_url', ''))
    positive_int(suite.get('max_steps'), 'max_steps', 100)
    positive_int(suite.get('variants'), 'variants', 10)
    positive_int(suite.get('request_timeout_seconds'), 'request_timeout_seconds', 300)
    if type(suite.get('seed')) is not int:
        raise ValueError('seed must be an integer')
    if suite.get('expected_device') not in (None, 'cpu', 'mps', 'cuda'):
        raise ValueError('expected_device must be cpu/mps/cuda')
    policies = suite.get('policies')
    if not isinstance(policies, list) or not policies:
        raise ValueError('policies must be a nonempty list')
    ids = set()
    for policy in policies:
        safe_id(policy.get('id'), 'policy.id')
        if policy['id'] in ids:
            raise ValueError('Policy IDs must be unique')
        ids.add(policy['id'])
        if policy.get('name') not in {'none', 'fixed', 'margin'}:
            raise ValueError('Unsupported policy')
        field = {'fixed': 'strength', 'margin': 'margin'}.get(policy['name'])
        if field:
            value = policy.get(field)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'{field} must be finite in [0, 1]')
    for task in tasks:
        safe_id(task['id'], 'task.id')


def environment() -> dict:
    return {'python': sys.version, 'platform': platform.platform(),
            'packages': dict(sorted((d.metadata['Name'].lower(), d.version)
                                   for d in importlib.metadata.distributions() if d.metadata['Name']))}


def sources() -> dict:
    paths = list(ROOT.glob('*.py')) + [ROOT / 'requirements.txt', ROOT / 'requirements.resolved.txt',
        REPO / 'standalone/laya/experiment.py', REPO / 'standalone/laya/client.py',
        REPO / 'standalone/laya/serve.py']
    return {str(path.relative_to(REPO)): file_sha(path) for path in sorted(paths)}


def model_snapshot(path: Path | None) -> dict | None:
    if path is None:
        return None
    manifest = json.loads(path.read_text())
    model = Path(manifest['path']).resolve()
    files = sorted(p for p in model.rglob('*') if p.is_file())
    if not files or not (model / 'model.safetensors').is_file():
        raise RuntimeError('Checkpoint files missing')
    return {'manifest_path': str(path), 'manifest_sha256': file_sha(path),
            'metadata': manifest, 'route': str(model),
            'files_sha256': {str(p.relative_to(model)): file_sha(p) for p in files}}


@contextmanager
def run_lock(run_dir: Path):
    """A process-held advisory lock; OS releases it even after SIGKILL."""
    with (run_dir / '.run.lock').open('a+') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another process holds this run lock') from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def archive_sources(run_dir: Path, manifest: dict) -> None:
    """Save the exact executable sources, not just hashes that drift after edits."""
    for relative, expected in manifest.items():
        source = REPO / relative
        if file_sha(source) != expected:
            raise RuntimeError(f'Source changed while creating snapshot: {relative}')
        destination = run_dir / 'source_snapshot' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
