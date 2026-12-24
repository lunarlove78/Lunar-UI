"""Exercise only the updater against local Git repos, without installing dependencies."""
import os
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.name != 'nt', reason='Windows batch installer')
ROOT = Path(__file__).resolve().parent.parent


def git(path, *args):
    return subprocess.run(['git', '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', *args],
                          cwd=path, check=True, capture_output=True, text=True, timeout=20).stdout.strip()


def fixture_checkout(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    script = (ROOT / 'install.bat').read_text()
    script = script.replace('\n:dependencies\n', '\n:dependencies\necho old>dependency-version.txt\nexit /b 0\n')
    (source / 'install.bat').write_text(script)
    git(source, 'init', '-b', 'main')
    git(source, 'add', 'install.bat')
    git(source, 'commit', '-m', 'Initial installer')
    checkout = tmp_path / 'checkout'
    git(tmp_path, 'clone', str(source), str(checkout))
    (source / 'install.bat').write_text(script.replace('echo old>', 'echo updated>'))
    git(source, 'commit', '-am', 'Update dependency steps')
    return source, checkout


def test_updater_pulls_and_runs_new_installer(tmp_path):
    source, checkout = fixture_checkout(tmp_path)
    result = subprocess.run(['cmd.exe', '/d', '/c', 'install.bat'], cwd=checkout,
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr
    assert git(checkout, 'rev-parse', 'HEAD') == git(source, 'rev-parse', 'HEAD')
    assert (checkout / 'dependency-version.txt').read_text().strip() == 'updated'


def test_failed_pull_preserves_local_changes_and_stops_install(tmp_path):
    _, checkout = fixture_checkout(tmp_path)
    path = checkout / 'install.bat'
    local = path.read_text().replace('echo old>', 'echo local>')
    path.write_text(local)
    result = subprocess.run(['cmd.exe', '/d', '/c', 'install.bat'], cwd=checkout,
                            capture_output=True, text=True, timeout=20)
    assert result.returncode != 0
    assert path.read_text() == local
    assert not (checkout / 'dependency-version.txt').exists()
