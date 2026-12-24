import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import dataset, runconfig, runs, server, settings
from app.runner import EpochWatch, parse_checkpoint_line


def test_train_folder_only_counts_named_datasets(tmp_path):
    for name in ['1_character', '3_style', 'samples', '_runs', 'plain', '0_disabled']:
        d = tmp_path / name
        d.mkdir()
        Image.new('RGB', (64, 64)).save(d / 'a.png')
    Image.new('RGB', (64, 64)).save(tmp_path / 'loose.png')
    result = dataset.resolve_all({'train_dir': str(tmp_path)})
    assert not result.errors
    assert [(s.name, s.num_repeats) for s in result.subsets] == [('1_character', 1), ('3_style', 3)]
    overridden = dataset.resolve_all({'train_dir': str(tmp_path), 'num_repeats': 7})
    assert [s.num_repeats for s in overridden.subsets] == [7, 7]


def test_run_config_round_trip_and_secret_removal(tmp_path):
    values = {'train_dir': str(tmp_path), 'output_name': 'character', 'network_dim': 16,
              'wandb_api_key': 'never-save-this'}
    result = runconfig.write_for_run('sdxl_lora', values)
    path = tmp_path / 'character.run.toml'
    assert Path(result['path']) == path
    assert 'never-save-this' not in path.read_text()
    imported = runconfig.import_run_config(path)
    assert imported['values']['train_dir'] == str(tmp_path)
    assert imported['values']['network_dim'] == 16
    assert imported['mode'] == 'sdxl_lora'
    path.write_text('kind = "another-app"')
    with pytest.raises(runconfig.RunConfigError):
        runconfig.export_run_config(path, 'sdxl_lora', values)


@pytest.mark.parametrize('name', ['../outside', 'C:/outside', '..', 'bad:name'])
def test_auto_config_cannot_escape_train_folder(tmp_path, name):
    with pytest.raises(runconfig.RunConfigError):
        runconfig.write_for_run('sdxl_lora', {'train_dir': str(tmp_path), 'output_name': name})


@pytest.mark.parametrize('text', [
    'kind="lunartrain-run"\nversion=2\nmode="sdxl_lora"\n[values]',
    'kind="lunartrain-run"\nversion=1\nmode="sdxl_lora"\nvalues="wrong"',
    'kind="lunartrain-run"\nversion=1\nmode=[]\n[values]',
])
def test_invalid_config_reports_useful_error(tmp_path, text):
    path = tmp_path / 'bad.toml'
    path.write_text(text)
    with pytest.raises(runconfig.RunConfigError):
        runconfig.import_run_config(path)


def test_epoch_boundaries_and_checkpoint_paths(tmp_path, monkeypatch):
    watch = EpochWatch()
    assert watch.feed({'epoch': 1}) is None
    watch.feed({'step': 10, 'avr_loss': 0.4})
    row = watch.feed({'epoch': 2})
    assert row['epoch'] == 1 and row['epoch_loss'] == 0.4
    watch.feed({'step': 20, 'avr_loss': 0.2})
    last = watch.finish()
    assert last['epoch'] == 2 and last['epoch_loss'] == 0.2
    assert watch.finish() is None
    path = tmp_path / 'model name.safetensors'
    path.write_bytes(b'checkpoint')
    assert parse_checkpoint_line('saving checkpoint: ' + str(path)) == str(path)
    d = tmp_path / '_runs' / 'test'
    d.mkdir(parents=True)
    (d / 'metrics.jsonl').write_text(json.dumps(row) + '\n' + json.dumps(last) + '\n')
    (d / 'checkpoints.jsonl').write_text(json.dumps({'epoch': 1, 'step': 10, 'path': str(path)}))
    monkeypatch.setattr(runs, 'run_dir', lambda _: d)
    data = runs.epochs_for('test')
    assert [e['loss'] for e in data['epochs']] == [0.4, 0.2]
    assert data['checkpoints'][0]['exists']
    assert data['checkpoints'][0]['size'] == len(b'checkpoint')
    path.unlink()
    assert not runs.epochs_for('test')['checkpoints'][0]['exists']


def test_start_uses_train_folder_and_saves_config(tmp_path, fake_model_paths, monkeypatch):
    monkeypatch.setattr(settings, 'SETTINGS_PATH', tmp_path / 'settings.json')
    jobs = []
    monkeypatch.setattr(server.RUNNER, 'enqueue', jobs.append)
    values = {'train_dir': str(tmp_path), 'pretrained_model_name_or_path': fake_model_paths['model'],
              'output_name': 'character', 'max_train_epochs': 2}
    with TestClient(server.app, base_url='http://127.0.0.1:7870', client=('127.0.0.1', 50000)) as client:
        result = client.post('/api/train', json={'mode': 'sdxl_lora', 'values': values}).json()
        assert result['ok'], result
        assert Path(jobs[0].run_dir).parent == tmp_path / '_runs'
        assert (tmp_path / 'character.run.toml').is_file()
        assert result['config']['output_dir'] == str(tmp_path)
        assert Path(result['config']['logging_dir']) == Path(jobs[0].run_dir) / 'tensorboard'
        assert client.get('/api/runs/' + result['run'] + '/epochs').json() == {'epochs': [], 'checkpoints': []}
        # Changing the selected folder while a queued job finishes must still update its own file.
        settings.write_settings({'train_dir': str(tmp_path / 'other')})
        server._sync_run_state({**jobs[0].public(), 'state': 'done'})
        saved = json.loads((Path(jobs[0].run_dir) / 'run.json').read_text())
        assert saved['state'] == 'done'


def test_old_runs_recover_epoch_loss_from_step_metrics(tmp_path, monkeypatch):
    (tmp_path / 'run.json').write_text(json.dumps({'state': 'done'}))
    rows = [{'epoch': 1}, {'step': 10, 'avr_loss': 0.4},
            {'epoch': 2}, {'step': 20, 'avr_loss': 0.2}]
    (tmp_path / 'metrics.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
    monkeypatch.setattr(runs, 'run_dir', lambda _: tmp_path)
    assert runs.epochs_for('old')['epochs'] == [
        {'epoch': 1, 'loss': 0.4, 'step': 10}, {'epoch': 2, 'loss': 0.2, 'step': 20}]


def test_dataset_refresh_clears_scan_cache(tmp_path, monkeypatch):
    cleared = []
    monkeypatch.setattr(dataset, 'clear_cache', lambda: cleared.append(True))
    monkeypatch.setattr(dataset, 'dataset_stats', lambda values: {'values': values})
    with TestClient(server.app, base_url='http://127.0.0.1:7870', client=('127.0.0.1', 50000)) as client:
        payload = {'values': {'train_dir': str(tmp_path)}}
        assert client.post('/api/dataset', json=payload).status_code == 200
        assert not cleared
        assert client.post('/api/dataset', json={**payload, 'force': True}).status_code == 200
        assert cleared == [True]
