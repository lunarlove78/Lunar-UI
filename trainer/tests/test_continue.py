import json
import os

import pytest

from app import runs


def make_run(tmp_path, monkeypatch, mode='sdxl_lora'):
    d = tmp_path / '_runs' / 'test'
    d.mkdir(parents=True)
    (d / 'run.json').write_text(json.dumps({
        'mode': mode, 'train_dir': str(tmp_path), 'output_name': 'char',
        'created_at': 1000.0, 'started_at': 1000.0,
        'values': {'output_name': 'char', 'network_dim': 16},
    }))
    monkeypatch.setattr(runs, 'run_dir', lambda _: d)
    return d


def write_ckpt(tmp_path, d, *names):
    rows = []
    for n in names:
        p = tmp_path / n
        p.write_bytes(b'x')
        rows.append(json.dumps({'epoch': 1, 'step': 10, 'path': str(p)}))
    (d / 'checkpoints.jsonl').write_text('\n'.join(rows) + '\n')


def test_resume_prefers_newest_state_folder(tmp_path, monkeypatch):
    d = make_run(tmp_path, monkeypatch)
    write_ckpt(tmp_path, d, 'char-000001.safetensors')
    old = tmp_path / 'char-000001-state'
    new = tmp_path / 'char-state'
    for i, p in enumerate([old, new, tmp_path / 'other-state']):
        p.mkdir()
        os.utime(p, (2000 + i, 2000 + i))
    plan = runs.continue_plan('test')
    assert plan['kind'] == 'resume'
    assert plan['values'] == {'resume': str(new)}


def test_finetune_resume_renames_output(tmp_path, monkeypatch):
    make_run(tmp_path, monkeypatch, mode='sdxl_finetune')
    (tmp_path / 'char-state').mkdir()
    (tmp_path / 'char-000001.safetensors').write_bytes(b'x')
    plan = runs.continue_plan('test')
    assert plan['kind'] == 'resume'
    assert plan['values']['output_name'] == 'char-cont'


def test_lora_without_state_uses_newest_existing_checkpoint(tmp_path, monkeypatch):
    d = make_run(tmp_path, monkeypatch)
    write_ckpt(tmp_path, d, 'char-000001.safetensors', 'char-000002.safetensors')
    (tmp_path / 'char-000002.safetensors').unlink()
    (tmp_path / 'char-cont.safetensors').write_bytes(b'x')
    plan = runs.continue_plan('test')
    assert plan['kind'] == 'weights'
    assert plan['values'] == {
        'resume': None,
        'network_weights': str(tmp_path / 'char-000001.safetensors'),
        'dim_from_weights': True,
        'output_name': 'char-cont2',
    }


def test_finetune_without_state_swaps_base_model(tmp_path, monkeypatch):
    make_run(tmp_path, monkeypatch, mode='sdxl_finetune')
    (tmp_path / 'char.safetensors').write_bytes(b'x')
    plan = runs.continue_plan('test')
    assert plan['values']['pretrained_model_name_or_path'] == str(tmp_path / 'char.safetensors')
    assert 'network_weights' not in plan['values']


def test_state_older_than_run_is_ignored(tmp_path, monkeypatch):
    make_run(tmp_path, monkeypatch)
    stale = tmp_path / 'char-state'
    stale.mkdir()
    os.utime(stale, (10, 10))
    with pytest.raises(runs.RunError):
        runs.continue_plan('test')
