import pytest

from app.builder import build
from app.presets import list_presets, load_preset
from app.schema import MODES, defaults_for, option_map
from conftest import values_for


QUALITY = [p for p in list_presets() if p['builtin'] and '-quality-' in p['file']]


def test_quality_presets_cover_every_mode_and_goal():
    assert len(QUALITY) == 12
    for mode, info in MODES.items():
        goals = ['character', 'style'] if info['kind'] == 'lora' else ['style', 'broad-dataset']
        assert {p['file'] for p in QUALITY if p['mode'] == mode} == {
            f'{mode}-quality-{goal}.toml' for goal in goals}


@pytest.mark.parametrize('preset', QUALITY, ids=lambda p: p['file'])
def test_quality_presets_build_without_repairs(preset, tmp_path, fake_model_paths):
    mode = preset['mode']
    assert not preset['warnings']
    assert preset['preserve_paths']
    assert not ({'pretrained_model_name_or_path', 'vae', 'qwen3', 'train_dir',
                 'output_name', 'resume', 'network_weights'} & preset['values'].keys())
    options = option_map(mode)
    for key, value in preset['values'].items():
        if options[key].type == 'choice':
            assert value in options[key].choices, (key, value)
    v = values_for(mode, {**defaults_for(mode), **preset['values']}, fake_model_paths)
    v['sample_prompts'] = 'a portrait of test_subject --s 42'
    result = build(mode, v, tmp_path / 'run')
    assert not result['errors'], result['errors']
    assert not result['warnings'], result['warnings']
    cfg = result['config']
    assert cfg['save_every_n_epochs'] == cfg['sample_every_n_epochs'] == 1
    assert 'full_bf16' not in cfg
    assert cfg['cache_text_encoder_outputs']
    if MODES[mode]['kind'] == 'lora':
        assert cfg['network_train_unet_only']
        assert cfg['text_encoder_lr'] == 0.0
    if MODES[mode]['family'] == 'anima':
        assert cfg['llm_adapter_lr'] == 0.0
        assert not any(a == 'train_llm_adapter=true' for a in cfg.get('network_args', []))
    ds = result['dataset']['datasets'][0]
    assert not ds.get('shuffle_caption')
    assert not ds.get('caption_dropout_rate')
    assert not ds.get('caption_tag_dropout_rate')


def test_only_opted_in_builtins_preserve_paths(tmp_path, monkeypatch):
    from app import presets
    assert not load_preset('sdxl_lora-24gb', builtin=True)['preserve_paths']
    monkeypatch.setattr(presets, 'USER_DIR', tmp_path)
    (tmp_path / 'user.toml').write_text(
        'name="User"\nmode="sdxl_lora"\npreserve_paths=true\n[values]\nnetwork_dim=32\n')
    assert not load_preset('user', builtin=False)['preserve_paths']
