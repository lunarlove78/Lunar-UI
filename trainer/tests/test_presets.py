from __future__ import annotations

from pathlib import Path

import pytest

from app import presets as P
from app.schema import MODES


@pytest.fixture(autouse=True)
def user_dir(tmp_path, monkeypatch):
    d = tmp_path / "user"
    d.mkdir()
    monkeypatch.setattr(P, "USER_DIR", d)
    return d


def test_round_trip():
    values = {"network_dim": 48, "learning_rate": 0.0002, "train_dir": "X:\\img"}
    saved = P.save_preset("My Test Preset", "sdxl_lora", values)
    assert saved["warnings"] == []

    loaded = P.load_preset("My Test Preset")
    assert loaded["mode"] == "sdxl_lora"
    assert loaded["name"] == "My Test Preset"
    assert loaded["builtin"] is False
    assert loaded["values"]["network_dim"] == 48
    assert loaded["values"]["learning_rate"] == pytest.approx(0.0002)
    assert loaded["values"]["train_dir"] == "X:\\img"

    assert "My_Test_Preset.toml" in P.delete_preset("My Test Preset")["deleted"]
    with pytest.raises(P.PresetError):
        P.load_preset("My Test Preset")


def test_unknown_keys_are_dropped_with_a_warning():
    clean, warnings = P.validate_values(
        "sdxl_lora", {"network_dim": 8, "removed_in_v2": 1}
    )
    assert clean["network_dim"] == 8
    assert "removed_in_v2" not in clean
    assert any("removed_in_v2" in w for w in warnings)


def test_unset_values_are_dropped():
    """The UI posts a full values dict with nulls; TOML cannot hold them."""
    saved = P.save_preset(
        "Nullish",
        "sdxl_lora",
        {
            "network_dim": 8,
            "network_dropout": None,
            "train_dir": "X:\\img",
            "class_tokens": None,
            "keep_tokens": 0,
        },
    )
    assert "network_dropout" not in saved["values"]
    assert "class_tokens" not in saved["values"]
    assert saved["values"]["keep_tokens"] == 0
    assert P.load_preset("Nullish")["values"]["network_dim"] == 8


def test_mode_scoped_keys_are_rejected_for_the_wrong_mode():
    clean, warnings = P.validate_values("sdxl_lora", {"timestep_sampling": "sigmoid"})
    assert clean == {}
    assert any("timestep_sampling" in w for w in warnings)

    clean, warnings = P.validate_values("anima_lora", {"timestep_sampling": "sigmoid"})
    assert clean == {"timestep_sampling": "sigmoid"}
    assert warnings == []


def test_secrets_are_never_saved():
    saved = P.save_preset("Secretish", "sdxl_lora", {"wandb_api_key": "abc123"})
    assert "wandb_api_key" not in saved["values"]
    assert any("secret" in w.lower() for w in saved["warnings"])
    raw = (P.USER_DIR / "Secretish.toml").read_text(encoding="utf-8")
    assert "abc123" not in raw


@pytest.mark.parametrize("bad", ["", "   ", "../escape", "a/b", "x" * 200])
def test_bad_names_are_refused(bad):
    with pytest.raises(P.PresetError):
        P.save_preset(bad, "sdxl_lora", {})


def test_unknown_mode_is_refused():
    with pytest.raises(P.PresetError):
        P.save_preset("ok", "no_such_mode", {})


def test_base_presets_load_cleanly():
    builtin = [p for p in P.list_presets() if p["builtin"]]
    assert len(builtin) == 26
    for p in builtin:
        assert p["mode"] in MODES
        assert p["warnings"] == [], (p["file"], p["warnings"])


def test_list_presets_filters_by_mode():
    extra = {"sdxl_vpred_lora", "anima_lora"}
    for mode in MODES:
        got = P.list_presets(mode)
        assert len(got) == (5 if mode in extra else 4)
        assert {p["mode"] for p in got} == {mode}


# ---------------------------------------------------------------- migration


def test_one_old_subset_becomes_the_dataset_folder():
    clean, warnings = P.validate_values("sdxl_lora", {
        "subsets": [{"image_dir": "X:/7_set", "num_repeats": 7,
                     "shuffle_caption": True, "keep_tokens": 2}],
    })
    assert clean["train_dir"] == str(Path("X:/"))
    assert clean["num_repeats"] == 7
    assert clean["shuffle_caption"] is True
    assert clean["keep_tokens"] == 2
    assert "subsets" not in clean
    assert len(warnings) == 1


def test_several_old_subsets_use_their_common_parent():
    clean, warnings = P.validate_values("sdxl_lora", {
        "subsets": [
            {"image_dir": "X:/sets/3_a", "num_repeats": 3},
            {"image_dir": "X:/sets/1_b", "num_repeats": 1},
        ],
    })
    assert Path(clean["train_dir"]) == Path("X:/sets")
    assert len(warnings) == 1
    assert "2 subsets" in warnings[0]


def test_several_unrelated_old_subsets_take_the_first_with_a_notice():
    clean, warnings = P.validate_values("sdxl_lora", {
        "subsets": [
            {"image_dir": "X:/one/a"},
            {"image_dir": "Y:/other/b"},
        ],
    })
    assert clean["train_dir"] == "X:/one/a"
    assert len(warnings) == 2
    assert "unrelated" in warnings[0]


def test_migration_never_overwrites_a_folder_that_is_already_set():
    clean, _ = P.validate_values("sdxl_lora", {
        "train_dir": "X:/new",
        "subsets": [{"image_dir": "X:/old"}],
    })
    assert clean["train_dir"] == "X:/new"


def test_an_old_preset_with_no_subsets_is_untouched():
    clean, warnings = P.validate_values("sdxl_lora", {"network_dim": 8, "subsets": []})
    assert clean == {"network_dim": 8}
    assert warnings == []
