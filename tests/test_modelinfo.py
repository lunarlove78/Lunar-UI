"""Reading a model's base type out of its safetensors header.

No real weights anywhere: a safetensors file is a length, a JSON index and the
bytes, so a file with an index and no bytes is enough to exercise every branch.
``env.setup_env()`` in conftest points TMP inside the project, so pytest's
``tmp_path`` is already under ``tmp/``.
"""

import json
import struct

import pytest

from lunar.engine import modelinfo


def write_safetensors(path, keys, metadata=None):
    """A .safetensors file holding *keys* and no tensor data at all."""
    header = {
        name: {"dtype": "F16", "shape": [1], "data_offsets": [0, 0]} for name in keys
    }
    if metadata is not None:
        header["__metadata__"] = metadata
    blob = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(blob)) + blob)
    return path


@pytest.fixture(autouse=True)
def clean_cache():
    modelinfo.forget()
    yield
    modelinfo.forget()


# ---------------------------------------------------------------------------
# the header itself
# ---------------------------------------------------------------------------
def test_the_header_comes_back_as_a_dict(tmp_path):
    path = write_safetensors(tmp_path / "a.safetensors", ["some.weight"])
    header = modelinfo.read_header(path)
    assert "some.weight" in header


def test_a_non_safetensors_file_has_no_header(tmp_path):
    path = tmp_path / "a.ckpt"
    path.write_bytes(b"pickled, not indexed")
    assert modelinfo.read_header(path) is None


def test_a_corrupt_file_is_not_an_error(tmp_path):
    path = tmp_path / "broken.safetensors"
    # a length that promises far more JSON than the file holds
    path.write_bytes(struct.pack("<Q", 4096) + b"{")
    assert modelinfo.read_header(path) is None
    assert modelinfo.base_type(path) is None


def test_an_absurd_length_is_refused(tmp_path):
    path = tmp_path / "huge.safetensors"
    path.write_bytes(struct.pack("<Q", modelinfo.MAX_HEADER_BYTES + 1) + b"{}")
    assert modelinfo.read_header(path) is None


def test_a_missing_file_is_not_an_error(tmp_path):
    assert modelinfo.base_type(tmp_path / "nothing.safetensors") is None


# ---------------------------------------------------------------------------
# the three marks
# ---------------------------------------------------------------------------
def test_anima_is_found_by_its_llm_adapter(tmp_path):
    path = write_safetensors(
        tmp_path / "anima.safetensors",
        ["net.blocks.0.attn.qkv.weight", "llm_adapter.proj.weight"],
    )
    assert modelinfo.base_type(path) == "anima"


def test_anima_wins_over_everything_else(tmp_path):
    """Checked first, so a file carrying both marks is still Anima."""
    path = write_safetensors(
        tmp_path / "both.safetensors",
        ["llm_adapter.proj.weight", "conditioner.embedders.1.model.ln_final.weight"],
    )
    assert modelinfo.base_type(path) == "anima"


def test_sdxl_is_found_by_its_second_text_encoder(tmp_path):
    path = write_safetensors(
        tmp_path / "sdxl.safetensors",
        ["conditioner.embedders.1.model.ln_final.weight"],
    )
    assert modelinfo.base_type(path) == "sdxl"


def test_sdxl_is_found_by_the_label_embedding(tmp_path):
    path = write_safetensors(
        tmp_path / "sdxl2.safetensors",
        ["model.diffusion_model.label_emb.0.0.weight"],
    )
    assert modelinfo.base_type(path) == "sdxl"


def test_a_vpred_checkpoint_carries_the_tensor_that_says_so(tmp_path):
    path = write_safetensors(
        tmp_path / "noob.safetensors",
        ["model.diffusion_model.label_emb.0.0.weight", "v_pred"],
    )
    assert modelinfo.base_type(path) == "sdxl-vpred"


@pytest.mark.parametrize("declared", ["v", "v_prediction", "V-Prediction"])
def test_vpred_is_also_read_off_modelspec(tmp_path, declared):
    path = write_safetensors(
        tmp_path / f"spec-{declared}.safetensors",
        ["model.diffusion_model.label_emb.0.0.weight"],
        metadata={"modelspec.prediction_type": declared},
    )
    assert modelinfo.base_type(path) == "sdxl-vpred"


def test_epsilon_in_modelspec_stays_plain_sdxl(tmp_path):
    path = write_safetensors(
        tmp_path / "eps.safetensors",
        ["model.diffusion_model.label_emb.0.0.weight"],
        metadata={"modelspec.prediction_type": "epsilon"},
    )
    assert modelinfo.base_type(path) == "sdxl"


def test_vpred_without_sdxl_is_left_unmarked(tmp_path):
    """Only the three families are marked; a v-pred SD1.5 is not one of them."""
    path = write_safetensors(
        tmp_path / "sd15.safetensors",
        ["model.diffusion_model.input_blocks.0.0.weight", "v_pred"],
    )
    assert modelinfo.base_type(path) is None


def test_an_unrecognised_file_is_left_unmarked(tmp_path):
    path = write_safetensors(tmp_path / "who.safetensors", ["a.b.c.weight"])
    assert modelinfo.base_type(path) is None


# ---------------------------------------------------------------------------
# the cache
# ---------------------------------------------------------------------------
def test_the_cache_is_dropped_when_the_file_changes(tmp_path):
    path = write_safetensors(
        tmp_path / "swap.safetensors", ["model.diffusion_model.label_emb.0.0.weight"]
    )
    assert modelinfo.base_type(path) == "sdxl"

    # Same name, different contents: the key carries size and mtime, so the
    # header is read again rather than the first answer handed back.
    write_safetensors(path, ["llm_adapter.proj.weight", "padding.to.change.size"])
    assert modelinfo.base_type(path) == "anima"


def test_the_same_file_is_only_read_once(tmp_path, monkeypatch):
    path = write_safetensors(
        tmp_path / "once.safetensors", ["model.diffusion_model.label_emb.0.0.weight"]
    )
    assert modelinfo.base_type(path) == "sdxl"

    def explode(_path):  # pragma: no cover - must never run
        raise AssertionError("read_header() was called again")

    monkeypatch.setattr(modelinfo, "read_header", explode)
    assert modelinfo.base_type(path) == "sdxl"
