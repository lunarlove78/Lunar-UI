import json

from app.runner import number_final_checkpoint


def _log(tmp_path, files):
    log = tmp_path / "checkpoints.jsonl"
    rows = []
    for i, f in enumerate(files, 1):
        (tmp_path / f).write_bytes(b"x")
        rows.append({"epoch": i, "file": f, "path": str(tmp_path / f)})
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return log


def _rows(log):
    return [json.loads(ln) for ln in log.read_text(encoding="utf-8").splitlines()]


def test_final_save_gets_the_epoch_number(tmp_path):
    log = _log(tmp_path, ["lora-001.safetensors", "lora-002.safetensors",
                          "lora.safetensors"])
    new = number_final_checkpoint(log, 3)
    assert new == tmp_path / "lora-003.safetensors"
    assert new.is_file() and not (tmp_path / "lora.safetensors").exists()
    last = _rows(log)[-1]
    assert last["file"] == "lora-003.safetensors"
    assert last["path"] == str(new)
    assert _rows(log)[0]["file"] == "lora-001.safetensors"


def test_taken_name_is_left_alone(tmp_path):
    log = _log(tmp_path, ["lora.safetensors"])
    (tmp_path / "lora-003.safetensors").write_bytes(b"old")
    assert number_final_checkpoint(log, 3) is None
    assert (tmp_path / "lora.safetensors").is_file()
    assert (tmp_path / "lora-003.safetensors").read_bytes() == b"old"
    assert _rows(log)[-1]["file"] == "lora.safetensors"


def test_already_numbered_or_no_epoch_does_nothing(tmp_path):
    log = _log(tmp_path, ["lora-002.safetensors"])
    assert number_final_checkpoint(log, 2) is None
    log2 = _log(tmp_path, ["other.safetensors"])
    assert number_final_checkpoint(log2, None) is None
    assert (tmp_path / "other.safetensors").is_file()
