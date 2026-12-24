"""Extra networks: listing, previews, traversal refusal, safetensors headers."""

import json
import struct

import pytest
from fastapi.testclient import TestClient

from lunar.server import networks
from lunar.server.app import create_app

# a 1x1 PNG
PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
    "1f15c4890000000a49444154789c6300010000050001"
    "0d0a2db40000000049454e44ae426082"
)


def write_safetensors(path, metadata):
    header = json.dumps({"__metadata__": metadata}).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 16)
    return path


@pytest.fixture
def models(tmp_path, monkeypatch):
    """A synthetic models tree, with every kind pointed at it."""
    roots = {}
    for kind in networks.KINDS:
        root = tmp_path / kind
        root.mkdir()
        roots[kind] = root
    monkeypatch.setattr(networks, "kind_folder", lambda kind: roots[kind])
    monkeypatch.setattr(networks, "kind_folders", lambda kind: [roots[kind]])

    write_safetensors(roots["lora"] / "plain.safetensors", {"ss_tag": "x"})
    (roots["lora"] / "sub").mkdir()
    write_safetensors(roots["lora"] / "sub" / "nested.safetensors", {})
    (roots["lora"] / "sub" / "nested.preview.png").write_bytes(PNG)
    (roots["lora"] / "sub" / "nested.json").write_text(
        json.dumps(
            {
                "activation text": "magic, sparkle",
                "preferred weight": 0.75,
                "negative text": "ugly",
                "description": "a nested lora",
            }
        ),
        encoding="utf-8",
    )
    (roots["checkpoints"] / "base.safetensors").write_bytes(b"\x00" * 8)
    (roots["checkpoints"] / "base.png").write_bytes(PNG)
    (roots["embeddings"] / "bad-hands.pt").write_bytes(b"\x00" * 8)
    return roots


@pytest.fixture
def client(models):
    with TestClient(create_app(start_worker=False)) as test_client:
        yield test_client


# ---------------------------------------------------------------------------
# listing
# ---------------------------------------------------------------------------
def test_listing_keeps_the_subfolder_in_the_name(client):
    items = client.get("/api/networks/lora").json()["items"]
    assert [item["name"] for item in items] == [
        "plain.safetensors",
        "sub/nested.safetensors",
    ]
    nested = items[1]
    assert nested["stem"] == "nested"
    assert nested["rel"] == "sub"
    assert nested["size"] > 0 and nested["mtime"] > 0


def test_checkpoint_names_are_what_api_models_returns(client, models, monkeypatch):
    """A card's name has to be postable to /api/checkpoint unchanged."""
    from lunar.engine import models as engine_models

    monkeypatch.setattr(engine_models, "folder", lambda kind: models[kind])
    monkeypatch.setattr(engine_models, "folders", lambda kind: [models[kind]])
    try:
        scanned = engine_models.scan("checkpoints", refresh=True)
    finally:
        engine_models._scan_cache.pop("checkpoints", None)

    items = client.get("/api/networks/checkpoints").json()["items"]
    assert [item["name"] for item in items] == scanned == ["base.safetensors"]


@pytest.mark.parametrize(
    "told, expected",
    [
        ("sdxl_base_v1-0", "SDXL"),
        ("ponyDiffusionV6XL_v6.safetensors", "Pony"),
        ("stable-diffusion-v1/lora", "SD 1.5"),
        ("Illustrious", "Illustrious"),
        ("flux1", "Flux"),
        ("something else", ""),
    ],
)
def test_family_names_what_the_tools_wrote(told, expected):
    assert networks.family(told) == expected


def test_base_model_comes_from_the_header_and_the_sidecar(models, tmp_path):
    write_safetensors(models["lora"] / "xl.safetensors", {"ss_base_model_version": "sdxl_base_v1-0"})
    write_safetensors(
        models["lora"] / "pony.safetensors",
        {"ss_base_model_version": "sdxl_base_v1-0", "ss_sd_model_name": "ponyDiffusionV6XL.safetensors"},
    )
    write_safetensors(models["lora"] / "told.safetensors", {"ss_base_model_version": "sd_v1"})
    (models["lora"] / "told.json").write_text(json.dumps({"sd version": "SDXL"}), encoding="utf-8")
    write_safetensors(models["lora"] / "civ.safetensors", {})
    (models["lora"] / "civ.civitai.info").write_text(json.dumps({"baseModel": "Illustrious"}), encoding="utf-8")

    found = {item["stem"]: item["base_model"] for item in networks.listing("lora")}
    assert found["xl"] == "SDXL"
    assert found["pony"] == "Pony"
    assert found["told"] == "SDXL"
    assert found["civ"] == "Illustrious"
    assert found["plain"] == ""
    assert "_sd_version" not in networks.listing("lora")[0]
    assert all(item["base_model"] == "" for item in networks.listing("embeddings"))


def test_a_checkpoint_says_its_family_by_name_or_by_its_tensors(models):
    def checkpoint(name, tensors, metadata=None):
        header = {key: {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]} for key in tensors}
        if metadata is not None:
            header["__metadata__"] = metadata
        raw = json.dumps(header).encode("utf-8")
        (models["checkpoints"] / name).write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x00" * 2)

    checkpoint("ponyDiffusionV6XL.safetensors", ["conditioner.embedders.1.model.x"])
    checkpoint("juggernaut.safetensors", ["conditioner.embedders.1.model.x"])
    checkpoint("dreamshaper8.safetensors", ["cond_stage_model.transformer.text_model.x"])
    checkpoint("fluxy.safetensors", ["double_blocks.0.img_attn.x"])
    checkpoint("spec.safetensors", ["a"], {"modelspec.architecture": "stable-diffusion-xl-v1-base"})
    checkpoint("Illustrious-XL.safetensors", ["a"], {"modelspec.architecture": "stable-diffusion-xl-v1-base"})
    checkpoint("mystery.safetensors", ["model.diffusion_model.x"])

    found = {item["stem"]: item["base_model"] for item in networks.listing("checkpoints")}
    assert found["ponyDiffusionV6XL"] == "Pony"
    assert found["juggernaut"] == "SDXL"
    assert found["dreamshaper8"] == "SD 1.5"
    assert found["fluxy"] == "Flux"
    assert found["spec"] == "SDXL"
    assert found["Illustrious-XL"] == "Illustrious"
    assert found["mystery"] == ""


def test_user_metadata_is_read_from_the_sidecar_json(client):
    nested = client.get("/api/networks/lora").json()["items"][1]
    assert nested["activation_text"] == "magic, sparkle"
    assert nested["preferred_weight"] == 0.75
    assert nested["negative_text"] == "ugly"
    assert nested["description"] == "a nested lora"


def test_missing_metadata_falls_back_to_defaults(client):
    plain = client.get("/api/networks/lora").json()["items"][0]
    assert plain["activation_text"] == ""
    assert plain["negative_text"] == ""
    assert plain["description"] == ""
    # null, not the default multiplier: the card falls back to the UI's own
    # weight box, and cannot do that if the server has already filled it in.
    assert plain["preferred_weight"] is None
    assert plain["preview"] is None


def test_preview_prefers_the_dot_preview_file(client):
    nested = client.get("/api/networks/lora").json()["items"][1]
    assert nested["preview"] == "/api/networks/lora/preview/sub/nested.preview.png"


def test_a_plain_sibling_image_is_used_as_a_preview_too(client):
    item = client.get("/api/networks/checkpoints").json()["items"][0]
    assert item["preview"] == "/api/networks/checkpoints/preview/base.png"


def test_an_unknown_kind_is_a_404(client):
    assert client.get("/api/networks/vae").status_code == 404


# ---------------------------------------------------------------------------
# preview streaming
# ---------------------------------------------------------------------------
def test_preview_is_served_with_a_cache_header(client):
    response = client.get("/api/networks/lora/preview/sub/nested.preview.png")
    assert response.status_code == 200
    assert response.content == PNG
    assert response.headers["cache-control"] == "max-age=3600"
    assert response.headers["content-type"] == "image/png"


@pytest.mark.parametrize(
    "rel",
    [
        # percent-encoded, because httpx normalises a literal ".." away before
        # the request is ever sent -- an attacker would not be so polite.
        "%2e%2e/secret.png",
        "sub/%2e%2e/%2e%2e/secret.png",
        "%2e%2e%2f%2e%2e%2fetc/passwd.png",
    ],
)
def test_traversal_is_refused(client, rel):
    assert client.get(f"/api/networks/lora/preview/{rel}").status_code == 400


@pytest.mark.parametrize(
    "rel",
    ["../secret.png", "sub/../../secret.png", "sub\\..\\..\\secret.png"],
)
def test_resolve_inside_refuses_traversal(models, rel):
    with pytest.raises(networks.NetworkError):
        networks.resolve_inside("lora", rel)


def test_resolve_inside_refuses_absolute_paths(models):
    with pytest.raises(networks.NetworkError):
        networks.resolve_inside("lora", "/etc/passwd")
    with pytest.raises(networks.NetworkError):
        networks.resolve_inside("lora", "C:/Windows/system.ini")


def test_a_non_image_is_not_served_as_a_preview(client):
    assert (
        client.get("/api/networks/lora/preview/plain.safetensors").status_code == 400
    )


def test_a_missing_preview_is_a_404(client):
    assert client.get("/api/networks/lora/preview/nope.png").status_code == 404


# ---------------------------------------------------------------------------
# safetensors metadata
# ---------------------------------------------------------------------------
def test_metadata_header_is_parsed(client):
    body = client.get("/api/networks/lora/plain.safetensors/metadata").json()
    assert body["metadata"] == {"ss_tag": "x"}


def test_metadata_of_a_nested_lora(client):
    body = client.get("/api/networks/lora/sub/nested.safetensors/metadata").json()
    assert body["metadata"] == {}


def test_metadata_reads_only_the_header(tmp_path):
    path = write_safetensors(tmp_path / "big.safetensors", {"a": "b"})
    with path.open("ab") as handle:
        handle.write(b"\xff" * 4096)
    assert networks.safetensors_metadata(path) == {"a": "b"}


def test_a_truncated_file_is_refused(tmp_path):
    path = tmp_path / "short.safetensors"
    path.write_bytes(b"\x00\x00\x00")
    with pytest.raises(networks.NetworkError):
        networks.safetensors_metadata(path)


def test_an_implausible_header_length_is_refused(tmp_path):
    path = tmp_path / "huge.safetensors"
    path.write_bytes(struct.pack("<Q", 2**40) + b"{}")
    with pytest.raises(networks.NetworkError):
        networks.safetensors_metadata(path)


def test_metadata_of_a_missing_lora_is_a_404(client):
    assert client.get("/api/networks/lora/nope.safetensors/metadata").status_code == 404
