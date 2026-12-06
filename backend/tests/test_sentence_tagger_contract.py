import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from al_medlit.training.model_types.evidence_block_sentence_tagger.config import (
    EvidenceBlockSentenceTaggerConfig,
)
from al_medlit.training.model_types.evidence_block_sentence_tagger.dataset import (
    IGNORE_INDEX,
    balanced_class_weights,
    encode_labels,
    encode_sentence_markers,
)
from al_medlit.training.model_types.evidence_block_sentence_tagger.plugin import (
    EvidenceBlockSentenceTaggerPlugin,
)


class FakeTokenizer:
    cls_token_id = 1
    sep_token_id = 2

    def encode(self, text, *, add_special_tokens=False):
        assert add_special_tokens is False
        return list(range(10, 10 + len(text.split())))

    def convert_tokens_to_ids(self, token):
        return {"[TARGET]": 3, "[SENT]": 4}[token]


def test_model_config_requires_a_pinned_remote_revision():
    with pytest.raises(ValidationError, match="immutable revision"):
        EvidenceBlockSentenceTaggerConfig(model_id="encoder", max_length=512)

    config = EvidenceBlockSentenceTaggerConfig(
        model_id="allenai/longformer-base-4096",
        revision="0123456789abcdef",
        max_length=4096,
        encoder_max_length=4096,
    )
    assert config.local_files_only is True


def test_model_config_rejects_context_beyond_encoder_capacity():
    with pytest.raises(ValidationError, match="encoder capacity"):
        EvidenceBlockSentenceTaggerConfig(
            base_model_asset_id=1,
            max_length=1024,
            encoder_max_length=512,
        )


def test_model_config_rejects_offline_bypass_and_external_local_model_path():
    plugin = EvidenceBlockSentenceTaggerPlugin()

    with pytest.raises(ValidationError):
        EvidenceBlockSentenceTaggerConfig(
            base_model_asset_id=1,
            local_files_only=False,
        )

    with pytest.raises(ValidationError):
        plugin.validate_config(
            {
                "base_model_asset_id": 1,
                "local_files_only": False,
            }
        )

    with pytest.raises(ValidationError):
        EvidenceBlockSentenceTaggerConfig(local_model_path="/models/tiny")

    with pytest.raises(ValidationError):
        EvidenceBlockSentenceTaggerConfig(
            base_model_asset_id=1,
            local_model_path="/models/tiny",
        )

    with pytest.raises(ValidationError):
        plugin.validate_config(
            {
                "base_model_asset_id": 1,
                "local_model_path": "/models/tiny",
            }
        )


def _fake_ml_modules(monkeypatch, *, save_calls, model_calls, tokenizer_calls):
    class FakeModule:
        def __init__(self) -> None:
            pass

    class FakeLinear:
        def __init__(self, in_features, out_features) -> None:
            self.in_features = in_features
            self.out_features = out_features
            self.loaded_state = None

        def state_dict(self):
            return {"weight": "tensor"}

        def load_state_dict(self, state):
            self.loaded_state = state

    fake_torch = SimpleNamespace(
        nn=SimpleNamespace(Module=FakeModule, Linear=FakeLinear),
    )

    class FakeEncoder:
        config = SimpleNamespace(max_position_embeddings=512, hidden_size=16)

        def resize_token_embeddings(self, size):
            self.vocab_size = size

        def save_pretrained(self, destination, **kwargs):
            save_calls.append((Path(destination), kwargs))
            Path(destination).mkdir(parents=True, exist_ok=True)
            (Path(destination) / "config.json").write_text("{}", encoding="utf-8")

    class FakeHFTokenizer:
        def add_special_tokens(self, _tokens):
            return 2

        def __len__(self):
            return 32

        def save_pretrained(self, destination):
            Path(destination).mkdir(parents=True, exist_ok=True)
            (Path(destination) / "tokenizer.json").write_text("{}", encoding="utf-8")

    def fake_tokenizer_from_pretrained(source, **kwargs):
        tokenizer_calls.append((source, kwargs))
        return FakeHFTokenizer()

    def fake_model_from_pretrained(source, **kwargs):
        model_calls.append((source, kwargs))
        return FakeEncoder()

    fake_transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=fake_tokenizer_from_pretrained),
        AutoModel=SimpleNamespace(from_pretrained=fake_model_from_pretrained),
    )
    fake_safetensors_torch = SimpleNamespace(
        save_file=lambda state, path: Path(path).write_bytes(b"safetensors"),
        load_file=lambda path, device="cpu": {"weight": "loaded"},
    )
    fake_safetensors = SimpleNamespace(torch=fake_safetensors_torch)

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "safetensors", fake_safetensors)
    monkeypatch.setitem(sys.modules, "safetensors.torch", fake_safetensors_torch)


def test_sentence_tagger_enforces_safetensors_and_offline_mode(monkeypatch, tmp_path):
    from al_medlit.training.model_types.evidence_block_sentence_tagger.model import (
        build_sentence_tagger,
        load_sentence_tagger,
    )

    save_calls = []
    model_calls = []
    tokenizer_calls = []
    _fake_ml_modules(
        monkeypatch,
        save_calls=save_calls,
        model_calls=model_calls,
        tokenizer_calls=tokenizer_calls,
    )

    staged_dir = tmp_path / "staged-base"
    staged_dir.mkdir()
    config = EvidenceBlockSentenceTaggerConfig(
        base_model_asset_id=7,
        max_length=256,
        window_overlap_tokens=64,
    ).model_copy(update={"local_model_path": str(staged_dir)})

    bundle = build_sentence_tagger(config)
    assert tokenizer_calls == [
        (str(staged_dir), {"trust_remote_code": False, "local_files_only": True})
    ]
    assert model_calls == [
        (
            str(staged_dir),
            {
                "trust_remote_code": False,
                "local_files_only": True,
                "use_safetensors": True,
            },
        )
    ]

    checkpoint_dir = tmp_path / "checkpoint"
    bundle.save_pretrained(checkpoint_dir)
    assert save_calls == [
        (checkpoint_dir / "encoder", {"safe_serialization": True}),
    ]
    persisted = json.loads((checkpoint_dir / "al-medlit-model.json").read_text(encoding="utf-8"))
    assert persisted["local_model_path"] is None
    assert persisted["base_model_asset_id"] == 7
    assert persisted["local_files_only"] is True

    model_calls.clear()
    tokenizer_calls.clear()
    loaded = load_sentence_tagger(checkpoint_dir)
    assert tokenizer_calls == [
        (checkpoint_dir, {"trust_remote_code": False, "local_files_only": True})
    ]
    assert model_calls == [
        (
            checkpoint_dir / "encoder",
            {
                "trust_remote_code": False,
                "local_files_only": True,
                "use_safetensors": True,
            },
        )
    ]
    assert loaded.config.local_files_only is True

    with pytest.raises(ValueError, match="local_files_only=True"):
        build_sentence_tagger(config.model_copy(update={"local_files_only": False}))


def test_runner_sentence_tagger_validates_external_config_before_staging_path(
    monkeypatch, tmp_path
):
    from al_medlit.training import runner
    from al_medlit.training.model_types.evidence_block_sentence_tagger import model as tagger_model

    save_calls = []
    model_calls = []
    tokenizer_calls = []
    _fake_ml_modules(
        monkeypatch,
        save_calls=save_calls,
        model_calls=model_calls,
        tokenizer_calls=tokenizer_calls,
    )

    dataset = tmp_path / "training.jsonl"
    dataset.write_text("", encoding="utf-8")
    base_zip = tmp_path / "base.zip"
    with zipfile.ZipFile(base_zip, "w") as archive:
        archive.writestr("model/config.json", "{}")

    with pytest.raises(runner.RunnerError, match="local_model_path"):
        runner._train_real_checkpoint(
            tmp_path / "ckpt-bad-path",
            dataset_path=dataset,
            target_version_id=None,
            raw_config={
                "base_model_asset_id": 7,
                "max_length": 256,
                "window_overlap_tokens": 64,
                "local_model_path": "/etc/passwd",
            },
            staged_model_archive=base_zip,
        )

    with pytest.raises(runner.RunnerError, match="local_files_only"):
        runner._train_real_checkpoint(
            tmp_path / "ckpt-bad-offline",
            dataset_path=dataset,
            target_version_id=None,
            raw_config={
                "base_model_asset_id": 7,
                "max_length": 256,
                "window_overlap_tokens": 64,
                "local_files_only": False,
            },
            staged_model_archive=base_zip,
        )

    captured = {}

    class StopAfterBuild(RuntimeError):
        pass

    def fake_build(config):
        captured["config"] = config
        raise StopAfterBuild("stop")

    monkeypatch.setattr(tagger_model, "build_sentence_tagger", fake_build)
    with pytest.raises(StopAfterBuild):
        runner._train_real_checkpoint(
            tmp_path / "ckpt-ok",
            dataset_path=dataset,
            target_version_id=None,
            raw_config={
                "base_model_asset_id": 7,
                "max_length": 256,
                "window_overlap_tokens": 64,
            },
            staged_model_archive=base_zip,
        )
    assert captured["config"].base_model_asset_id == 7
    assert captured["config"].local_files_only is True
    assert (
        Path(captured["config"].local_model_path)
        == tmp_path / "staged base model-extracted" / "model"
    )


@pytest.mark.parametrize(
    "member_name",
    [
        "checkpoint/pytorch_model.bin",
        "checkpoint/weights.pt",
        "checkpoint/weights.pth",
        "checkpoint/model.pkl",
        "checkpoint/model.pickle",
        "checkpoint/model.ckpt",
        "checkpoint/WEIGHTS.BIN",
    ],
)
def test_legacy_zip_extractors_reject_pickle_bearing_members_before_load(
    tmp_path, member_name
):
    from al_medlit.core.archive import ArchiveExtractionError, extract_zip_bounded
    from al_medlit.core.exceptions import ConflictError
    from al_medlit.inference.execution import _extract_checkpoint
    from al_medlit.training.runner import RunnerError, _extract_zip

    archive_path = tmp_path / "legacy.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("checkpoint/config.json", "{}")
        archive.writestr(member_name, b"pickle-payload")

    bounded_dest = tmp_path / "bounded"
    with pytest.raises(ArchiveExtractionError, match="forbidden"):
        extract_zip_bounded(archive_path, bounded_dest)
    assert not any(bounded_dest.rglob("*"))

    local_dest = tmp_path / "local"
    with pytest.raises(ConflictError, match="Unsafe checkpoint archive"):
        _extract_checkpoint(archive_path, local_dest)
    assert not any(local_dest.rglob("*"))

    remote_dest = tmp_path / "remote"
    with pytest.raises(RunnerError, match="Unsafe checkpoint archive"):
        _extract_zip(archive_path, remote_dest)
    assert not any(remote_dest.rglob("*"))


def test_marker_encoding_preserves_sentence_to_marker_map_without_truncation():
    encoded = encode_sentence_markers(
        FakeTokenizer(),
        target_text="target words",
        sentences=["first sentence", "second"],
        max_length=20,
    )
    assert encoded.input_ids[encoded.sentence_marker_positions[0]] == 4
    assert encoded.input_ids[encoded.sentence_marker_positions[1]] == 4
    assert len(encoded.attention_mask) == len(encoded.input_ids)

    with pytest.raises(ValueError, match="never silently truncated"):
        encode_sentence_markers(
            FakeTokenizer(),
            target_text="target",
            sentences=["too many tokens in this sentence"],
            max_length=4,
        )


def test_ignore_labels_and_balanced_weights():
    assert encode_labels(["O", "B", "I", "IGNORE"]) == (0, 1, 2, IGNORE_INDEX)
    weights = balanced_class_weights([[0, 0, 1, 2, IGNORE_INDEX]])
    assert weights[0] < weights[1]
    assert weights[1] == weights[2]
