import json
import random
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from pydantic import ValidationError as PydanticValidationError

from al_medlit.core.exceptions import ValidationError
from al_medlit.training import runner
from al_medlit.training.contracts import ModelFamily, PanelDescriptor, PanelKind
from al_medlit.training.model_types.evidence_block_sentence_tagger.plugin import (
    EvidenceBlockSentenceTaggerPlugin,
)
from al_medlit.training.model_types.evidence_neural import model as neural_model
from al_medlit.training.model_types.evidence_neural.config import (
    EvidenceBiLSTMConfig,
    EvidenceCNNConfig,
)
from al_medlit.training.model_types.evidence_neural.data import EvidenceTextDocument
from al_medlit.training.model_types.evidence_neural.vocabulary import (
    RESERVED_TOKENS,
    VocabularyPayload,
    build_vocabulary,
)
from al_medlit.training.model_types.evidence_peft import training as peft_training
from al_medlit.training.model_types.evidence_peft.config import (
    EvidenceLoRAConfig,
    ImmutableBaseModelReference,
)
from al_medlit.training.registry import ModelTypeRegistry, model_types
from al_medlit.training.trainers.contracts import TrainingInput
from al_medlit.training.trainers.huggingface_common import execute_torch_training
from al_medlit.training.trainers.huggingface_tasks import HuggingFaceTokenTrainer


def test_builtin_catalog_covers_all_planned_model_families_and_types():
    descriptors = {
        descriptor.model_kind: descriptor
        for descriptor in model_types.list_descriptors()
    }

    assert set(descriptors) == {
        "crf",
        "svm",
        "random_forest",
        "bilstm",
        "cnn",
        "transformer",
        "lora",
        "qlora",
    }
    assert descriptors["crf"].family == ModelFamily.CONVENTIONAL_ML
    assert descriptors["transformer"].family == ModelFamily.DEEP_LEARNING
    assert descriptors["qlora"].family == ModelFamily.LLM_FINETUNE
    assert descriptors["transformer"].implementation_status == "implemented"
    assert descriptors["transformer"].availability.synthetic_available is True
    assert descriptors["transformer"].availability.available is True
    assert all(descriptor.capabilities.resume is False for descriptor in descriptors.values())
    assert descriptors["transformer"].capabilities.supported_devices == (
        "cpu",
        "mps",
        "cuda",
        "ascend",
    )
    serialized = descriptors["transformer"].model_dump(mode="json")
    assert serialized["availability"]["available"] is True
    assert serialized["family"] == "deep_learning"
    assert descriptors["crf"].implementation_status == "implemented"
    assert descriptors["svm"].implementation_status == "implemented"
    assert descriptors["random_forest"].implementation_status == "implemented"


def test_descriptors_expose_only_supported_panel_primitives_and_safe_formats():
    supported = set(PanelKind)
    for descriptor in model_types.list_descriptors():
        assert descriptor.config_schema["type"] == "object"
        assert descriptor.capabilities.artifact_formats
        assert all(panel.kind in supported for panel in descriptor.panels)
        assert not any("pickle" in value for value in descriptor.capabilities.artifact_formats)

    with pytest.raises(PydanticValidationError, match="data keys only"):
        PanelDescriptor(
            key="unsafe",
            label="Unsafe",
            kind=PanelKind.TABLE,
            data_keys=("javascript:alert(1)",),
        )


def test_plugin_registration_replaces_catalog_descriptor_with_matching_contract():
    registry = ModelTypeRegistry()
    registry.register_builtin_descriptors()
    plugin = EvidenceBlockSentenceTaggerPlugin()

    registry.register(plugin)

    assert registry.get(plugin.key) is plugin
    assert registry.get_descriptor(plugin.key).model_kind == "transformer"


def test_registry_rejects_unknown_plugins_and_duplicate_descriptors():
    registry = ModelTypeRegistry()
    registry.register_builtin_descriptors()

    with pytest.raises(ValidationError, match="Unknown model type"):
        registry.get("does_not_exist")
    with pytest.raises(ValidationError, match="already registered"):
        registry.register_descriptor(model_types.get_descriptor("evidence_crf"))


class _RecordedLoss(float):
    def __new__(cls, value, backward_log):
        instance = super().__new__(cls, value)
        instance._backward_log = backward_log
        return instance

    def __truediv__(self, divisor):
        return _RecordedLoss(float(self) / divisor, self._backward_log)

    def backward(self):
        self._backward_log.append(float(self))

    def detach(self):
        return self

    def cpu(self):
        return self

    def to(self, _device):
        return self


def _fake_torch_for_training(backward_log):
    import math

    class _Parameter:
        def __init__(self):
            self.requires_grad = True
            self.data = self

        def numel(self):
            return 1

        def float(self):
            return self

    class _Optimizer:
        def __init__(self, params, **_kwargs):
            self.param_groups = [{"lr": 1e-3}]

        def zero_grad(self, **_kwargs):
            pass

        def step(self):
            pass

    class _LambdaLR:
        def __init__(self, optimizer, lr_lambda):
            self.optimizer = optimizer
            self.lr_lambda = lr_lambda
            self.step_count = 0
            self.optimizer.param_groups[0]["lr"] = 1e-3 * lr_lambda(0)

        def step(self):
            self.step_count += 1
            self.optimizer.param_groups[0]["lr"] = 1e-3 * self.lr_lambda(self.step_count)

    return SimpleNamespace(
        __version__="2.5.0-mock",
        long="long",
        float16="fp16",
        bfloat16="bf16",
        float32="fp32",
        no_grad=nullcontext,
        device=lambda kind: SimpleNamespace(type=kind),
        manual_seed=lambda _seed: None,
        use_deterministic_algorithms=lambda *_args, **_kwargs: None,
        cuda=SimpleNamespace(
            is_available=lambda: False,
            manual_seed_all=lambda _seed: None,
        ),
        backends=SimpleNamespace(),
        Generator=lambda: SimpleNamespace(manual_seed=lambda _seed: None),
        tensor=lambda value, **_kwargs: value,
        isfinite=lambda value: math.isfinite(float(value)),
        optim=SimpleNamespace(
            AdamW=_Optimizer,
            lr_scheduler=SimpleNamespace(LambdaLR=_LambdaLR),
        ),
        nn=SimpleNamespace(
            utils=SimpleNamespace(clip_grad_norm_=lambda *_args, **_kwargs: None)
        ),
        _param_factory=_Parameter,
        _backward_log=backward_log,
    )


def test_validation_labels_do_not_leak_into_discovered_label_vocabulary(monkeypatch):
    from al_medlit.training import run_execution
    from al_medlit.workflow import models as workflow_models

    items = [
        SimpleNamespace(stable_key="train-1", payload={"text": "a"}),
        SimpleNamespace(stable_key="train-2", payload={"text": "b"}),
        SimpleNamespace(stable_key="val-1", payload={"text": "c"}),
    ]

    class _FakeQuery:
        def filter(self, *_args):
            return self

        def order_by(self, *_args):
            return self

        def all(self):
            return items

    fake_db = SimpleNamespace(
        query=lambda model: (
            _FakeQuery() if model is workflow_models.DatasetItem else None
        )
    )
    monkeypatch.setattr(
        run_execution.workflow_service,
        "compose_training_dataset_labels",
        lambda *_args: SimpleNamespace(
            labels={
                "train-1": {"label": "negative"},
                "train-2": {"label": "positive"},
                "val-1": {"label": "leaked_validation_label"},
            }
        ),
    )
    monkeypatch.setattr(
        run_execution,
        "validate_source_split_assignments",
        lambda *_args, **_kwargs: None,
    )
    pinned = SimpleNamespace(
        run=SimpleNamespace(project_id=1),
        training_dataset=SimpleNamespace(id=1, content_hash="td-hash"),
        dataset=SimpleNamespace(id=1),
        split_map=SimpleNamespace(
            assignments={"train-1": "train", "train-2": "train", "val-1": "validation"},
            protected_splits=["test"],
            pool_policy={},
            content_hash="sm-hash",
        ),
        task=SimpleNamespace(
            id=1,
            task_kind="classification",
            input_schema={},
            output_schema={},
            label_rules={},
        ),
    )
    result = run_execution._training_input(
        fake_db,
        pinned,
        {"target_field": "label"},
        base_model=None,
    )
    assert result.label_vocabulary == ("negative", "positive")
    assert "leaked_validation_label" not in result.label_vocabulary


def test_runner_trailing_partial_gradient_accumulation_scales_by_group_size(tmp_path, monkeypatch):
    from al_medlit.training.model_types.evidence_block_sentence_tagger import (
        dataset as tagger_dataset,
    )
    from al_medlit.training.model_types.evidence_block_sentence_tagger import (
        model as tagger_model,
    )

    backward_losses: list[float] = []
    fake_torch = _fake_torch_for_training(backward_losses)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _Model:
        def parameters(self):
            return [fake_torch._param_factory()]

        def to(self, _device):
            return self

        def train(self):
            pass

        def __call__(self, **_kwargs):
            return {"loss": _RecordedLoss(1.0, backward_losses)}

    class _Tokenizer:
        pad_token_id = 0

        def encode(self, text, **_kwargs):
            return [10] * max(1, len(text.split()))

        def convert_tokens_to_ids(self, token):
            return 3 if token == "[TARGET]" else 4

    bundle = SimpleNamespace(
        model=_Model(),
        tokenizer=_Tokenizer(),
        save_pretrained=lambda dest: dest.mkdir(parents=True, exist_ok=True),
    )
    monkeypatch.setattr(tagger_model, "build_sentence_tagger", lambda _cfg: bundle)
    monkeypatch.setattr(tagger_dataset, "balanced_class_weights", lambda _seqs: (1.0, 1.0, 1.0))
    monkeypatch.setattr(
        runner,
        "_rewindow_transformer_rows",
        lambda rows, _tok, _cfg: rows,
    )
    monkeypatch.setattr(
        runner,
        "_evaluate_checkpoint_splits",
        lambda *_args, **_kwargs: {
            "validation": {
                "metrics": {
                    "macro_block_iou_f1_0_50": 0.5,
                    "macro_exact_block_f1": 0.4,
                }
            }
        },
    )
    monkeypatch.setattr(
        tagger_dataset,
        "encode_sentence_markers",
        lambda *_args, **_kwargs: SimpleNamespace(
            input_ids=(1, 2),
            attention_mask=(1, 1),
            sentence_marker_positions=(1,),
        ),
    )

    dataset = tmp_path / "dataset.jsonl"
    rows = [
        {
            "schema_version": "training-windows-v1",
            "document_id": f"doc-{i}",
            "split": "train",
            "target": {"id": 1, "text": "t"},
            "sentences": [{"ordinal": 0, "text": f"sent {i}", "label": "B"}],
        }
        for i in range(3)
    ]
    dataset.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    runner._train_real_checkpoint(
        checkpoint,
        dataset_path=dataset,
        target_version_id=1,
        raw_config={
            "base_model_asset_id": 1,
            "epochs": 1,
            "batch_size": 1,
            "gradient_accumulation_steps": 2,
            "device": "cpu",
        },
    )
    assert backward_losses == [0.5, 0.5, 1.0]


def test_neural_trailing_partial_gradient_accumulation_scales_by_group_size(monkeypatch):
    backward_losses: list[float] = []
    fake_torch = _fake_torch_for_training(backward_losses)

    class _Model:
        def parameters(self):
            return [fake_torch._param_factory()]

        def state_dict(self):
            detached = SimpleNamespace(
                to=lambda _d: SimpleNamespace(clone=lambda: 1)
            )
            return {"w": SimpleNamespace(detach=lambda: detached)}

        def load_state_dict(self, *_args, **_kwargs):
            pass

        def to(self, _device):
            return self

        def train(self):
            pass

        def eval(self):
            pass

        def __call__(self, **_kwargs):
            return {"loss": _RecordedLoss(1.0, backward_losses)}

    config = EvidenceBiLSTMConfig(
        epochs=1,
        batch_size=1,
        gradient_accumulation_steps=2,
        device="cpu",
        max_vocabulary_size=32,
        max_tokens_per_sentence=16,
    )
    docs = tuple(
        EvidenceTextDocument(
            document_id=f"d-{i}",
            target_id=1,
            target_text="target",
            sentences=(f"Sentence {i}.",),
            labels=("B",),
        )
        for i in range(3)
    )
    bundle = SimpleNamespace(
        model=_Model(),
        vocabulary=build_vocabulary(docs, config),
        config=config,
    )
    monkeypatch.setattr(neural_model, "_import_torch", lambda: fake_torch)
    monkeypatch.setattr(neural_model, "build_neural_bundle", lambda _c, _v: bundle)
    monkeypatch.setattr(
        neural_model,
        "require_neural_device",
        lambda _d: SimpleNamespace(torch_device="cpu", resolved_device="cpu"),
    )
    monkeypatch.setattr(neural_model, "_collate", lambda *_args, **_kwargs: {})

    neural_model.fit_neural_model(config, docs)
    assert backward_losses == [0.5, 0.5, 1.0]


def test_peft_trailing_partial_gradient_accumulation_scales_by_group_size(tmp_path, monkeypatch):
    backward_losses: list[float] = []
    fake_torch = _fake_torch_for_training(backward_losses)
    monkeypatch.setitem(
        sys.modules,
        "peft",
        SimpleNamespace(
            get_peft_model_state_dict=lambda _m: {
                "adapter": SimpleNamespace(
                    detach=lambda: SimpleNamespace(
                        to=lambda _d: SimpleNamespace(clone=lambda: 1)
                    )
                )
            },
            set_peft_model_state_dict=lambda _m, _s: None,
        ),
    )

    param = fake_torch._param_factory()

    class _Model:
        def parameters(self):
            return [param]

        def to(self, _device):
            return self

        def train(self):
            pass

        def eval(self):
            pass

        def __call__(self, **_kwargs):
            return SimpleNamespace(loss=_RecordedLoss(1.0, backward_losses))

    config = EvidenceLoRAConfig(
        base_model_asset_id=7,
        epochs=1,
        batch_size=1,
        gradient_accumulation_steps=2,
        device="cuda",
    )
    examples = tuple(
        peft_training.PeftEvidenceExample(
            document_id=f"d-{i}",
            target_id="1",
            target_text="target",
            sentence_ordinals=(0,),
            sentences=(f"Sentence {i}.",),
            gold_labels=("B",),
            prompt="prompt",
        )
        for i in range(3)
    )
    monkeypatch.setattr(
        peft_training,
        "require_peft_preflight",
        lambda _c: SimpleNamespace(requested_device="cuda"),
    )
    monkeypatch.setattr(
        peft_training,
        "_load_base_model",
        lambda _c, _r: (fake_torch, SimpleNamespace(eos_token_id=2), object(), "cuda"),
    )
    monkeypatch.setattr(peft_training, "_seed_everything", lambda *_args: None)
    monkeypatch.setattr(
        peft_training,
        "create_peft_adapter",
        lambda *_args: SimpleNamespace(model=_Model()),
    )
    monkeypatch.setattr(peft_training, "prepare_peft_examples", lambda *_args: examples)
    monkeypatch.setattr(
        peft_training,
        "_encode_supervised_example",
        lambda *_args: {"input_ids": [1, 2], "labels": [-100, 2]},
    )
    monkeypatch.setattr(
        peft_training,
        "_collate_supervised",
        lambda *_args, **_kwargs: ({}, 3),
    )

    def fake_eval(_bundle, _tok, _ex, *, split, **_kwargs):
        return (
            {
                "metrics": {
                    "macro_block_iou_f1_0_50": 0.5,
                    "macro_exact_block_f1": 0.5,
                }
            },
            1.0,
        )

    monkeypatch.setattr(peft_training, "evaluate_peft_examples", fake_eval)

    peft_training.train_peft_adapter(
        config,
        base_model_root=tmp_path,
        base_reference=ImmutableBaseModelReference(
            asset_id=7,
            package_id=13,
            manifest_digest="a" * 64,
            exact_revision="0123456789abcdef",
        ),
        training_rows=(),
        validation_rows=(),
        test_rows=(),
        training_dataset_hash="train",
        validation_dataset_hash="val",
    )
    assert backward_losses == [0.5, 0.5, 1.0]


def test_neural_model_guards_non_finite_loss_and_step0_warmup(monkeypatch):
    assert neural_model._linear_schedule(0, total_steps=4, warmup_steps=2) == pytest.approx(0.5)
    assert neural_model._linear_schedule(1, total_steps=4, warmup_steps=2) == pytest.approx(1.0)
    assert neural_model._linear_schedule(0, total_steps=0, warmup_steps=0) == pytest.approx(0.0)

    backward_losses: list[float] = []
    fake_torch = _fake_torch_for_training(backward_losses)
    config = EvidenceBiLSTMConfig(
        epochs=1,
        batch_size=1,
        device="cpu",
        max_vocabulary_size=32,
        max_tokens_per_sentence=16,
    )
    docs = (
        EvidenceTextDocument(
            document_id="d-0",
            target_id=1,
            target_text="target",
            sentences=("Sentence.",),
            labels=("B",),
        ),
    )

    def _make_train_bad_bundle(value):
        class _TrainBadModel:
            def parameters(self):
                return [fake_torch._param_factory()]

            def to(self, _device):
                return self

            def train(self):
                pass

            def __call__(self, **_kwargs):
                return {"loss": _RecordedLoss(value, backward_losses)}

        return SimpleNamespace(
            model=_TrainBadModel(),
            vocabulary=build_vocabulary(docs, config),
            config=config,
        )

    def _make_val_bad_bundle(value):
        class _ValBadModel:
            def __init__(self):
                self.training = True

            def parameters(self):
                return [fake_torch._param_factory()]

            def to(self, _device):
                return self

            def train(self):
                self.training = True

            def eval(self):
                self.training = False

            def __call__(self, **_kwargs):
                loss_val = 0.5 if self.training else value
                return {"loss": _RecordedLoss(loss_val, backward_losses)}

        return SimpleNamespace(
            model=_ValBadModel(),
            vocabulary=build_vocabulary(docs, config),
            config=config,
        )

    for bad_value in (float("nan"), float("inf")):
        backward_losses.clear()
        train_bundle = _make_train_bad_bundle(bad_value)
        monkeypatch.setattr(neural_model, "_import_torch", lambda: fake_torch)
        monkeypatch.setattr(
            neural_model,
            "build_neural_bundle",
            lambda _c, _v, chosen=train_bundle: chosen,
        )
        monkeypatch.setattr(
            neural_model,
            "require_neural_device",
            lambda _d: SimpleNamespace(torch_device="cpu", resolved_device="cpu"),
        )
        monkeypatch.setattr(neural_model, "_collate", lambda *_args, **_kwargs: {})

        with pytest.raises(RuntimeError, match="non-finite loss"):
            neural_model.fit_neural_model(config, docs)
        assert backward_losses == []

        val_bundle = _make_val_bad_bundle(bad_value)
        monkeypatch.setattr(
            neural_model,
            "build_neural_bundle",
            lambda _c, _v, chosen=val_bundle: chosen,
        )
        with pytest.raises(RuntimeError, match="non-finite loss"):
            neural_model.fit_neural_model(config, docs, validation_documents=docs)


def test_cpu_fp16_validation_skips_autocast():
    autocast_calls = []

    class _Loader:
        def __init__(self, dataset, **_kwargs):
            self.rows = [dataset[i] for i in range(len(dataset))]

        def __len__(self):
            return len(self.rows)

        def __iter__(self):
            return iter(self.rows)

    class _Optimizer:
        def __init__(self, *args, **kwargs):
            pass

        def step(self):
            pass

        def zero_grad(self, **_kwargs):
            pass

    class _Model:
        def to(self, _device):
            pass

        def parameters(self):
            return iter([SimpleNamespace(requires_grad=True)])

        def train(self):
            pass

        def eval(self):
            pass

        def __call__(self, **_batch):
            return SimpleNamespace(loss=_RecordedLoss(0.5, []))

    def bad_cpu_fp16_autocast(**kwargs):
        autocast_calls.append(kwargs)
        if kwargs.get("device_type") == "cpu" and kwargs.get("dtype") == "fp16":
            raise RuntimeError("CPU autocast only supports bfloat16")
        return nullcontext()

    fake_torch = SimpleNamespace(
        manual_seed=lambda _seed: None,
        cuda=SimpleNamespace(is_available=lambda: False, manual_seed_all=lambda _seed: None),
        backends=SimpleNamespace(),
        device=lambda kind: SimpleNamespace(type=kind),
        Generator=lambda: SimpleNamespace(manual_seed=lambda _seed: None),
        utils=SimpleNamespace(data=SimpleNamespace(DataLoader=_Loader)),
        optim=SimpleNamespace(AdamW=_Optimizer),
        float16="fp16",
        bfloat16="bf16",
        no_grad=nullcontext,
        autocast=bad_cpu_fp16_autocast,
        amp=SimpleNamespace(GradScaler=lambda *_args, **_kwargs: None),
    )
    metrics = execute_torch_training(
        torch=fake_torch,
        model=_Model(),
        train_rows=[{}],
        validation_rows=[{}],
        collator=lambda rows: rows,
        config={
            "batch_size": 1,
            "learning_rate": 0.01,
            "epochs": 1,
            "gradient_accumulation_steps": 1,
            "mixed_precision": "fp16",
        },
        seed=42,
    )
    assert autocast_calls == []
    assert metrics["validation_loss"] == pytest.approx(0.5)


@pytest.mark.parametrize("model_type", ["roberta", "gpt2", "bert"])
@pytest.mark.parametrize("with_disk_config", [True, False])
def test_token_trainer_sets_add_prefix_space_for_roberta_and_gpt2(
    tmp_path, monkeypatch, model_type, with_disk_config
):
    from al_medlit.training.trainers import huggingface_tasks

    base_dir = tmp_path / "base"
    base_dir.mkdir()
    if with_disk_config:
        (base_dir / "config.json").write_text(
            json.dumps({"model_type": model_type}),
            encoding="utf-8",
        )

    tokenizer_calls: list[dict] = []

    class _Encoding(dict):
        def word_ids(self):
            return [0, 1]

    class _FakeTokenizer:
        def __init__(self, add_prefix_space):
            self.add_prefix_space = add_prefix_space
            self.pad_token_id = 0

        def __call__(self, tokens, *, is_split_into_words=False, **_kwargs):
            if (
                model_type in {"roberta", "gpt2"}
                and is_split_into_words
                and not self.add_prefix_space
            ):
                raise AssertionError(
                    "You need to instantiate tokenizer with add_prefix_space=True"
                )
            return _Encoding(input_ids=[10, 11], attention_mask=[1, 1])

        def save_pretrained(self, _path):
            pass

    class _BertTokenizer:
        pad_token_id = 0

        def __call__(self, *_args, **_kwargs):
            return _Encoding(input_ids=[10, 11], attention_mask=[1, 1])

        def save_pretrained(self, _path):
            pass

    def fake_from_pretrained(_path, **kwargs):
        tokenizer_calls.append(kwargs)
        if model_type in {"roberta", "gpt2"}:
            return _FakeTokenizer(bool(kwargs.get("add_prefix_space", False)))
        return _BertTokenizer()

    monkeypatch.setattr(
        huggingface_tasks,
        "execute_torch_training",
        lambda **_kwargs: {"train_loss": 0.1},
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            set_seed=random.seed,
            AutoTokenizer=SimpleNamespace(from_pretrained=fake_from_pretrained),
            AutoConfig=SimpleNamespace(
                from_pretrained=lambda *_a, **_k: SimpleNamespace(model_type=model_type)
            ),
            AutoModelForTokenClassification=SimpleNamespace(
                from_pretrained=lambda *_a, **_k: SimpleNamespace(
                    save_pretrained=lambda *_sa, **_sk: None
                )
            ),
            DataCollatorForTokenClassification=lambda **_k: None,
        ),
    )

    trainer = HuggingFaceTokenTrainer()
    training_input = TrainingInput(
        rows=({"tokens": ["Aspirin", "helps"], "tags": ["B-DRUG", "O"]},),
        validation_rows=({"tokens": ["Aspirin", "works"], "tags": ["B-DRUG", "O"]},),
        dataset_fingerprint="ds",
        split_fingerprint="sp",
        task_kind="token_labeling",
        base_model_fingerprint="base-fp",
    )
    plan = trainer.plan(
        recipe_key="transformer_token_classification",
        config={
            "base_model_asset_id": 1,
            "input_field": "tokens",
            "target_field": "tags",
        },
        training_input=training_input,
        seed=42,
    )
    dest = tmp_path / "out"
    dest.mkdir()
    metrics = trainer._execute(
        plan=plan,
        training_input=training_input,
        base_model_path=base_dir,
        destination=dest,
        seed=42,
    )
    assert metrics == {"train_loss": 0.1}
    if model_type in {"roberta", "gpt2"}:
        assert any(call.get("add_prefix_space") is True for call in tokenizer_calls)
    else:
        assert all("add_prefix_space" not in call for call in tokenizer_calls)


@pytest.mark.parametrize(
    "unsafe_pattern",
    [
        "",
        r"(\w+)+",
        r"([a-z]+)*",
        r"(a|aa)+",
        r"(a?a?)+",
        r"(a{1,5}){2,}",
        r"(a+)+?",
        r"(a)\1+",
        r"(?=(a+)+)\w+",
        r"\w*\w*!",
        r"\w*\w*\w*\w*\w*!",
        r"a+a+a+a+a+a+b",
        r"(?:\w*)(?:\w*)(?:\w*)(?:\w*)!",
        r"\w*b?\w*!",
        r".*a.*a.*a.*a.*b",
        r".*a.*b",
        r"a+1b+2c+3d+",
        r"(?:\w+|)\w+",
        r"\w*(?=a)\w*",
        "a" * 300,
    ],
)
def test_neural_configs_and_vocabulary_reject_nested_quantifier_patterns(unsafe_pattern):
    with pytest.raises(PydanticValidationError):
        EvidenceBiLSTMConfig(tokenizer_pattern=unsafe_pattern)
    with pytest.raises(PydanticValidationError):
        EvidenceCNNConfig(tokenizer_pattern=unsafe_pattern)
    with pytest.raises(PydanticValidationError):
        VocabularyPayload(
            tokens=RESERVED_TOKENS,
            tokenizer_pattern=unsafe_pattern,
            lowercase=True,
            unicode_normalization="NFKC",
            target_conditioning=True,
        )


@pytest.mark.parametrize(
    "safe_pattern",
    [
        r"(?u)\b\w\w+\b",
        r"(?u)\b\w+\b",
        r"[A-Za-z0-9_-]+",
        r"\b(?:\w+-\w+|\w+)\b",
        r"[A-Za-z]+(?:'[A-Za-z]+)?",
        r"\d+-\d+-\d+",
    ],
)
def test_neural_configs_and_vocabulary_accept_safe_token_patterns(safe_pattern):
    assert EvidenceBiLSTMConfig(tokenizer_pattern=safe_pattern).tokenizer_pattern == safe_pattern
    assert EvidenceCNNConfig(tokenizer_pattern=safe_pattern).tokenizer_pattern == safe_pattern
    payload = VocabularyPayload(
        tokens=RESERVED_TOKENS,
        tokenizer_pattern=safe_pattern,
        lowercase=True,
        unicode_normalization="NFKC",
        target_conditioning=True,
    )
    assert payload.tokenizer_pattern == safe_pattern
