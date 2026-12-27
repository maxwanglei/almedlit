from celery import Celery
from celery.signals import worker_init, worker_process_init
from kombu import Queue

from al_medlit.core.config import settings

app = Celery("al_medlit")
app.conf.update(
    broker_connection_retry_on_startup=True,
    broker_transport_options={
        "visibility_timeout": settings.training_max_runtime_seconds + 3600,
    },
    broker_url=settings.celery_broker_url,
    enable_utc=True,
    task_always_eager=settings.celery_task_always_eager,
    task_create_missing_queues=True,
    task_default_queue="control",
    worker_prefetch_multiplier=1,
    task_queues=tuple(
        Queue(name)
        for name in (
            "control",
            "classical-cpu",
            "torch-cpu",
            "transformer-cpu",
            "peft-accelerator",
            "qlora-cuda",
        )
    ),
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    imports=("al_medlit.training.tasks",),
    beat_schedule={
        "cleanup-completed-remote-inference-jobs": {
            "task": "al_medlit.inference.cleanup_remote_jobs",
            "schedule": 24 * 60 * 60.0,
            "options": {"queue": "control"},
        },
        "reconcile-training-runs": {
            "task": "al_medlit.training.reconcile_training_runs",
            "schedule": 60.0,
            "options": {"queue": "control"},
        },
        "reconcile-feedback-scoring": {
            "task": "al_medlit.workflow.reconcile_feedback_scoring",
            "schedule": 60.0,
            "options": {"queue": "control"},
        },
        "garbage-collect-unreferenced-model-blobs": {
            "task": "al_medlit.model_artifacts.garbage_collect",
            "schedule": 6 * 60 * 60.0,
            "options": {"queue": "control"},
        },
        "expire-abandoned-artifact-reservations": {
            "task": "al_medlit.model_artifacts.expire_reservations",
            "schedule": 60 * 60.0,
            "options": {"queue": "control"},
        },
        "reclaim-orphaned-storage-objects": {
            "task": "al_medlit.storage.reclaim_orphaned_objects",
            "schedule": 15 * 60.0,
            "options": {"queue": "control"},
        },
    },
)

celery_app = app


@app.task(name="al_medlit.tasks.ping")
def ping() -> str:
    return "pong"


def _load_acquisition_plugins_on_worker_start(**_kwargs: object) -> None:
    from al_medlit.workflow.acquisition import load_external_acquisition_plugins

    load_external_acquisition_plugins()


worker_init.connect(
    _load_acquisition_plugins_on_worker_start,
    dispatch_uid="al_medlit.load_external_acquisition_plugins",
)
worker_process_init.connect(
    _load_acquisition_plugins_on_worker_start,
    dispatch_uid="al_medlit.load_external_acquisition_plugins",
)
