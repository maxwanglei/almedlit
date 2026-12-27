"""Removing or demoting a member stops the access and work they left behind."""

import pytest
from test_administration import _headers, _make_user
from test_inference_candidate_queries import _inference_scope
from test_training_run_execution import MemoryObjectStorage, _training_run_fixture

from al_medlit.administration.models import AdminAuditEvent
from al_medlit.core.exceptions import ConflictError, NotFoundError
from al_medlit.inference.models import InferenceRun
from al_medlit.model_artifacts.models import ArtifactStorageReservation
from al_medlit.project.models import Project
from al_medlit.training import compute_profiles
from al_medlit.training.models import TrainingExperiment, TrainingJob
from al_medlit.workflow.models import FeedbackEvent, ReviewCase
from al_medlit.workspace import service
from al_medlit.workspace.models import WorkspaceJoinRequest, WorkspaceMember


def _team(db):
    admin = _make_user(db, "team-admin")
    workspace = service.create_team_workspace(db, admin, "Offboarding team")
    return admin, workspace


def _member(db, workspace, username, role):
    user = _make_user(db, username)
    service.add_member(db, workspace.id, user.id, role=role)
    return user


def _invite(db, workspace, creator, role="annotator"):
    return service.create_invite(
        db, workspace.id, created_by=creator.id, role=role, expires_minutes=60
    )


def _removal_event(db):
    return (
        db.query(AdminAuditEvent)
        .filter(AdminAuditEvent.event_type == "workspace.member_removed")
        .one()
    )


def test_removal_cancels_open_compute_work_only_in_that_workspace(
    client, db, testing_session_factory, monkeypatch
):
    scope = _inference_scope(db, run_status="running")
    workspace_id = scope.project.workspace_id
    admin = _make_user(db, "compute-admin")
    db.add(WorkspaceMember(workspace_id=workspace_id, user_id=admin.id, role="admin"))
    scope.run.compute_profile.backend = "ssh_slurm"
    scope.run.external_job_id = "slurm-7"
    experiment = db.query(TrainingExperiment).one()
    experiment.status = "running"
    job = TrainingJob(
        experiment_id=experiment.id,
        compute_profile_id=experiment.compute_profile_id,
        idempotency_key="open-job",
        status="running",
    )
    db.add(job)
    other_workspace = service.create_team_workspace(db, scope.user, "Unrelated team")
    other_project = Project(name="Unrelated project", workspace_id=other_workspace.id)
    db.add(other_project)
    db.flush()
    other_run = InferenceRun(
        project_id=other_project.id,
        corpus_snapshot_id=scope.run.corpus_snapshot_id,
        checkpoint_id=scope.run.checkpoint_id,
        compute_profile_id=scope.run.compute_profile_id,
        name="Unrelated run",
        target_version_ids=scope.run.target_version_ids,
        window_config={},
        decoder_config={},
        status="submitted",
        idempotency_key="unrelated-run",
        external_job_id="slurm-8",
        created_by_user_id=scope.user.id,
    )
    db.add(other_run)
    db.commit()
    run_id = scope.run.id
    remote_cancels = []

    class RemoteBackend:
        def cancel(self, external_job_id):
            with testing_session_factory() as other:
                remote_cancels.append((external_job_id, other.get(InferenceRun, run_id).status))
            raise RuntimeError("cluster is unreachable")

    monkeypatch.setattr(compute_profiles, "build_compute_backend", lambda _p: RemoteBackend())

    response = client.delete(
        f"/api/workspaces/{workspace_id}/members/{scope.user.id}", headers=_headers(admin)
    )

    assert response.status_code == 204
    # The remote job is stopped only after the cancellation is durable, and an
    # unreachable cluster does not undo the removal.
    assert remote_cancels == [("slurm-7", "cancelled")]
    db.expire_all()
    assert scope.run.failure_reason == "Inference owner removed from the workspace"
    assert (experiment.status, job.status) == ("cancelled", "cancelled")
    assert job.failure_code == "owner_removed"
    assert other_run.status == "submitted"
    details = _removal_event(db).details
    assert details["cancelled_inference_run_count"] == 1
    assert details["cancelled_training_experiment_count"] == 1


def test_removal_cancels_training_and_releases_its_reservation(db, monkeypatch):
    monkeypatch.setenv("AL_MEDLIT_WORKER_IMAGE_DIGEST", "a" * 64)
    scope = _training_run_fixture(db, storage=MemoryObjectStorage(), suffix="removed-owner")
    workspace_id = db.get(Project, scope.run.project_id).workspace_id
    admin = _make_user(db, "training-admin")
    db.add(WorkspaceMember(workspace_id=workspace_id, user_id=admin.id, role="admin"))
    db.commit()

    remote_jobs = service.remove_member(
        db, workspace_id, scope.actor.id, actor_user_id=admin.id
    )
    db.commit()

    assert remote_jobs == []
    db.refresh(scope.run)
    assert (scope.run.status, scope.run.failure_code) == ("cancelled", "owner_removed")
    reservation = db.get(ArtifactStorageReservation, scope.run.artifact_reservation_id)
    assert reservation.status == "released"


def test_removal_revokes_only_the_members_open_invites(db):
    admin, workspace = _team(db)
    departing = _member(db, workspace, "departing-admin", "admin")
    theirs = _invite(db, workspace, departing)
    kept = _invite(db, workspace, admin)
    db.commit()

    service.remove_member(db, workspace.id, departing.id, actor_user_id=admin.id)
    db.commit()

    assert theirs.revoked_at is not None
    assert theirs.revoked_by == admin.id
    assert kept.revoked_at is None
    [event] = (
        db.query(AdminAuditEvent)
        .filter(AdminAuditEvent.event_type == "workspace.invite_revoked")
        .all()
    )
    assert event.details["invite_id"] == theirs.id
    with pytest.raises(NotFoundError, match="invalid or already used"):
        service.accept_invite(db, theirs, _make_user(db, "late-invitee"))


def test_accepting_an_invite_closes_the_users_earlier_join_request(db):
    admin, workspace = _team(db)
    applicant = _make_user(db, "impatient-applicant")
    request = service.create_join_request(db, workspace.id, applicant.id, message=None)
    invite = _invite(db, workspace, admin)
    db.commit()

    service.accept_invite(db, invite, applicant)
    db.commit()

    assert (request.status, request.decided_by) == ("approved", admin.id)
    assert request.decided_at is not None
    assert service.list_pending_join_requests(db, workspace.id) == []


def test_a_stale_join_request_cannot_readmit_a_removed_member(db):
    admin, workspace = _team(db)
    member = _member(db, workspace, "readmission-target", "trainer")
    # Rows like this predate invite acceptance closing them.
    stale = WorkspaceJoinRequest(workspace_id=workspace.id, user_id=member.id)
    db.add(stale)
    db.commit()

    service.remove_member(db, workspace.id, member.id, actor_user_id=admin.id)
    db.commit()

    assert (stale.status, stale.decided_by) == ("rejected", admin.id)
    with pytest.raises(ConflictError, match="already decided"):
        service.decide_join_request(db, stale.id, approve=True, decided_by=admin.id)
    db.rollback()
    assert service.get_member(db, workspace.id, member.id) is None


@pytest.mark.parametrize(
    ("previous", "role", "keeps_case"),
    [
        ("admin", "manager", True),
        ("annotator", "trainer", True),
        ("admin", "trainer", False),
        ("manager", "annotator", False),
    ],
)
def test_demotion_below_manager_unassigns_open_review_cases(db, previous, role, keeps_case):
    admin, workspace = _team(db)
    member = _member(db, workspace, "reviewer", previous)
    project = Project(name="Reviewed project", workspace_id=workspace.id)
    db.add(project)
    db.flush()
    event = FeedbackEvent(project_id=project.id, event_type="manual_review", payload={})
    db.add(event)
    db.flush()
    open_case, resolved_case = (
        ReviewCase(
            project_id=project.id,
            feedback_event_id=event.id,
            assigned_to_user_id=member.id,
            case_type="quality",
            status=status,
        )
        for status in ("open", "resolved")
    )
    db.add_all([open_case, resolved_case])
    db.commit()

    service.change_role(db, workspace.id, member.id, role=role, actor_user_id=admin.id)
    db.commit()

    assert open_case.assigned_to_user_id == (member.id if keeps_case else None)
    assert resolved_case.assigned_to_user_id == member.id


@pytest.mark.parametrize("change", ["demoted", "removed", "deactivated"])
def test_open_invite_listing_hides_invites_whose_creator_lost_authority(db, change):
    admin, workspace = _team(db)
    creator = _member(db, workspace, "former-admin", "admin")
    root = _make_user(db, "outside-root", is_superuser=True)
    _invite(db, workspace, creator)
    usable = [_invite(db, workspace, admin), _invite(db, workspace, root)]
    db.commit()
    assert len(service.list_open_invites(db, workspace.id)) == 3

    if change == "demoted":
        service.change_role(db, workspace.id, creator.id, role="manager", actor_user_id=admin.id)
    elif change == "removed":
        db.query(WorkspaceMember).filter(WorkspaceMember.user_id == creator.id).delete()
    else:
        creator.is_active = False
    db.commit()

    listed = service.list_open_invites(db, workspace.id)
    assert [invite.id for invite in listed] == [invite.id for invite in usable]
    assert [invite.created_by_username for invite in listed] == ["team-admin", "outside-root"]
