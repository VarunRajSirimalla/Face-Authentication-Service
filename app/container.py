"""Composition root: the only place that knows which adapters are used."""
from dataclasses import dataclass, field
from typing import Any

from app.application.enroll import EnrollUseCase
from app.application.identify import IdentifyUseCase
from app.application.manage import ManageUseCase
from app.application.verify import VerifyUseCase
from app.domain.policies import Thresholds


@dataclass
class Container:
    settings: Any
    repo: Any
    enroll: EnrollUseCase
    verify: VerifyUseCase
    identify: IdentifyUseCase
    manage: ManageUseCase
    liveness_name: str = "unknown"
    closers: list = field(default_factory=list)


def thresholds_from(settings) -> Thresholds:
    return Thresholds(match=settings.threshold_match, review=settings.threshold_review,
                      liveness=settings.threshold_liveness, margin=settings.threshold_margin)


def build_container(settings) -> Container:
    # Heavy imports are local so unit tests don't need ML libs or a database.
    from app.infrastructure.antispoof_liveness import build_liveness
    from app.infrastructure.db import create_pool, run_migrations
    from app.infrastructure.insightface_engine import InsightFaceEngine
    from app.infrastructure.pg_repository import PgEventLog, PgTemplateRepository

    run_migrations(settings.database_url)
    pool = create_pool(settings.database_url)
    repo, log = PgTemplateRepository(pool), PgEventLog(pool)
    log.purge_older_than(settings.log_retention_days)

    engine = InsightFaceEngine(settings)
    liveness = build_liveness(settings)
    t = thresholds_from(settings)

    return Container(
        settings=settings, repo=repo,
        enroll=EnrollUseCase(engine, liveness, repo, log, t, settings.enroll_min_images,
                             settings.enroll_max_images, settings.enroll_consistency_min),
        verify=VerifyUseCase(engine, liveness, repo, log, t),
        identify=IdentifyUseCase(engine, liveness, repo, log, t),
        manage=ManageUseCase(repo, log),
        liveness_name=liveness.name,
        closers=[pool.close],
    )
