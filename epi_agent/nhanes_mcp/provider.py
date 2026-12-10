from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from epi_agent.studies import StudyBundle, StudyRegistry
from .client import run_session


@dataclass(frozen=True)
class BlackSwanSource:
    cycle: str
    cache: Path
    data_dir: Path | None

    cycles: tuple[str, ...] = ()

    def for_cycle(self, cycle):
        from .transform import reject
        if self.cycles:
            if cycle not in self.cycles:
                reject(f"Select an enabled cycle from {', '.join(self.cycles)}")
            return replace(self, cycle=cycle, cycles=())
        if cycle and cycle != self.cycle:
            reject("Cycle differs from the bound study")
        return self

    def render_context(self):
        if self.cycles:
            return (f"NHANES multi-cycle planning across {', '.join(self.cycles)}. "
                    f"Use {self.source_id} and reviewed cycle_mappings for two or more complete releases.")
        from .cycles import releases
        label = releases()[self.cycle].get("label", self.cycle)
        return (f"CDC National Health and Nutrition Examination Survey (NHANES), United States, {label}. "
                "Black Swan provides public CDC cycle-specific variable listings, codebooks and approved source files. "
                f"For this single release use study_id nhanes-{self.cycle}, source {self.source_id}, "
                "and physical CDC table/column names without cycle_mappings or pool_derivations. "
                "Multiple component tables can be joined within this release.")

    @property
    def source_id(self):
        return f"blackswan-{self.cycle}"


def source_for(study):
    return next((source for source in study.data_sources.values() if isinstance(source, BlackSwanSource)), None)


def source_for_plan(study, plan):
    source = source_for(study)
    if source is None:
        return None
    from epi_agent.db_rag.tools import _plan_reference_keys
    if plan.source_codebooks or any(key[0] == source.source_id for key in _plan_reference_keys(plan)):
        return source
    return None


def _configured_cycles(environment: Mapping[str, str]) -> tuple[str, ...]:
    cycles = tuple(
        value.strip()
        for value in environment.get("EPI_NHANES_MCP_CYCLES", "").split(",")
        if value.strip()
    )
    if not cycles and not _mcp_only(environment):
        return ()
    from .cycles import releases
    valid = releases()
    if not cycles or cycles == ("all",):
        return tuple(valid)
    if set(cycles) - valid.keys() or len(cycles) != len(set(cycles)):
        raise ValueError("Unknown or repeated Black Swan NHANES cycle")
    return cycles


def _mcp_only(environment: Mapping[str, str]) -> bool:
    return environment.get("EPI_NHANES_MCP_ONLY", "").strip() == "1"


def metadata_only_study_ids(environment: Mapping[str, str]) -> frozenset[str]:
    if not _mcp_only(environment):
        return frozenset()
    return frozenset(f"nhanes-{cycle}" for cycle in _configured_cycles(environment))


def bind_studies(studies: StudyRegistry, environment: Mapping[str, str]) -> StudyRegistry:
    cycles = _configured_cycles(environment)
    if not cycles:
        return studies
    mcp_only = _mcp_only(environment)
    bound = {study.study_id: study for study in studies.values}
    cache = Path(environment.get("NHANES_MCP_CACHE", Path.home() / ".cache" / "nhanes-mcp")).expanduser().resolve()
    operator_path = None if mcp_only else environment.get("NHANES_MCP_DATA_DIR")
    data_dir = Path(operator_path).expanduser().resolve() if operator_path else None
    for cycle in cycles:
        study_id = f"nhanes-{cycle}"
        source = BlackSwanSource(cycle, cache, data_dir)
        base = bound.get(study_id) or StudyBundle(study_id, f"NHANES {cycle}", None, None, {})
        if mcp_only:
            bound[study_id] = replace(
                base,
                study_overview=base.study_overview or source,
                data_sources={source.source_id: source},
                source_id=source.source_id,
                catalog=None,
                db_rag_paths=None,
            )
        else:
            bound[study_id] = replace(
                base,
                study_overview=base.study_overview or source,
                data_sources={**base.data_sources, source.source_id: source},
                source_id=base.source_id or source.source_id,
            )
    if len(cycles) > 1:
        pooled = BlackSwanSource("multi-cycle", cache, data_dir, cycles)
        bound["nhanes-multi-cycle"] = StudyBundle("nhanes-multi-cycle", "NHANES multiple cycles",
            None, None, {pooled.source_id: pooled}, source_id=pooled.source_id, study_overview=pooled)
    return StudyRegistry(bound.values())


def extract(arguments, context):
    from epi_agent.db_rag import tools as db
    from .workflow import extract_approved
    stored, plan = db._approved_plan(context, plan_id=arguments["plan_id"], plan_version=arguments["plan_version"])
    return extract_approved(arguments, context, stored, plan)
