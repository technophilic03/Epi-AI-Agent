from epi_agent.agent import build_general_system_prompt


def test_mixed_provider_prompt_limits_sql_execution_and_recovery_to_sql_backed_studies():
    prompt = build_general_system_prompt(include_db_rag=True, include_nhanes=True)
    shared, sql_separator, provider_rules = prompt.partition(
        "SQL-backed studies only:"
    )
    sql_rules, nhanes_separator, nhanes_rules = provider_rules.partition(
        "For the configured Black Swan NHANES cycles"
    )

    assert sql_separator and nhanes_separator
    for instruction in (
        "dbrag-search_catalog",
        "dbrag-validate_and_extract",
        "read-only DuckDB SQL",
        "SQL_REPAIR_REQUIRED",
        "at most five total SQL candidates",
    ):
        assert instruction in sql_rules
        assert instruction not in shared
        assert instruction not in nhanes_rules
    assert "Write\nread-only DuckDB SQL" in sql_rules
    assert "executes the reviewed preparation in Python" in nhanes_rules
    assert "call nhanes-extract with\nonly its plan_id and plan_version" in nhanes_rules


def test_mixed_provider_prompt_keeps_shared_approval_and_replay_rules():
    prompt = build_general_system_prompt(include_db_rag=True, include_nhanes=True)
    shared = prompt.split("SQL-backed studies only:")[0]

    for instruction in (
        "dbrag-request_dataset_plan_review alone with its exact ID and version",
        "Run extraction only after that exact plan is approved.",
        "Final checkbox approval freezes the selected plan in one resume.",
        "Reuse an exact pending result returned by replay",
        "call the same tool with the same lineage",
        "Before activation or analysis, obtain approval for the exact inspected dataset.",
    ):
        assert instruction in shared


def test_mixed_provider_prompt_distinguishes_discovery_and_approved_plan_source():
    prompt = build_general_system_prompt(include_db_rag=True, include_nhanes=True)
    shared, _, provider_rules = prompt.partition("SQL-backed studies only:")
    sql_rules, _, nhanes_rules = provider_rules.partition(
        "For the configured Black Swan NHANES cycles"
    )

    shared = " ".join(shared.split())
    sql_rules = " ".join(sql_rules.split())
    nhanes_rules = " ".join(nhanes_rules.split())

    assert "Use discovery_provider_kind for initial discovery" in shared
    assert "follow the approved plan's recorded source lineage" in shared
    assert "discovery_provider_kind is sql" in sql_rules
    assert "approved plan uses a sql source" in sql_rules
    assert "discovery_provider_kind is nhanes_mcp" in nhanes_rules
    assert "approved plan uses a nhanes_mcp source" in nhanes_rules


def test_mixed_provider_prompt_scopes_predecessor_supersession_to_execution_provider():
    prompt = build_general_system_prompt(include_db_rag=True, include_nhanes=True)
    shared, _, provider_rules = prompt.partition("SQL-backed studies only:")
    sql_rules, _, nhanes_rules = provider_rules.partition(
        "For the configured Black Swan NHANES cycles"
    )
    shared = " ".join(shared.split())

    assert "exact predecessor dataset id/version returned by review" in shared
    assert "require matching review feedback" in shared
    assert "supersession" not in shared
    assert (
        "SQL replacement save and predecessor supersession are one atomic store operation."
        in " ".join(sql_rules.split())
    )
    assert (
        "Keep the predecessor pending through replacement review, "
        "including a same-plan retry. "
        "Approval of the replacement atomically supersedes the predecessor."
        in " ".join(nhanes_rules.split())
    )


def test_sql_only_prompt_keeps_sql_workflow_without_loading_nhanes_guidance():
    prompt = build_general_system_prompt(include_db_rag=True)

    assert "SQL-backed studies only:" in prompt
    assert "SQL_REPAIR_REQUIRED" in prompt
    assert "nhanes-extract" not in prompt


def test_cycle_selection_rule_is_available_only_with_nhanes_provider_guidance():
    marker = "NHANES cycle selection for participant-data requests:"
    mixed = build_general_system_prompt(include_db_rag=True, include_nhanes=True)
    sql_only = build_general_system_prompt(include_db_rag=True, include_nhanes=False)
    without_data = build_general_system_prompt(include_db_rag=False, include_nhanes=True)
    assert marker in mixed
    assert marker not in sql_only and marker not in without_data
    shared, nhanes = mixed.split("For the configured Black Swan NHANES cycles", 1)
    assert marker not in shared and marker in nhanes
    for requirement in (
        "call general-request_clarification alone and wait",
        "before NHANES source discovery, codebook retrieval or dataset planning",
        "Reuse an earlier explicit user choice only when it still applies to the current request",
        "If the user explicitly delegates cycle selection, follow the existing delegation rule",
        "Never silently default to a release or pool all enabled releases",
        "suggested choices are not an exhaustive list",
        "General NHANES explanations without participant-data retrieval or analysis do not require cycle selection",
    ):
        assert requirement in " ".join(nhanes.split())


def test_nhanes_semantic_feedback_uses_predecessor_on_first_plan_save():
    prompt = build_general_system_prompt(include_db_rag=True, include_nhanes=True)
    nhanes_rules = " ".join(prompt.split("For the configured Black Swan NHANES cycles")[1].split())

    assert ("On the first dbrag-save_dataset_plan call for a same-study semantic revision, "
            "pass the review's approved_plan_id and approved_plan_version as prior_id and prior_version.") in nhanes_rules


def test_pooled_nhanes_guidance_distinguishes_generated_cycle_and_physical_seqn():
    prompt = build_general_system_prompt(include_db_rag=True, include_nhanes=True)
    nhanes_rules = " ".join(prompt.split("For the configured Black Swan NHANES cycles")[1].split())

    assert "Pooled extraction generates CYCLE from each approved release and always returns it." in nhanes_rules
    assert "The generated CYCLE has no physical CDC input column." in nhanes_rules
    assert "Omit the generated CYCLE from concepts, required_fields, and both sides of cycle_mappings columns." in nhanes_rules
    assert "Give independently documented scientific fields distinct output names." in nhanes_rules
    assert "Even when requested explicitly, declare the anchor table's SEQN as the sole required field." in nhanes_rules
    assert "Do not add SEQN to concepts." in nhanes_rules
    assert "Map SEQN to SEQN" in nhanes_rules


def test_save_plan_schema_describes_generated_cycle():
    from epi_agent.db_rag.tools import SaveDatasetPlanArguments

    plan_schema = SaveDatasetPlanArguments.model_json_schema()["$defs"]["DatasetPlan"]["properties"]
    mapping = plan_schema["cycle_mappings"]["description"]
    required = plan_schema["required_fields"]["description"]
    assert "CYCLE is generated" in mapping and "Exclude it from mappings" in mapping
    assert "For NHANES MCP use only the anchor SEQN." in required and "Omit generated CYCLE" in required
