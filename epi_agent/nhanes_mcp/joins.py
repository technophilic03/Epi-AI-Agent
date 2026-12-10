"""The executable participant join contract shared by NHANES planning and guidance."""
from epi_agent.protocol import ToolExecutionError

from .transform import reject


def join_operation(source, left, right, join_type):
    return {"name": "join", "source": source, "left_table": left, "right_table": right,
            "join_type": join_type, "key_pairs": [{"left_column": "SEQN", "right_column": "SEQN"}]}


def validate_join_operations(plan, source, tables):
    """Check operation fields before they contribute table and column references to binding."""
    if not plan.operations:
        return
    if not plan.required_fields:
        reject("A join needs the anchor participant SEQN in required_fields.")
    joined = {plan.required_fields[0].table}
    for index, op in enumerate(plan.operations):
        remaining = tables - joined
        repairs = {}
        name = op.name.casefold()
        alias = f"{op.join_type}_join"
        recognizable = op.join_type in {"left", "inner"} and (
            name in {"join", alias} or (op.right_table in remaining and name == f"{alias}_{op.right_table.casefold()}")
        )
        if name != "join" and not recognizable:
            repairs["name"] = ("The operation name may specify different retention or additional conditions. "
                               "Check the reviewed request and clarify any unresolved semantics before declaring a join.")
        elif name != "join":
            repairs["name"] = 'Set name to "join". Put left or inner in join_type and explanatory text in description.'
        if op.source != source:
            repairs["source"] = f"Set the operation's source to {source!r}."
        if op.join_type not in {"left", "inner"}:
            repairs["join_type"] = 'Specify the requested participant retention with "left" or "inner".'
        if op.left_table not in joined:
            repairs["left_table"] = f"Use an already joined plan table from {sorted(joined)}."
        if op.right_table not in remaining:
            repairs["right_table"] = f"Use one new plan table from {sorted(remaining)}."
        if [(p.left_column, p.right_column) for p in op.key_pairs] != [("SEQN", "SEQN")]:
            repairs["key_pairs"] = "Declare one key pair with left_column and right_column both equal to SEQN."
        left_choices = {op.left_table} if op.left_table in joined else joined
        right_choices = {op.right_table} if op.right_table in remaining else remaining
        endpoints = left_choices | right_choices
        if any(ref.source != source or ref.table not in endpoints
               or ref.column != "SEQN" for ref in op.field_refs):
            repairs["field_refs"] = f"Use only the two SEQN endpoints from source {source!r} in optional field_refs."
        for key in op.model_extra or {}:
            repairs[key] = "Unsupported operation field. Preserve any requested condition in a supported plan construct, or report the limitation."
        for key in ("relationship_artifact_id", "relationship_artifact_version"):
            if getattr(op, key):
                repairs[key] = "Use the inspected CDC codebooks as evidence for participant linkage. Omit the relationship artifact."
        if repairs:
            path = f"operations[{index}]"
            details = {
                "issues": [{"path": f"{path}.{field}", "repair": repair} for field, repair in repairs.items()],
                "instruction": "Repair the indicated fields in dbrag-save_dataset_plan and preserve the requested cohort, "
                               "reviewed exclusions and prior plan identity. Use logical table names for pooled plans. "
                               "When endpoints conflict, resolve the intended participant population from the request "
                               "or clarify which participants to retain before changing the join order. "
                               "If the requested semantics cannot be represented, explain the limitation or clarify "
                               "the scientific choice. Keep the predecessor pending during a requested revision.",
            }
            # A replacement must preserve both submitted endpoints and their order.
            if recognizable and repairs.keys() <= {"name", "source"}:
                details["example_operation"] = join_operation(source, op.left_table, op.right_table, op.join_type)
            raise ToolExecutionError("NHANES_PLAN_UNSUPPORTED", f"Repair {path}: " + " ".join(repairs.values()),
                                     recoverable=True, details=details)
        joined.add(op.right_table)
