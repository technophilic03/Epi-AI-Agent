"""Trusted execution helpers. The preparation job runs this file in isolated Python."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
from pathlib import Path
import re
import resource
import sys


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _numeric_literal(value, column):
    if isinstance(value, (int, float)):
        return value  # The plan parser already checks native numeric literals.
    try:
        decimal = Decimal(value)
        number = float(decimal)
        if not math.isfinite(number) or (number == 0 and decimal != 0):
            raise ValueError("Numeric value outside the supported range")
        return int(decimal) if decimal == decimal.to_integral_value() else number
    except (InvalidOperation, ValueError, OverflowError) as error:
        raise ValueError(f"{column} requires finite numeric filter values") from error


def compare(series, operator, values):
    """Preserve a missing comparison until the cohort or any-match decision."""
    import pandas as pd

    if operator in {"IS NULL", "IS NOT NULL"}:
        return series.isna() if operator == "IS NULL" else series.notna()
    if operator != "ILIKE":
        if pd.api.types.is_numeric_dtype(series):
            values = [_numeric_literal(value, series.name) for value in values]
        else:
            physical_type = pd.api.types.infer_dtype(series, skipna=True)
            if physical_type == "empty":
                return pd.Series(pd.NA, index=series.index, dtype="boolean")
            if physical_type != "string" or not all(isinstance(value, str) for value in values):
                raise ValueError(f"{series.name} requires character data and quoted character filter values")
    if operator in {"IN", "NOT IN"}:
        matched = series.isin(values)
        if operator == "NOT IN":
            matched = ~matched
    elif operator == "BETWEEN":
        matched = series.between(*values)
    elif operator == "ILIKE":
        if not isinstance(values[0], str):
            raise ValueError("ILIKE requires a string pattern")
        pattern = "".join(".*" if char == "%" else "." if char == "_" else re.escape(char) for char in values[0])
        matched = series.astype("string").str.fullmatch(pattern, flags=re.IGNORECASE | re.DOTALL)
    else:
        methods = {"=":"eq","<>":"ne",">":"gt",">=":"ge","<":"lt","<=":"le"}
        matched = getattr(series, methods[operator])(values[0])
    return matched.astype("boolean").mask(series.isna())


def require_grain(frame, keys):
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError(f"Expected unique non-missing participant key {keys}. Review repeated-table reductions.")


def prepare(expected_code_hash, expected_helper_hash):
    resource.setrlimit(resource.RLIMIT_CPU, (90, 90))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024**3, 1024**3))
    resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))
    if sys.platform == "linux":
        resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, 4 * 1024**3))
    if digest(Path(__file__)) != expected_helper_hash:
        raise ValueError("Preparation helper hash changed")
    program = Path("prepare.py").read_bytes()
    if hashlib.sha256(program).hexdigest() != expected_code_hash:
        raise ValueError("Preparation code hash changed")
    import pandas as pd
    import pyarrow
    inputs = json.loads(Path("inputs.json").read_text())
    def load_input(name, columns):
        expected = inputs[name]
        if expected["columns"] != columns or digest(Path(name)) != expected["parquet_sha256"]:
            raise ValueError("Exported input differs from its approved manifest")
        return pd.read_parquet(name, columns=columns)
    namespace = dict(load_input=load_input, compare=compare, require_grain=require_grain)
    exec(compile(program, "prepare.py", "exec"), namespace)
    result = namespace["result"]
    result.to_parquet("result.parquet", index=False)
    Path("executed.json").write_text(json.dumps({
        "code_sha256": expected_code_hash, "helper_sha256": expected_helper_hash,
        "helper": "epi_agent.nhanes_mcp.worker", "functions": ["load_input", "compare", "require_grain"],
        "python": sys.version.split()[0], "pandas": pd.__version__, "pyarrow": pyarrow.__version__,
        "output_sha256": digest(Path("result.parquet")),
    }))


if __name__ == "__main__":
    prepare(*sys.argv[1:])
