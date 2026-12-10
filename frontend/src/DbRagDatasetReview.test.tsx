import "@testing-library/jest-dom/vitest";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import DbRagDatasetReview from "./DbRagDatasetReview";
import type { ActiveInterrupt, DatasetProvenance } from "./types";

type DatasetReviewInterrupt = Extract<
  ActiveInterrupt,
  { type: "dataset_review" }
>;

function interrupt(
  datasetId = "subset-1",
  language: "sql" | "python" | null = "sql",
  version = 1,
): DatasetReviewInterrupt {
  return {
    id: `interrupt-${datasetId}`,
    type: "dataset_review",
    artifact: {
      id: datasetId,
      kind: "db_rag_result",
      version,
      expected_status: "pending_review",
    },
    view: {
      goal: "Create an index-case analysis dataset.",
      dimensions: { rows: 2, columns: 2 },
      columns: [{ table: "subject", column: "age" }],
      filters: [{ description: "Use baseline rows." }],
      quality: { duplicate_rows: 0 },
      warnings: [],
      provenance: {
        plan: { id: "plan-1", version: 1 },
        ...(language === "sql" ? { sql: { id: "sql-1", version: 1 } } : {}),
        ...(language === "python"
          ? { extraction_code: { id: "python-1", version: 1 } }
          : {}),
        quality_report: { id: "quality-1", version: 1 },
      },
      feedback_history: [],
    },
  };
}

function client() {
  return {
    getDatasetPreview: vi.fn().mockResolvedValue({
      dataset_id: "subset-1",
      columns: ["age", "recurrence"],
      rows: [{ age: 42, recurrence: 1 }],
      row_count: 2,
    }),
    getDatasetSchema: vi.fn().mockResolvedValue({
      dataset_id: "subset-1",
      schema: {
        age: {
          dataType: "number",
          description: "Age at baseline",
        },
      },
    }),
    getDatasetProvenance: vi.fn().mockResolvedValue({
      dataset_id: "subset-1",
      dataset_version: 1,
      language: "sql",
      code: "SELECT age, recurrence FROM cohort",
      code_artifact: { id: "sql-1", kind: "validated_sql", version: 1 },
      code_sha256: "hash-1",
      sql: "SELECT age, recurrence FROM cohort",
      sql_artifact: { id: "sql-1", kind: "validated_sql", version: 1 },
      sql_sha256: "hash-1",
    }),
  };
}

function pythonProvenance(
  code: string,
  datasetId = "subset-1",
  version = 1,
) {
  return {
    dataset_id: datasetId,
    dataset_version: version,
    language: "python" as const,
    code,
    code_artifact: { id: "python-1", kind: "extraction_code", version: 1 },
    code_sha256: "python-hash",
  };
}

describe("DbRagDatasetReview", () => {
  const writeText = vi.fn().mockResolvedValue(undefined);
  const savedClipboard = Object.getOwnPropertyDescriptor(navigator, "clipboard");

  beforeEach(() => {
    writeText.mockClear();
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: { writeText },
    });
  });

  afterEach(() => {
    if (savedClipboard) {
      Object.defineProperty(navigator, "clipboard", savedClipboard);
    } else {
      Reflect.deleteProperty(navigator, "clipboard");
    }
  });

  it("shows collapsed SQL after Schema and copies the exact code", async () => {
    const apiClient = client();
    render(
      <DbRagDatasetReview
        apiClient={apiClient}
        interrupt={interrupt()}
        onResume={vi.fn()}
        threadId="thread-1"
      />,
    );

    const schemaSummary = await screen.findByText("Schema", {
      selector: "summary",
    });
    const codeSummary = await screen.findByText("Code used", {
      selector: "summary",
    });
    const codeDetails = codeSummary.closest("details")!;
    expect(codeDetails).not.toHaveAttribute("open");
    expect(Boolean(
      (schemaSummary.closest("details")?.compareDocumentPosition(codeDetails) ?? 0)
        & Node.DOCUMENT_POSITION_FOLLOWING,
    )).toBe(true);
    expect(apiClient.getDatasetProvenance).toHaveBeenCalledWith(
      "thread-1",
      "subset-1",
    );

    fireEvent.click(schemaSummary);
    expect(
      screen.getByRole("table", { name: "Dataset schema" }),
    ).toHaveTextContent("Age at baseline");

    fireEvent.click(codeSummary);
    expect(codeDetails).toHaveAttribute("open");
    const code = await within(codeDetails).findByText("SELECT age, recurrence FROM cohort");
    expect(code.closest(".code-block")).toHaveClass("code-block-sql");
    fireEvent.click(within(codeDetails).getByRole("button", { name: "Copy code" }));
    expect(writeText).toHaveBeenCalledWith("SELECT age, recurrence FROM cohort");
    expect(await within(codeDetails).findByRole("button", { name: "Copied" }))
      .toBeInTheDocument();
  });

  it("highlights and copies exact Python even when its text contains SQL", async () => {
    const apiClient = client();
    const code = '\n# Python extraction code\nquery = "SELECT age FROM cohort"\n\n';
    apiClient.getDatasetProvenance.mockResolvedValue(pythonProvenance(code));
    render(
      <DbRagDatasetReview
        apiClient={apiClient}
        interrupt={interrupt("subset-1", "python")}
        onResume={vi.fn()}
        threadId="thread-1"
      />,
    );

    const summary = await screen.findByText("Code used", { selector: "summary" });
    const details = summary.closest("details")!;
    expect(details).not.toHaveAttribute("open");
    fireEvent.click(summary);
    const block = await within(details).findByText(
      (_, element) => element?.textContent === code,
      { selector: ".code-block-plain-text" },
    );
    expect(block.closest(".code-block")).toHaveClass("code-block-python");
    expect(block.textContent).toBe(code);
    fireEvent.click(within(details).getByRole("button", { name: "Copy code" }));
    expect(writeText).toHaveBeenCalledWith(code);
    expect(await within(details).findByRole("button", { name: "Copied" }))
      .toBeInTheDocument();
  });

  it.each([
    { replacedId: "subset-2", replacedVersion: 1 },
    { replacedId: "subset-1", replacedVersion: 2 },
  ])("refreshes provenance for replacement $replacedId v$replacedVersion", async ({
    replacedId, replacedVersion,
  }) => {
    const apiClient = client();
    let resolveReplacement!: (value: DatasetProvenance) => void;
    apiClient.getDatasetProvenance
      .mockResolvedValueOnce(pythonProvenance("# Original preparation"))
      .mockReturnValueOnce(new Promise((resolve) => { resolveReplacement = resolve; }));
    const onResume = vi.fn();
    const { rerender } = render(
      <DbRagDatasetReview
        apiClient={apiClient}
        interrupt={interrupt("subset-1", "python")}
        onResume={onResume}
        threadId="thread-1"
      />,
    );
    await screen.findByText("# Original preparation", { selector: ".code-block-plain-text" });

    rerender(
      <DbRagDatasetReview
        apiClient={apiClient}
        interrupt={interrupt(replacedId, "python", replacedVersion)}
        onResume={onResume}
        threadId="thread-1"
      />,
    );

    expect(apiClient.getDatasetProvenance).toHaveBeenCalledTimes(2);
    expect(apiClient.getDatasetProvenance).toHaveBeenLastCalledWith("thread-1", replacedId);
    expect(screen.queryByText("# Original preparation")).not.toBeInTheDocument();
    expect(screen.getByText("Loading code…")).toBeInTheDocument();
    await act(async () => resolveReplacement(
      pythonProvenance("# Revised preparation", replacedId, replacedVersion),
    ));
    expect(await screen.findByText("# Revised preparation", {
      selector: ".code-block-plain-text",
    })).toBeInTheDocument();
  });

  it.each([
    { id: "another-code", version: 1, kind: "extraction_code" },
    { id: "python-1", version: 2, kind: "extraction_code" },
    { id: "python-1", version: 1, kind: "validated_sql" },
  ])("withholds code when checkpoint and API identities differ ($id v$version $kind)", async (artifact) => {
    const apiClient = client();
    const code = "# Incorrect preparation";
    apiClient.getDatasetProvenance.mockResolvedValue({
      ...pythonProvenance(code), code_artifact: artifact,
    });
    render(
      <DbRagDatasetReview
        apiClient={apiClient}
        interrupt={interrupt("subset-1", "python")}
        onResume={vi.fn()}
        threadId="thread-1"
      />,
    );

    fireEvent.click(screen.getByText("Code used", { selector: "summary" }));
    expect(await screen.findByText("Code is unavailable.")).toBeInTheDocument();
    expect(screen.queryAllByText(code)).toHaveLength(0);
    expect(screen.queryByRole("button", { name: "Copy code" })).not.toBeInTheDocument();
  });

  it("refreshes the code when only the checkpoint code identity changes", async () => {
    const apiClient = client();
    const onResume = vi.fn();
    const { rerender } = render(
      <DbRagDatasetReview apiClient={apiClient} interrupt={interrupt()} onResume={onResume} threadId="thread-1" />,
    );
    await screen.findByText("SELECT age, recurrence FROM cohort");
    const changed = interrupt();
    changed.view.provenance.sql = { id: "new-sql", version: 1 };
    rerender(
      <DbRagDatasetReview apiClient={apiClient} interrupt={changed} onResume={onResume} threadId="thread-1" />,
    );

    expect(screen.queryByText("SELECT age, recurrence FROM cohort")).not.toBeInTheDocument();
    expect(await screen.findByText("Code is unavailable.")).toBeInTheDocument();
  });

  it.each([
    [{}, "python"],
    [{}, "sql"],
    [{ extraction_code: { id: "python-1" } }, "python"],
    [{ extraction_code: { id: "python-1", version: 0 } }, "python"],
    [{ extraction_code: { id: "python-1", version: 1 }, sql: { id: null, version: null } }, "python"],
    [{ extraction_code: { id: "python-1", version: 1 }, sql: { id: "sql-1", version: 1 } }, "python"],
    [{ sql: { id: null, version: null } }, "python"],
    [{ sql: { id: null, version: null } }, "sql"],
    [{ sql: { id: "sql-1" } }, "legacy"],
    [{ extraction_code: { id: "python-1", version: 1 } }, "wrong-language"],
  ] as const)("withholds unbound code for %j and %s", async (references, response) => {
    const apiClient = client();
    const code = "unexpected code";
    const result = pythonProvenance(code);
    apiClient.getDatasetProvenance.mockResolvedValue(response === "python" ? result : {
      ...result, language: "sql",
      code_artifact: response === "wrong-language" ? result.code_artifact : {
        id: response === "legacy" ? "legacy-subset-1" : "sql-1", kind: "validated_sql", version: 1,
      },
    });
    const checkpoint = interrupt("subset-1", null);
    Object.assign(checkpoint.view.provenance, references);
    await act(async () => {
      render(<DbRagDatasetReview apiClient={apiClient} interrupt={checkpoint} onResume={vi.fn()} threadId="thread-1" />);
    });
    const summary = screen.queryByText("Code used", { selector: "summary" });
    if (summary) fireEvent.click(summary);
    expect(screen.queryAllByText(code)).toHaveLength(0);
    expect(screen.queryByRole("button", { name: "Copy code" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Approve" })).toBeEnabled();
  });

  it.each(["null-sql", "absent"])("copies genuine legacy SQL with its saved whitespace (%s)", async (placeholder) => {
    const apiClient = client();
    const code = "  SELECT 1\n";
    apiClient.getDatasetProvenance.mockResolvedValue({
      dataset_id: "subset-1", dataset_version: 1, language: "sql", code,
      code_artifact: { id: "legacy-subset-1", version: 1, kind: "validated_sql" },
    });
    const checkpoint = interrupt("subset-1", null);
    if (placeholder === "null-sql") checkpoint.view.provenance.sql = { id: null, version: null };
    render(
      <DbRagDatasetReview apiClient={apiClient} interrupt={checkpoint} onResume={vi.fn()} threadId="thread-1" />,
    );
    fireEvent.click(await screen.findByText("Code used", { selector: "summary" }));
    fireEvent.click(screen.getByRole("button", { name: "Copy code" }));
    expect(writeText).toHaveBeenCalledWith(code);
    await screen.findByRole("button", { name: "Copied" });
  });

  it("reports unavailable code for a recorded extraction without blocking review", async () => {
    const apiClient = client();
    apiClient.getDatasetProvenance.mockRejectedValue(new Error("API status 409"));
    render(
      <DbRagDatasetReview
        apiClient={apiClient}
        interrupt={interrupt("subset-1", "python")}
        onResume={vi.fn()}
        threadId="thread-1"
      />,
    );

    const summary = await screen.findByText("Code used", { selector: "summary" });
    fireEvent.click(summary);
    expect(await screen.findByText("Code is unavailable.")).toBeInTheDocument();
    expect(screen.queryByText("API status 409")).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Approve" })).toBeEnabled();
  });

  it.each([undefined, { id: null, version: null }])(
    "omits missing legacy provenance for an empty SQL reference (%j)", async (sql) => {
    const apiClient = client();
    apiClient.getDatasetProvenance.mockRejectedValue(new Error("API status 404"));
    const checkpoint = interrupt("subset-1", null);
    if (sql) checkpoint.view.provenance.sql = sql;
    render(
      <DbRagDatasetReview
        apiClient={apiClient}
        interrupt={checkpoint}
        onResume={vi.fn()}
        threadId="thread-1"
      />,
    );

    expect(await screen.findByText("42")).toBeInTheDocument();
    await waitFor(() => expect(apiClient.getDatasetProvenance).toHaveBeenCalled());
    expect(screen.queryByText("API status 404")).not.toBeInTheDocument();
    expect(screen.queryByText("Code used", { selector: "summary" }))
      .not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Approve" })).toBeEnabled();
  });

  it("renders the typed view and preview", async () => {
    render(
      <DbRagDatasetReview
        apiClient={client()}
        interrupt={interrupt()}
        onResume={vi.fn()}
        threadId="thread-1"
      />,
    );

    expect(screen.queryByText("Dataset ID: subset-1")).not.toBeInTheDocument();
    expect(screen.getByText("Create an index-case analysis dataset."))
      .toBeInTheDocument();
    expect(screen.getByText("Use baseline rows.")).toBeInTheDocument();
    expect(await screen.findByText("42")).toBeInTheDocument();
  });

  it("emits approve, trimmed revise, and cancel", async () => {
    const onResume = vi.fn();
    render(
      <DbRagDatasetReview
        apiClient={client()}
        interrupt={interrupt()}
        onResume={onResume}
        threadId="thread-1"
      />,
    );
    await screen.findByText("42");

    const approveButton = screen.getByRole("button", { name: "Approve" });
    const reviseButton = screen.getByRole("button", { name: "Request revision" });
    const cancelButton = screen.getByRole("button", { name: "Cancel" });
    expect(approveButton).toHaveClass("review-action-primary");
    expect(reviseButton).toHaveClass("review-action-primary");
    expect(cancelButton).toHaveClass("review-action-secondary");

    fireEvent.click(approveButton);
    expect(onResume).toHaveBeenLastCalledWith({ action: "approve" });
    fireEvent.change(
      screen.getByLabelText("Feedback for the next dataset attempt"),
      { target: { value: "  Keep baseline rows only.  " } },
    );
    fireEvent.click(reviseButton);
    expect(onResume).toHaveBeenLastCalledWith({
      action: "revise",
      feedback: "Keep baseline rows only.",
    });
    fireEvent.click(cancelButton);
    expect(onResume).toHaveBeenLastCalledWith({ action: "cancel" });
  });
});
