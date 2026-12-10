import "@testing-library/jest-dom/vitest";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import MessageAttachment from "./MessageAttachment";
import type { ConversationAttachment, DatasetProvenance } from "./types";

const sqlCode = "SELECT subject_id\nFROM cohort\n";
const pythonCode = "# Pooled cohort – exact program\nif ready:\n    output = frame.copy()  \n";
const sqlProvenance: DatasetProvenance = {
  dataset_id: "subset-1",
  dataset_version: 1,
  language: "sql",
  code: sqlCode,
  code_artifact: { id: "sql-1", kind: "validated_sql", version: 1 },
  code_sha256: "hash",
  sql: sqlCode.trim(),
  sql_artifact: { id: "sql-1", kind: "validated_sql", version: 1 },
  sql_sha256: "hash",
};
const pythonProvenance: DatasetProvenance = {
  dataset_id: "subset-1",
  dataset_version: 1,
  language: "python",
  code: pythonCode,
  code_artifact: { id: "code-1", kind: "extraction_code", version: 1 },
  code_sha256: "hash",
};
const datasetAttachment: ConversationAttachment = {
  id: "subset-1",
  kind: "subset",
  label: "Analysis subset",
  filename: "",
  mime: "text/csv",
  byte_size: null,
  relationship: "output",
  origin_message_id: null,
};
const putOnClipboard = vi.fn().mockResolvedValue(undefined);

const fetchAttachmentBlob = vi.fn().mockResolvedValue(
  new Blob(["attachment"], { type: "application/octet-stream" }),
);

beforeEach(() => {
  fetchAttachmentBlob.mockReset().mockResolvedValue(
    new Blob(["attachment"], { type: "application/octet-stream" }),
  );
  Object.defineProperty(URL, "createObjectURL", {
    configurable: true,
    value: vi.fn(() => "blob:attachment"),
  });
  Object.defineProperty(URL, "revokeObjectURL", {
    configurable: true,
    value: vi.fn(),
  });
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  putOnClipboard.mockClear();
});

function stubClipboard() {
  const browserNavigator = Object.create(navigator);
  Object.defineProperty(browserNavigator, "clipboard", {
    value: { writeText: putOnClipboard },
  });
  vi.stubGlobal("navigator", browserNavigator);
}

function renderAttachment(
  attachment: ConversationAttachment,
  overrides: Record<string, unknown> = {},
) {
  return render(
    <MessageAttachment
      attachment={attachment}
      fetchAttachmentBlob={fetchAttachmentBlob}
      getDatasetPreview={vi.fn()}
      getDatasetSchema={vi.fn()}
      {...overrides}
    />,
  );
}

describe("MessageAttachment", () => {
  it("renders a user input file as an authenticated download", async () => {
    renderAttachment({
      id: "attachment-csv",
      kind: "tabular",
      label: "cohort.csv",
      filename: "cohort.csv",
      mime: "text/csv",
      byte_size: 1200,
      relationship: "input",
      origin_message_id: "user-1",
    });

    expect(screen.getByText("cohort.csv")).toBeInTheDocument();
    expect(
      await screen.findByRole("button", { name: "Download cohort.csv" }),
    ).toBeInTheDocument();
    expect(fetchAttachmentBlob).toHaveBeenCalledWith("attachment-csv");
  });

  it("renders a reused file as a link to its originating message", () => {
    renderAttachment({
      id: "attachment-csv",
      kind: "tabular",
      label: "cohort.csv",
      filename: "cohort.csv",
      mime: "text/csv",
      byte_size: 1200,
      relationship: "used",
      origin_message_id: "user-1",
    });

    expect(screen.getByRole("link", { name: "cohort.csv" })).toHaveAttribute(
      "href",
      "#message-user-1",
    );
  });

  it("renders an approved image output inline with authenticated download", async () => {
    renderAttachment({
      id: "figure-1",
      kind: "figure",
      label: "Kaplan-Meier curve",
      filename: "",
      mime: "image/png",
      byte_size: null,
      relationship: "output",
      origin_message_id: null,
    });

    expect(
      await screen.findByRole("img", { name: "Kaplan-Meier curve" }),
    ).toHaveAttribute("src", "blob:attachment");
    expect(
      screen.getByRole("button", { name: "Download figure" }),
    ).toBeInTheDocument();
  });

  it("keeps dataset details collapsed until one disclosure is opened", async () => {
    const getDatasetPreview = vi.fn().mockResolvedValue({
      dataset_id: "subset-1",
      columns: ["subject_id"],
      rows: [{ subject_id: "SUB-1" }],
      row_count: 1,
    });
    const getDatasetSchema = vi.fn().mockResolvedValue({
      dataset_id: "subset-1",
      schema: {
        subject_id: {
          dataType: "string",
          description: "Participant identifier",
        },
      },
    });
    const getDatasetProvenance = vi.fn().mockResolvedValue(sqlProvenance);
    renderAttachment(
      datasetAttachment,
      { getDatasetPreview, getDatasetSchema, getDatasetProvenance },
    );

    expect(screen.queryByRole("button", { name: "Preview" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Schema" })).not.toBeInTheDocument();
    expect(screen.getByText("Loading Download dataset…")).toBeInTheDocument();

    const detailsSummary = screen.getByText("Dataset details", {
      selector: "summary",
    });
    const details = detailsSummary.closest("details");

    expect(details).not.toBeNull();
    expect(details).not.toHaveAttribute("open");
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
    expect(screen.queryByText("Code used")).not.toBeInTheDocument();

    fireEvent.click(detailsSummary);

    expect(details).toHaveAttribute("open");
    expect((await screen.findByText("SUB-1")).closest("table"))
      .toHaveTextContent("SUB-1");
    expect(
      await within(details as HTMLDetailsElement).findByRole("table", {
        name: "Dataset schema",
      }),
    ).toHaveTextContent("Participant identifier");
    await waitFor(() => {
      expect(getDatasetPreview).toHaveBeenCalledWith("subset-1", 100);
      expect(getDatasetSchema).toHaveBeenCalledWith("subset-1");
    });
    const codeUsed = await screen.findByText("Code used");
    expect(codeUsed.closest("figure")?.querySelector("code.language-sql")?.textContent)
      .toBe(sqlCode);
  });

  it("shows and copies the exact recorded Python for an approved dataset", async () => {
    stubClipboard();
    renderAttachment(datasetAttachment, {
      getDatasetPreview: vi.fn().mockResolvedValue({ columns: [], rows: [] }),
      getDatasetSchema: vi.fn().mockResolvedValue({ schema: {} }),
      getDatasetProvenance: vi.fn().mockResolvedValue(pythonProvenance),
    });

    fireEvent.click(screen.getByText("Dataset details", { selector: "summary" }));

    const codeUsed = await screen.findByText("Code used");
    const figure = codeUsed.closest("figure");
    expect(figure?.querySelector("code.language-python")?.textContent).toBe(pythonCode);
    expect(figure?.querySelector("code.code-block-plain-text")?.textContent).toBe(pythonCode);
    fireEvent.click(screen.getByRole("button", { name: "Copy code" }));
    await waitFor(() => expect(putOnClipboard).toHaveBeenCalledWith(pythonCode));
  });

  it("keeps dataset details and download available if preparation provenance is missing", async () => {
    const getDatasetProvenance = vi.fn().mockRejectedValue(new Error("Provenance unavailable"));
    renderAttachment(datasetAttachment, {
      getDatasetPreview: vi.fn().mockResolvedValue({ columns: [], rows: [] }),
      getDatasetSchema: vi.fn().mockResolvedValue({ schema: {} }),
      getDatasetProvenance,
    });

    fireEvent.click(screen.getByText("Dataset details", { selector: "summary" }));

    expect(await screen.findByRole("button", { name: "Download Analysis subset" }))
      .toBeInTheDocument();
    expect(await screen.findByRole("heading", { name: "Dataset preview" })).toBeInTheDocument();
    expect(getDatasetProvenance).toHaveBeenCalledWith("subset-1");
    expect(screen.queryByText("Code used")).not.toBeInTheDocument();
    expect(screen.queryByText("Provenance unavailable")).not.toBeInTheDocument();
  });

  it.each([sqlProvenance, pythonProvenance])(
    "keeps analysis output separate from prior-dataset $language preparation code",
    async (provenance) => {
      stubClipboard();

      const getAnalysisResult = vi.fn().mockResolvedValue({
        analysis_run_id: "analysis-1",
        analysis_run_version: 1,
        method: "custom_python",
        python_code: "print('exact analysis')",
        output_text: "exact output",
        dataset: { id: "subset-1", kind: "analysis_dataset", version: 1 },
        dataset_source: "prior_artifact",
        dataset_source_reason: "The uploaded table contains the requested fields.",
        tables: [],
        figures: [],
      });
      const getDatasetProvenance = vi.fn().mockResolvedValue(provenance);

      renderAttachment(
        {
          id: "analysis-1",
          kind: "analysis_run",
          label: "Custom Python analysis",
          filename: "",
          mime: "application/json",
          byte_size: null,
          relationship: "output",
          origin_message_id: null,
        },
        { getAnalysisResult, getDatasetProvenance },
      );

      expect(await screen.findByText("print('exact analysis')")).toBeInTheDocument();
      expect(screen.getByText("exact output")).toBeInTheDocument();
      expect(screen.getByText("exact output").closest(".code-block")).toHaveClass(
        "code-block-text",
      );
      fireEvent.click(screen.getByRole("button", { name: "Copy output" }));
      await waitFor(() => {
        expect(putOnClipboard).toHaveBeenCalledWith("exact output");
      });
      expect(screen.getByRole("button", { name: "Copied" })).toBeInTheDocument();
      expect(screen.getByText("Earlier thread artifact").closest("p"))
        .toHaveTextContent("Dataset source: Earlier thread artifact");
      expect(screen.getByText(/Dataset used: subset-1/)).toBeInTheDocument();
      const preparation = screen.getByText("Dataset and preparation code", { selector: "summary" })
        .closest("details")!;
      expect(await within(preparation).findByText("Code used")).toBeInTheDocument();
      expect(preparation.querySelector(`code.language-${provenance.language}`)?.textContent)
        .toBe(provenance.code);
      fireEvent.click(within(preparation).getByRole("button", { name: "Copy code" }));
      await waitFor(() => expect(putOnClipboard).toHaveBeenCalledWith(provenance.code));
      expect(screen.queryByText("Custom Python analysis")).not.toBeInTheDocument();
      expect(
        screen.queryByRole("link", { name: /Download Custom Python analysis/i }),
      ).not.toBeInTheDocument();
      expect(getAnalysisResult).toHaveBeenCalledWith("analysis-1");
      expect(getDatasetProvenance).toHaveBeenCalledWith("subset-1");
    },
  );

  it("does not request preparation provenance for a current uploaded table", async () => {
    const getAnalysisResult = vi.fn().mockResolvedValue({
      analysis_run_id: "analysis-current-upload",
      analysis_run_version: 1,
      method: "custom_python",
      python_code: "print('exact analysis')",
      output_text: "exact output",
      dataset: { id: "uploaded-1", kind: "uploaded", version: 1 },
      dataset_source: "current_upload",
      dataset_source_reason: "The uploaded table contains the requested fields.",
      tables: [],
      figures: [],
    });
    const getDatasetProvenance = vi.fn().mockRejectedValue(
      new Error("API request failed with status 409"),
    );

    renderAttachment(
      {
        id: "analysis-current-upload",
        kind: "analysis_run",
        label: "Custom Python analysis",
        filename: "",
        mime: "application/json",
        byte_size: null,
        relationship: "output",
        origin_message_id: null,
      },
      { getAnalysisResult, getDatasetProvenance },
    );

    await screen.findByText("Current uploaded table");
    await new Promise((resolve) => window.setTimeout(resolve, 10));

    expect(getDatasetProvenance).not.toHaveBeenCalled();
    expect(screen.queryByText("Dataset and preparation code")).not.toBeInTheDocument();
    expect(screen.queryByText("API request failed with status 409")).not.toBeInTheDocument();
  });

  it("uses plain recovery guidance when a completed analysis cannot load", async () => {
    renderAttachment(
      {
        id: "analysis-unavailable",
        kind: "analysis_run",
        label: "Custom Python analysis",
        filename: "",
        mime: "application/json",
        byte_size: null,
        relationship: "output",
        origin_message_id: null,
      },
      {
        getAnalysisResult: vi.fn().mockRejectedValue(
          new Error("API request failed with status 409"),
        ),
      },
    );

    expect(await screen.findByText(
      "Analysis details are unavailable. Refresh the conversation and try again.",
    )).toBeInTheDocument();
    expect(screen.queryByText("API request failed with status 409")).not.toBeInTheDocument();
  });
});
