import "@testing-library/jest-dom/vitest";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import DbRagReview from "./DbRagReview";
import type { ActiveInterrupt } from "./types";

afterEach(cleanup);

type DatasetPlanInterrupt = Extract<
  ActiveInterrupt,
  { type: "dataset_plan_review" }
>;

function interrupt(): DatasetPlanInterrupt {
  return {
    id: "interrupt-plan-1",
    type: "dataset_plan_review",
    artifact: {
      id: "plan-1",
      kind: "dataset_plan",
      version: 1,
      expected_status: "draft",
    },
    view: {
      goal: "Create a tuberculosis recurrence cohort.",
      dataset_title: "Tuberculosis Recurrence Cohort",
      concept_groups: [
        {
          concept_id: "recurrence",
          concept_label: "TB recurrence",
          columns: [
            {
              key: "report::outcomes::recurrence",
              source: "report",
              table: "outcomes",
              column: "recurrence",
              roles: ["requested"],
            },
            {
              key: "report::outcomes::episode",
              source: "report",
              table: "outcomes",
              column: "episode",
              roles: ["requested"],
              selected: false,
            },
          ],
        },
        {
          concept_id: "age",
          concept_label: "Age",
          columns: [
            {
              key: "report::baseline::age",
              source: "report",
              table: "baseline",
              column: "age",
              roles: ["requested"],
            },
          ],
        },
      ],
      selected_fields: ["report::outcomes::recurrence"],
      filters: [{ description: "Use baseline records." }],
      required_fields: [
        {
          key: "report::baseline::subject_id",
          source: "report_duckdb",
          table: "Baseline",
          column: "SUBJECT_ID",
          purpose: "identity",
          roles: ["identifier"],
          label: "Required identifier",
          required: true,
        },
      ],
      joins: [],
      unresolved_scientific_choices: [],
    },
  };
}

describe("DbRagReview", () => {
  it("reads the typed view and approves selected keys", () => {
    const onDecision = vi.fn();
    render(
      <DbRagReview interrupt={interrupt()} onDecision={onDecision} reviewMode="all" />,
    );

    expect(screen.getByRole("heading", { name: "Review dataset plan" }))
      .toBeInTheDocument();
    expect(screen.getByText("Create a tuberculosis recurrence cohort."))
      .toBeInTheDocument();
    expect(screen.getByText("Use baseline records.")).toBeInTheDocument();
    expect(screen.getByText("Baseline · SUBJECT_ID")).toBeInTheDocument();
    expect(screen.queryByText(/report_duckdb/)).not.toBeInTheDocument();
    const reviewActions = document.querySelector<HTMLDivElement>(
      ".db-rag-review-actions",
    );
    if (!reviewActions) {
      throw new Error("Review action group was not rendered.");
    }
    expect(
      within(reviewActions)
        .getAllByRole("button")
        .map((button) => button.textContent?.trim()),
    ).toEqual([
      "Approve plan and extract",
      "Request revision",
      "Cancel review",
    ]);

    fireEvent.click(screen.getByRole("button", { name: "Approve plan and extract" }));
    expect(onDecision).toHaveBeenCalledWith({
      action: "approve",
      selected_column_keys: [
        "report::baseline::age",
        "report::outcomes::recurrence",
      ],
    });
  });

  it("emits only trimmed revise and cancel decisions", () => {
    const onDecision = vi.fn();
    render(<DbRagReview interrupt={interrupt()} onDecision={onDecision} />);

    fireEvent.click(screen.getByRole("button", { name: "Request revision" }));
    expect(screen.getByRole("button", { name: "Request revision" })).toBeDisabled();
    expect(onDecision).not.toHaveBeenCalled();
    fireEvent.change(screen.getByLabelText("Revision feedback"), {
      target: { value: "  Use the first recurrence episode.  " },
    });
    fireEvent.click(screen.getByRole("button", { name: "Request revision" }));
    expect(onDecision).toHaveBeenLastCalledWith({
      action: "revise",
      feedback: "Use the first recurrence episode.",
      review_concept_id: "recurrence",
      selected_column_keys: [
        "report::baseline::age",
        "report::outcomes::recurrence",
      ],
    });

    fireEvent.click(screen.getByRole("button", { name: "Cancel review" }));
    expect(onDecision).toHaveBeenLastCalledWith({ action: "cancel" });
  });

  it("advances past a concept that contains only required fields", () => {
    const value = interrupt();
    value.view.concept_groups[0] = {
      concept_id: "index-participant",
      concept_label: "Index case participant identifier",
      columns: [
        {
          key: "report::baseline::subject_id",
          source: "report",
          table: "Baseline",
          column: "SUBJECT_ID",
          roles: ["identifier"],
          required: true,
        },
      ],
    };

    render(<DbRagReview interrupt={value} onDecision={vi.fn()} />);

    const continueButton = screen.getByRole("button", {
      name: "Approve & continue",
    });
    expect(continueButton).toBeEnabled();

    fireEvent.click(continueButton);
    expect(screen.getByRole("heading", { name: "Age" })).toBeInTheDocument();
  });
});

function review(): Extract<ActiveInterrupt, { type: "dataset_plan_review" }> {
  return {
    id: "review-1",
    type: "dataset_plan_review",
    artifact: { id: "plan", kind: "dataset_plan", version: 1, expected_status: "draft" },
    view: {
      dataset_title: "Participants",
      goal: "Review participant fields",
      concept_groups: ["age", "sex", "race"].map((name) => ({
        concept_id: name,
        concept_label: name,
        columns: [{ key: `source::participants::${name}`, table: "participants", column: name, roles: ["requested"], selected: true }],
      })),
      selected_fields: ["age", "sex", "race"].map((name) => `source::participants::${name}`),
      filters: [], joins: [], unresolved_scientific_choices: [],
    },
  };
}

describe("concept selection navigation", () => {
  it("continues after clearing the only variable and preserves exclusion on return and approval", () => {
    const onDecision = vi.fn();
    render(<DbRagReview interrupt={review()} onDecision={onDecision} />);
    fireEvent.click(screen.getByRole("checkbox", { name: "participants · age" }));
    expect(screen.getByRole("button", { name: "Approve & continue" })).toBeEnabled();
    fireEvent.click(screen.getByRole("button", { name: "Approve & continue" }));
    expect(screen.getByRole("heading", { name: "sex" })).toBeVisible();
    expect(onDecision).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Previous concept" }));
    expect(screen.getByRole("checkbox", { name: "participants · age" })).not.toBeChecked();
    fireEvent.click(screen.getByRole("button", { name: "All concepts" }));
    fireEvent.click(screen.getByRole("button", { name: "Approve plan and extract" }));
    expect(onDecision).toHaveBeenCalledWith({ action: "approve", selected_column_keys: ["source::participants::race", "source::participants::sex"] });
  });

  it("preserves an empty concept when switching between both review modes", () => {
    render(<DbRagReview interrupt={review()} onDecision={vi.fn()} />);
    fireEvent.click(screen.getByRole("checkbox", { name: "participants · age" }));
    fireEvent.click(screen.getByRole("button", { name: "All concepts" }));
    fireEvent.click(screen.getByRole("button", { name: "Step by step" }));
    expect(screen.getByRole("checkbox", { name: "participants · age" })).not.toBeChecked();
    expect(screen.getByRole("button", { name: "Approve & continue" })).toBeEnabled();
  });

  it("keeps navigation disabled while a review request is in flight", () => {
    render(<DbRagReview disabled interrupt={review()} onDecision={vi.fn()} />);
    expect(screen.getByRole("button", { name: "Approve & continue" })).toBeDisabled();
  });
});

describe("revision scope", () => {
  it("sends the current concept with vague feedback and checkbox exclusions", () => {
    const onDecision = vi.fn();
    render(<DbRagReview interrupt={review()} onDecision={onDecision} />);
    fireEvent.click(screen.getByRole("button", { name: "Approve & continue" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "participants · sex" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Revision feedback" }), { target: { value: "don't choose this" } });
    fireEvent.click(screen.getByRole("button", { name: "Request revision" }));
    expect(onDecision).toHaveBeenCalledWith({ action: "revise", feedback: "don't choose this", review_concept_id: "sex", selected_column_keys: ["source::participants::age", "source::participants::race"] });
  });

  it("does not invent a current concept when all concepts are displayed", () => {
    const onDecision = vi.fn();
    render(<DbRagReview interrupt={review()} onDecision={onDecision} />);
    fireEvent.click(screen.getByRole("button", { name: "All concepts" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Revision feedback" }), { target: { value: "Remove sex" } });
    fireEvent.click(screen.getByRole("button", { name: "Request revision" }));
    expect(onDecision.mock.calls[0][0]).not.toHaveProperty("review_concept_id");
  });
});

describe("zero selections", () => {
  function clearAll() {
    fireEvent.click(screen.getByRole("button", { name: "All concepts" }));
    for (const checkbox of screen.getAllByRole("checkbox")) fireEvent.click(checkbox);
  }

  it("explains empty approval and still submits nonempty revision feedback", () => {
    const onDecision = vi.fn();
    render(<DbRagReview interrupt={review()} onDecision={onDecision} />);
    clearAll();
    expect(screen.getByRole("button", { name: "Approve plan and extract" })).toBeDisabled();
    expect(screen.getByRole("status")).toHaveTextContent("Select at least one variable");
    fireEvent.change(screen.getByRole("textbox", { name: "Revision feedback" }), { target: { value: "Use marital status instead" } });
    expect(screen.getByRole("button", { name: "Approve plan and extract" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Request revision" }));
    expect(onDecision).toHaveBeenCalledWith({ action: "revise", feedback: "Use marital status instead", selected_column_keys: [] });
  });

  it("disables empty revision and restores approval when a variable is selected", () => {
    const onDecision = vi.fn();
    render(<DbRagReview interrupt={review()} onDecision={onDecision} />);
    clearAll();
    expect(screen.getByRole("button", { name: "Request revision" })).toBeDisabled();
    expect(onDecision).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("checkbox", { name: "participants · age" }));
    expect(screen.getByRole("button", { name: "Approve plan and extract" })).toBeEnabled();
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
  });
});

describe("revision feedback availability", () => {
  it.each(["step", "all"] as const)("requires non-whitespace feedback in %s mode", (mode) => {
    const onDecision = vi.fn();
    render(<DbRagReview interrupt={review()} onDecision={onDecision} reviewMode={mode} />);
    const feedback = screen.getByRole("textbox", { name: "Revision feedback" });
    const revise = screen.getByRole("button", { name: "Request revision" });
    expect(revise).toBeDisabled();
    fireEvent.change(feedback, { target: { value: " \n\t " } });
    expect(revise).toBeDisabled();
    fireEvent.click(revise);
    expect(onDecision).not.toHaveBeenCalled();
    fireEvent.change(feedback, { target: { value: "  Remove age  " } });
    expect(revise).toBeEnabled();
    fireEvent.click(revise);
    expect(onDecision.mock.calls[0][0].feedback).toBe("Remove age");
    fireEvent.change(feedback, { target: { value: "" } });
    expect(revise).toBeDisabled();
  });

  it("preserves feedback availability across review-mode changes", () => {
    render(<DbRagReview interrupt={review()} onDecision={vi.fn()} />);
    const feedback = screen.getByRole("textbox", { name: "Revision feedback" });
    expect(screen.getByRole("button", { name: "Request revision" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "All concepts" }));
    expect(screen.getByRole("button", { name: "Request revision" })).toBeDisabled();
    fireEvent.change(feedback, { target: { value: "Remove age" } });
    expect(screen.getByRole("button", { name: "Request revision" })).toBeEnabled();
    fireEvent.click(screen.getByRole("button", { name: "Step by step" }));
    expect(screen.getByRole("button", { name: "Request revision" })).toBeEnabled();
    fireEvent.change(feedback, { target: { value: "   " } });
    expect(screen.getByRole("button", { name: "Request revision" })).toBeDisabled();
  });

  it("keeps revision disabled during submission even with feedback", () => {
    const interrupt = review();
    const onDecision = vi.fn();
    const { rerender } = render(<DbRagReview interrupt={interrupt} onDecision={onDecision} />);
    fireEvent.change(screen.getByRole("textbox", { name: "Revision feedback" }), { target: { value: "Remove age" } });
    expect(screen.getByRole("button", { name: "Request revision" })).toBeEnabled();
    rerender(<DbRagReview disabled interrupt={interrupt} onDecision={onDecision} />);
    expect(screen.getByRole("button", { name: "Request revision" })).toBeDisabled();
  });
});

function pooledReview() {
  const value = interrupt();
  value.view.concept_groups[0] = {
    concept_id: "variance-design",
    concept_label: "Masked variance design variables",
    columns: [
      {
        key: "source::demographics::SDMVSTRA",
        table: "demographics",
        column: "SDMVSTRA",
        roles: ["requested"],
        description: "2017-2018: Masked stratum · 2021-2023: Masked pseudo-stratum",
      },
      {
        key: "source::demographics::SDMVPSU",
        table: "demographics",
        column: "SDMVPSU",
        roles: ["requested"],
        description: "Masked primary sampling unit",
      },
    ],
  };
  return {
    ...value,
    view: {
      ...value.view,
      goal: "Compare adult diagnosed-diabetes prevalence by release.",
      cycles: ["2017-2018", "2021-2023"],
      warnings: ["2021-2023 used a redesigned sample and methods."],
      technical_details:
        '\nOutput grain is CYCLE and SEQN.\n2017-2018 demographics uses DEMO_J.\nInclude participants meeting "demographics"."age" >= 20. Treat <source> as text.',
      filters: [{ description: "Adults age 20 or older." }],
      selected_fields: value.view.concept_groups.flatMap((group) =>
        group.columns.map((column) => column.key),
      ),
    },
  };
}

describe("dataset plan presentation", () => {
  it("shows warnings, cycles and filters with the technical disclosure closed", () => {
    const value = pooledReview();
    render(<DbRagReview interrupt={value} onDecision={vi.fn()} />);

    expect(screen.getByText(value.view.goal)).toBeVisible();
    const summary = screen.getByText("Technical details", { selector: "summary" });
    const details = summary.closest("details");
    expect(details).not.toHaveAttribute("open");
    const exactDetail = screen.getByText(/Output grain is CYCLE/);
    expect(exactDetail).not.toBeVisible();
    expect(screen.getByText(/2017-2018.*2021-2023/, { selector: "p" })).toBeVisible();
    expect(screen.getByText(value.view.warnings[0])).toBeVisible();
    expect(screen.getByText("Adults age 20 or older.")).toBeVisible();

    // jsdom does not dispatch a native keyboard activation for summary.
    summary.focus();
    expect(summary).toHaveFocus();
    fireEvent.click(summary);
    expect(details).toHaveAttribute("open");
    expect(exactDetail).toBeVisible();
    expect(exactDetail.textContent).toBe(value.view.technical_details);
    expect(exactDetail.querySelector("source")).toBeNull();
    expect(screen.getByText(value.view.warnings[0])).toBeVisible();
    expect(screen.getByText("Adults age 20 or older.")).toBeVisible();
  });

  it("shows both field meanings and preserves selected keys through disclosure and navigation", () => {
    const value = pooledReview();
    const onDecision = vi.fn();
    render(<DbRagReview interrupt={value} onDecision={onDecision} />);

    const group = screen.getByRole("heading", { name: "Masked variance design variables" }).closest("article")!;
    const design = within(group);
    const stratum = design.getByRole("checkbox", { name: "demographics · SDMVSTRA" });
    const cluster = design.getByRole("checkbox", { name: "demographics · SDMVPSU" });
    expect(stratum.closest("label")).toHaveTextContent(value.view.concept_groups[0].columns[0].description!);
    expect(cluster.closest("label")).toHaveTextContent(value.view.concept_groups[0].columns[1].description!);
    fireEvent.click(stratum);
    fireEvent.click(screen.getByText("Technical details", { selector: "summary" }));
    expect(stratum).not.toBeChecked();
    expect(cluster).toBeChecked();

    fireEvent.click(screen.getByRole("button", { name: "Approve & continue" }));
    fireEvent.click(screen.getByRole("button", { name: "Previous concept" }));
    fireEvent.click(screen.getByRole("button", { name: "All concepts" }));
    fireEvent.click(screen.getByRole("button", { name: "Step by step" }));
    expect(screen.getByRole("checkbox", { name: "demographics · SDMVSTRA" })).not.toBeChecked();
    expect(screen.getByRole("checkbox", { name: "demographics · SDMVPSU" })).toBeChecked();
    fireEvent.click(screen.getByRole("button", { name: "All concepts" }));
    fireEvent.click(screen.getByRole("button", { name: "Approve plan and extract" }));
    expect(onDecision).toHaveBeenCalledWith({
      action: "approve",
      selected_column_keys: ["report::baseline::age", "source::demographics::SDMVPSU"],
    });
  });
});
