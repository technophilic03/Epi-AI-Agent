import "@testing-library/jest-dom/vitest";
import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import ConversationMessage from "./ConversationMessage";

describe("ConversationMessage", () => {
  const fetchAttachmentBlob = () => Promise.resolve(new Blob(["attachment"]));

  it("marks user and assistant messages with distinct role classes", () => {
    const { rerender } = render(
      <ConversationMessage
        fetchAttachmentBlob={fetchAttachmentBlob}
        message={{
          id: "user-1",
          role: "user",
          text: "who are you",
        }}
      />,
    );

    expect(screen.getByText("who are you").closest("li")).toHaveClass(
      "message-user",
    );

    rerender(
      <ConversationMessage
        fetchAttachmentBlob={fetchAttachmentBlob}
        message={{
          id: "assistant-1",
          role: "assistant",
          text: "I can help with RePORT datasets.",
        }}
      />,
    );

    expect(screen.getByText("I can help with RePORT datasets.").closest("li"))
      .toHaveClass("message-assistant");
  });

  it("marks a retained cancelled user message without hiding its content", () => {
    render(
      <ConversationMessage
        fetchAttachmentBlob={fetchAttachmentBlob}
        message={{
          id: "user-cancelled",
          role: "user",
          text: "Analyze the attached cohort",
          status: "cancelled",
        }}
      />,
    );

    expect(screen.getByText("Analyze the attached cohort")).toBeInTheDocument();
    expect(screen.getByText("Cancelled")).toHaveAttribute(
      "aria-label",
      "Message status: Cancelled",
    );
    expect(screen.getByText("Cancelled")).toHaveClass("message-status-cancelled");
    expect(screen.getByText("Analyze the attached cohort").closest("li"))
      .toHaveClass("message-cancelled");
  });

  it.each(["user", "assistant"] as const)(
    "uses the bounded layout contract for %s messages",
    (role) => {
      render(
        <ConversationMessage
          fetchAttachmentBlob={fetchAttachmentBlob}
          message={{ id: `${role}-bounded`, role, text: "Long output" }}
        />,
      );

      expect(screen.getByText("Long output").closest("li")).toHaveClass(
        "message-bounded",
      );
      expect(screen.getByText("Long output").closest(".message-bubble"))
        .toHaveClass("message-bubble-bounded");
    },
  );

  it("renders markdown bullets and inline code in assistant text", () => {
    render(
      <ConversationMessage
        fetchAttachmentBlob={fetchAttachmentBlob}
        message={{
          id: "assistant-1",
          role: "assistant",
          text: "Included columns:\n- Dataset ID: `subset-1`\n- Row count: 362",
        }}
      />,
    );

    expect(screen.getByText("Included columns:")).toBeInTheDocument();
    expect(screen.getByRole("list")).toBeInTheDocument();
    expect(screen.getByText("subset-1")).toHaveClass("inline-code");
    expect(screen.getByText(/Row count:/)).toBeInTheDocument();
  });

  it("renders web search citations as safe clickable source links", () => {
    render(<ConversationMessage fetchAttachmentBlob={fetchAttachmentBlob} message={{
      id: "search-citation", role: "assistant",
      text: "EFetch retrieves records. [Official NCBI E-utilities documentation](https://www.ncbi.nlm.nih.gov/books/NBK25499/).",
    }} />);
    const link = screen.getByRole("link", { name: "Official NCBI E-utilities documentation" });
    expect(link).toHaveAttribute("href", "https://www.ncbi.nlm.nih.gov/books/NBK25499/");
    expect(link).toHaveAttribute("target", "_blank");
    expect(link).toHaveAttribute("rel", "noopener noreferrer");
  });

  it("keeps unsafe links and code examples inert", () => {
    render(<ConversationMessage fetchAttachmentBlob={fetchAttachmentBlob} message={{
      id: "unsafe-links", role: "assistant",
      text: "[Unsafe](javascript:alert(1)) [Data](data:text/html,hello) [Credentials](https://name:password@example.com/) `[Code](https://example.com/)`",
    }} />);
    expect(screen.queryByRole("link")).not.toBeInTheDocument();
    expect(screen.getByText("[Code](https://example.com/)")).toHaveClass("inline-code");
  });

  it("preserves parentheses and query parameters in source URLs", () => {
    render(<ConversationMessage fetchAttachmentBlob={fetchAttachmentBlob} message={{
      id: "source-parentheses", role: "assistant",
      text: "[Source](https://example.com/Epidemiology_(science)?a=1&b=2).",
    }} />);
    expect(screen.getByRole("link", { name: "Source" })).toHaveAttribute("href", "https://example.com/Epidemiology_(science)?a=1&b=2");
  });

  it("renders plain PubMed URLs without surrounding sentence punctuation", () => {
    render(<ConversationMessage fetchAttachmentBlob={fetchAttachmentBlob} message={{
      id: "pubmed-plain-url", role: "assistant",
      text: "PubMed: https://pubmed.ncbi.nlm.nih.gov/19304878/. More: (https://example.com/Epidemiology_(science)?a=1&b=2).",
    }} />);
    expect(screen.getByRole("link", { name: "https://pubmed.ncbi.nlm.nih.gov/19304878/" }))
      .toHaveAttribute("href", "https://pubmed.ncbi.nlm.nih.gov/19304878/");
    expect(screen.getByRole("link", { name: "https://example.com/Epidemiology_(science)?a=1&b=2" }))
      .toHaveAttribute("href", "https://example.com/Epidemiology_(science)?a=1&b=2");
  });

  it("keeps plain URL credentials and code examples inert", () => {
    render(<ConversationMessage fetchAttachmentBlob={fetchAttachmentBlob} message={{
      id: "unsafe-plain-url", role: "assistant",
      text: "https://name:password@example.com/ `https://example.com/code`\n```text\nhttps://example.com/fenced\n```",
    }} />);
    expect(screen.queryByRole("link")).not.toBeInTheDocument();
  });

  it("renders numbered population clarification choices on separate lines", () => {
    render(
      <ConversationMessage
        fetchAttachmentBlob={fetchAttachmentBlob}
        message={{
          id: "assistant-1",
          role: "assistant",
          text: [
            "This database contains both index cases and household contacts. Which population should this extraction use?",
            "1. index cases (Cohort A / active pulmonary TB)",
            "2. household contacts (Cohort B / contacts, including progressors)",
          ].join("\n"),
        }}
      />,
    );

    expect(
      screen.getByText(
        "This database contains both index cases and household contacts. Which population should this extraction use?",
      ),
    ).toBeInTheDocument();
    const choices = screen.getByRole("list");
    expect(choices).toHaveTextContent(
      "index cases (Cohort A / active pulmonary TB)",
    );
    expect(within(choices).getAllByRole("listitem")).toHaveLength(2);
    expect(
      screen.getByText(
        "household contacts (Cohort B / contacts, including progressors)",
      ),
    ).toBeInTheDocument();
  });

  it("renders shared display-history markdown blocks", () => {
    render(
      <ConversationMessage
        fetchAttachmentBlob={fetchAttachmentBlob}
        message={{
          id: "assistant-1",
          role: "assistant",
          text: [
            "### Dataset summary",
            "The **population cohort** was applied.",
            "",
            "| Column | Purpose |",
            "| --- | --- |",
            "| FOA_CHAOUT | Outcome status |",
          ].join("\n"),
        }}
      />,
    );

    expect(
      screen.getByRole("heading", { level: 3, name: "Dataset summary" }),
    ).toBeInTheDocument();
    expect(screen.getByText("population cohort").tagName).toBe("STRONG");
    const table = screen.getByRole("table");
    expect(within(table).getByRole("columnheader", { name: "Column" }))
      .toBeInTheDocument();
    expect(within(table).getByRole("cell", { name: "Outcome status" }))
      .toBeInTheDocument();
  });

  it("typesets the standard normal PDF and CDF in inline and display math", async () => {
    const { container } = render(
      <ConversationMessage
        fetchAttachmentBlob={fetchAttachmentBlob}
        message={{
          id: "assistant-normal",
          role: "assistant",
          text: [
            "For \\(Z \\sim \\mathcal{N}(0,1)\\):",
            "",
            "\\[ f_Z(z)=\\frac{1}{\\sqrt{2\\pi}}\\exp\\left(-\\frac{z^2}{2}\\right) \\]",
            "",
            "\\[ \\Phi(z)=\\int_{-\\infty}^{z} \\frac{1}{\\sqrt{2\\pi}} \\exp\\left(-\\frac{u^2}{2}\\right)\\,du \\]",
          ].join("\n"),
        }}
      />,
    );

    await waitFor(() => {
      expect(container.querySelectorAll(".katex").length).toBeGreaterThanOrEqual(3);
    });
    expect(container.querySelectorAll(".katex-display")).toHaveLength(2);
    expect(container.querySelector(".message-body")).toHaveTextContent("For");
  });

  it("supports all configured math delimiters and leaves literal dollars readable", async () => {
    const { container } = render(
      <ConversationMessage
        fetchAttachmentBlob={fetchAttachmentBlob}
        message={{
          id: "assistant-delimiters",
          role: "assistant",
          text: [
            "Inline \\(x^2\\) and $y^2$.",
            "",
            "\\[x+y\\]",
            "",
            "$$x-y$$",
            "",
            "The visit costs $15.",
          ].join("\n"),
        }}
      />,
    );

    await waitFor(() => {
      expect(container.querySelectorAll(".katex")).toHaveLength(4);
    });
    expect(container.querySelectorAll(".katex-display")).toHaveLength(2);
    expect(container).toHaveTextContent("$15");
  });

  it("leaves an escaped dollar sign as ordinary text", async () => {
    const { container } = render(
      <ConversationMessage
        fetchAttachmentBlob={fetchAttachmentBlob}
        message={{
          id: "assistant-escaped-dollar",
          role: "assistant",
          text: "The visit costs \\$15.",
        }}
      />,
    );

    await waitFor(() => {
      expect(container.querySelector(".message-body"))
        .toHaveTextContent("The visit costs $15.");
    });
    expect(container.querySelector(".message-body"))
      .not.toHaveTextContent("\\$15");
    expect(container.querySelector(".katex")).toBeNull();
  });

  it("does not crash on malformed math or typeset fenced code", async () => {
    const { container } = render(
      <ConversationMessage
        fetchAttachmentBlob={fetchAttachmentBlob}
        message={{
          id: "assistant-protected-math",
          role: "assistant",
          text: [
            "Before \\(\\frac{1}{\\) after.",
            "",
            "```text",
            "\\[not rendered\\]",
            "```",
          ].join("\n"),
        }}
      />,
    );

    await waitFor(() => expect(container).toHaveTextContent("after"));
    expect(container).toHaveTextContent("frac");
    const code = container.querySelector(".code-block code");
    expect(code).toHaveTextContent("\\[not rendered\\]");
    expect(code?.querySelector(".katex")).toBeNull();
  });

  it("typesets DB-RAG details while preserving SQL as code", async () => {
    const { container } = render(
      <ConversationMessage
        fetchAttachmentBlob={fetchAttachmentBlob}
        message={{
          id: "assistant-db-rag-math",
          role: "assistant",
          text: [
            "Dataset `subset-1` was created with 2 rows.",
            "Estimated effect: \\(HR=1.5\\).",
            "SQL used:",
            "```sql",
            "SELECT '\\\\(not_math\\\\)' AS expression",
            "```",
          ].join("\n"),
        }}
      />,
    );

    await waitFor(() => {
      expect(container.querySelector(".db-rag-result-summary .katex"))
        .toBeInTheDocument();
    });
    const sql = container.querySelector(".code-block code");
    expect(sql).toHaveTextContent("not_math");
    expect(sql?.querySelector(".katex")).toBeNull();
  });

  it("renders hover message actions with a timestamp and copy control but no edit action", async () => {
    const originalClipboard = navigator.clipboard;
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: { writeText: vi.fn().mockResolvedValue(undefined) },
    });

    render(
      <ConversationMessage
        fetchAttachmentBlob={fetchAttachmentBlob}
        message={{
          id: "user-1",
          role: "user",
          text: "lets proceed",
          created_at: "2026-07-02T20:54:00Z",
        }}
      />,
    );

    const timestamp = screen.getByLabelText("Message timestamp");
    expect(timestamp).toHaveAttribute("datetime", "2026-07-02T20:54:00Z");
    expect(timestamp.textContent).toMatch(/\d/);
    expect(screen.queryByRole("button", { name: /edit/i })).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Copy message" }));
    await waitFor(() => {
      expect(navigator.clipboard.writeText).toHaveBeenCalledWith("lets proceed");
    });
    expect(
      await screen.findByRole("button", { name: "Message copied" }),
    ).toBeInTheDocument();

    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: originalClipboard,
    });
  });

  it.each(["user", "assistant"] as const)(
    "shows a check mark after copying a %s message",
    async (role) => {
      const originalClipboard = navigator.clipboard;
      Object.defineProperty(navigator, "clipboard", {
        configurable: true,
        value: { writeText: vi.fn().mockResolvedValue(undefined) },
      });

      render(
        <ConversationMessage
          fetchAttachmentBlob={fetchAttachmentBlob}
          message={{
            id: `${role}-1`,
            role,
            text: `${role} message`,
          }}
        />,
      );

      fireEvent.click(screen.getByRole("button", { name: "Copy message" }));

      await waitFor(() => {
        expect(screen.getByRole("button", { name: "Message copied" }))
          .toHaveClass("message-copy-button-copied");
      });
      expect(screen.getByTestId("message-copy-checkmark")).toBeInTheDocument();

      Object.defineProperty(navigator, "clipboard", {
        configurable: true,
        value: originalClipboard,
      });
    },
  );

  it("renders SQL in a code block with a copy button", async () => {
    const originalClipboard = navigator.clipboard;
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: { writeText: vi.fn().mockResolvedValue(undefined) },
    });

    render(
      <ConversationMessage
        fetchAttachmentBlob={fetchAttachmentBlob}
        message={{
          id: "assistant-1",
          role: "assistant",
          text: "SQL used:\n```sql\nSELECT 1;\n```",
        }}
      />,
    );

    expect(screen.getByText("SELECT 1;")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Copy SQL" }));
    await waitFor(() => {
      expect(navigator.clipboard.writeText).toHaveBeenCalledWith("SELECT 1;");
    });
    expect(screen.getByRole("button", { name: "Copied" })).toBeInTheDocument();

    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: originalClipboard,
    });
  });

  it("renders Python in a code block with a language-specific copy button", async () => {
    const originalClipboard = navigator.clipboard;
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: { writeText: vi.fn().mockResolvedValue(undefined) },
    });

    render(
      <ConversationMessage
        fetchAttachmentBlob={fetchAttachmentBlob}
        message={{
          id: "assistant-1",
          role: "assistant",
          text: "Python code:\n```python\nprint('subset ready')\n```",
        }}
      />,
    );

    expect(screen.getByText("Python code:")).toBeInTheDocument();
    expect(screen.getByText("print('subset ready')")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Copy Python" }));
    await waitFor(() => {
      expect(navigator.clipboard.writeText).toHaveBeenCalledWith(
        "print('subset ready')",
      );
    });

    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: originalClipboard,
    });
  });

  it("renders DB-RAG dataset completion concisely with collapsed SQL details", () => {
    render(
      <ConversationMessage
        fetchAttachmentBlob={fetchAttachmentBlob}
        message={{
          id: "assistant-1",
          role: "assistant",
          text: [
            "Read-only SQL execution completed with 2 result row(s). Dataset `dataset-art-1` was created with 2 rows.",
            "",
            "Included columns:",
            "- Analysis columns: `Form 2A.IC_AGE`",
            "",
            "SQL used:",
            "```sql",
            "select IC_AGE from \"Form 2A\"",
            "```",
          ].join("\n"),
        }}
      />,
    );

    expect(screen.getByText("dataset-art-1")).toHaveClass("inline-code");
    expect(screen.getByText(/Preview or download/)).toBeInTheDocument();
    const details = screen
      .getByText("SQL and selection details")
      .closest("details");
    expect(details).not.toHaveAttribute("open");
    expect(screen.getByText("SQL used")).toBeInTheDocument();
    expect(screen.getByText('select IC_AGE from "Form 2A"')).toBeInTheDocument();
  });

  it("renders a collapsed clarification trace below a final assistant response", () => {
    render(
      <ConversationMessage
        fetchAttachmentBlob={fetchAttachmentBlob}
        message={{
          id: "assistant-final",
          role: "assistant",
          text: "The dataset is ready.",
          clarifications: [
            {
              interrupt_id: "clarification-1",
              question: "Which visit should be used?",
              reason: "The request did not specify a time point.",
              answer: "Use the 12-month visit.",
            },
          ],
        }}
      />,
    );

    const trace = screen.getByText("Clarification trace").closest("details");
    expect(trace).not.toHaveAttribute("open");

    fireEvent.click(screen.getByText("Clarification trace"));

    expect(trace).toHaveAttribute("open");
    expect(screen.getByText("Use the 12-month visit.")).toBeInTheDocument();
  });

  it("renders an approved figure attachment with an authenticated download", async () => {
    Object.defineProperty(URL, "createObjectURL", {
      configurable: true,
      value: vi.fn(() => "blob:conversation-figure"),
    });
    Object.defineProperty(URL, "revokeObjectURL", {
      configurable: true,
      value: vi.fn(),
    });
    const fetchAttachmentBlob = vi.fn().mockResolvedValue(new Blob(["figure"]));
    render(
      <ConversationMessage
        fetchAttachmentBlob={fetchAttachmentBlob}
        message={{
          id: "assistant-1",
          role: "assistant",
          text: "Approved analysis output.",
          attachments: [
            {
              id: "figure-1",
              kind: "figure",
              label: "Figure generated by approved final output.",
              filename: "",
              mime: "image/png",
              byte_size: null,
              relationship: "output",
              origin_message_id: null,
            },
          ],
        }}
      />,
    );

    const figure = await screen.findByRole("img", {
      name: "Figure generated by approved final output.",
    });
    expect(figure).toHaveAttribute("src", "blob:conversation-figure");
    expect(figure.closest(".message-bubble")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Download figure" })).toBeInTheDocument();
  });

  it("groups reused files and gives the originating message a stable target", () => {
    render(
      <ConversationMessage
        fetchAttachmentBlob={fetchAttachmentBlob}
        message={{
          id: "assistant-2",
          role: "assistant",
          text: "I used the uploaded protocol.",
          attachments: [
            {
              id: "attachment-pdf",
              kind: "document",
              label: "protocol.pdf",
              filename: "protocol.pdf",
              mime: "application/pdf",
              byte_size: 2048,
              relationship: "used",
              origin_message_id: "user-1",
            },
          ],
        }}
      />,
    );

    expect(screen.getByRole("listitem")).toHaveAttribute(
      "id",
      "message-assistant-2",
    );
    expect(screen.getByRole("heading", { name: "Used files" }))
      .toBeInTheDocument();
    expect(screen.getByRole("link", { name: "protocol.pdf" })).toHaveAttribute(
      "href",
      "#message-user-1",
    );
  });
});
