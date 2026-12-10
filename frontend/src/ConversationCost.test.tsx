import "@testing-library/jest-dom/vitest";
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import ConversationCost from "./ConversationCost";
import type { ConversationCost as Cost } from "./types";

const cost: Cost = {
  currency: "USD", estimated_total_usd: 0.123456, model_cost_usd: 0.12,
  embedding_cost_usd: 0.003456, tracked_calls: 3, pending_calls: 0,
  unpriced_calls: 0, is_partial: false, tracking_started_at: "2026-11-23T12:00:00Z", message: null,
};

describe("ConversationCost", () => {
  it("shows a zero estimate for a new empty conversation", () => {
    render(<ConversationCost isNewConversation />);
    expect(screen.getByTestId("conversation-cost")).toHaveTextContent("Conversation cost (estimated)$0.0000");
  });
  it("formats the current USD estimate and explains its scope", () => {
    render(<ConversationCost cost={cost} />);
    expect(screen.getByTestId("conversation-cost")).toHaveTextContent("$0.1235");
    expect(screen.getByTestId("conversation-cost").getAttribute("title")).toMatch(/models.*titles.*vision.*embedding/i);
    expect(screen.getByTestId("conversation-cost").getAttribute("title")).toMatch(/infrastructure/i);
    expect(screen.getByTestId("conversation-cost").getAttribute("title")).toMatch(/web searches/i);
    expect(screen.getByTestId("conversation-cost").getAttribute("title")).toMatch(/before.*free/i);
  });
  it("keeps tiny positive costs visible", () => {
    render(<ConversationCost cost={{ ...cost, estimated_total_usd: 0.00000002 }} />);
    expect(screen.getByTestId("conversation-cost")).toHaveTextContent("$0.00000002");
  });
  it("makes missing usage visibly partial", () => {
    render(<ConversationCost cost={{ ...cost, is_partial: true, unpriced_calls: 1, message: "Earlier usage is unavailable." }} />);
    expect(screen.getByTestId("conversation-cost")).toHaveTextContent("Partial estimate");
    expect(screen.getByTestId("conversation-cost").getAttribute("title")).toContain("Earlier usage is unavailable.");
  });
  it.each([undefined, { ...cost, estimated_total_usd: null }, { ...cost, estimated_total_usd: Number.NaN }])("does not fabricate zero for unavailable usage", (value) => {
    render(<ConversationCost cost={value} />);
    expect(screen.getByTestId("conversation-cost")).toHaveTextContent("Cost unavailable");
    expect(screen.getByTestId("conversation-cost")).not.toHaveTextContent("$0.0000");
  });
  it("hides the prior total while a conversation loads", () => {
    render(<ConversationCost cost={cost} isLoading />);
    expect(screen.getByTestId("conversation-cost")).toHaveTextContent("Loading…");
    expect(screen.getByTestId("conversation-cost")).not.toHaveTextContent("$0.1235");
  });
  it("announces active updates and refresh failures without discarding the last total", () => {
    const { rerender } = render(<ConversationCost cost={cost} isUpdating />);
    expect(screen.getByTestId("conversation-cost")).toHaveTextContent("Updating…");
    expect(screen.getByTestId("conversation-cost")).toHaveAttribute("aria-live", "polite");
    rerender(<ConversationCost cost={cost} isUpdating refreshFailed />);
    expect(screen.getByTestId("conversation-cost")).toHaveTextContent("Update unavailable");
    expect(screen.getByTestId("conversation-cost")).toHaveTextContent("$0.1235");
  });
});
