import type { ConversationCost as Cost } from "./types";

interface Props {
  cost?: Cost | null;
  isNewConversation?: boolean;
  isLoading?: boolean;
  isUpdating?: boolean;
  refreshFailed?: boolean;
}

const SCOPE = "Estimated AI usage in USD for models, titles, vision, embeddings and web searches, before shared free allowances. " +
  "Excludes infrastructure, taxes and invoice adjustments. Unreported usage is excluded from partial estimates.";

function amountText(amount: number): string {
  if (amount > 0 && amount < 0.00005) {
    return amount < 0.00000001 ? "<$0.00000001" : `$${amount.toFixed(8)}`;
  }
  return `$${amount.toFixed(4)}`;
}

export default function ConversationCost({
  cost, isNewConversation = false, isLoading = false, isUpdating = false, refreshFailed = false,
}: Props) {
  const amount = isNewConversation ? 0 : cost?.estimated_total_usd;
  const available = typeof amount === "number" && Number.isFinite(amount) && amount >= 0;
  return (
    <div
      aria-atomic="true"
      aria-live="polite"
      className="conversation-cost"
      data-testid="conversation-cost"
      title={[SCOPE, cost?.message].filter(Boolean).join(" ")}
    >
      <span className="conversation-cost-label">Conversation cost (estimated)</span>
      <span className="conversation-cost-value">
        {isLoading ? "Loading…" : available ? amountText(amount) : "Cost unavailable"}
      </span>
      {!isLoading && cost?.is_partial && available ? <span>Partial estimate</span> : null}
      {!isLoading && refreshFailed ? <span>Update unavailable</span> :
        !isLoading && isUpdating ? <span>Updating…</span> : null}
    </div>
  );
}
