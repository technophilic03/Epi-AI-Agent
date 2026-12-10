import { useRef, useState, type FormEvent } from "react";
import "./feedback.css";

export interface FeedbackPayload { id: string; name: string; message: string }
export interface FeedbackResult { id: string; created_at: string }

interface FeedbackDraft { name: string; message: string; submission: FeedbackPayload | null }
// Retain an account's draft through AuthGate unmounts, only for this page's lifetime.
const drafts = new Map<string, FeedbackDraft>();

interface Props {
  submit: (payload: FeedbackPayload) => Promise<FeedbackResult>;
  initialName?: string;
  ownerId?: string;
}

export default function Feedback({ submit, initialName = "", ownerId = "local-user" }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const restored = drafts.get(ownerId);
  const pendingSubmission = useRef<FeedbackPayload | null>(restored?.submission ?? null);
  const submitting = useRef(false);
  const [name, setName] = useState(restored?.name ?? initialName);
  const [message, setMessage] = useState(restored?.message ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [sent, setSent] = useState(false);

  async function send(event: FormEvent) {
    event.preventDefault();
    if (submitting.current || !name.trim() || !message.trim()) return;
    const previous = pendingSubmission.current;
    const payload = previous?.name === name.trim() && previous.message === message.trim()
      ? previous : { id: crypto.randomUUID(), name: name.trim(), message: message.trim() };
    pendingSubmission.current = payload;
    drafts.set(ownerId, { name, message, submission: payload });
    submitting.current = true;
    setBusy(true);
    setError("");
    setSent(false);
    try {
      await submit(payload);
      setMessage("");
      pendingSubmission.current = null;
      const currentDraft = drafts.get(ownerId);
      if (currentDraft?.submission?.id === payload.id && currentDraft.name.trim() === payload.name
          && currentDraft.message.trim() === payload.message) drafts.delete(ownerId);
      setSent(true);
    } catch {
      setError("Feedback could not be sent. Your message is still here; please try again. If your session expired, sign in again.");
    } finally {
      submitting.current = false;
      setBusy(false);
    }
  }

  return <>
    <button ref={trigger} className="feedback-trigger" type="button" aria-haspopup="dialog"
      onClick={() => { setSent(false); dialog.current?.showModal(); }}>
      Feedback <svg aria-hidden="true" viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" strokeWidth="1.8">
        <rect x="3" y="5" width="18" height="14" rx="2" /><path d="m3 6 9 7 9-7" />
      </svg>
    </button>
    <dialog ref={dialog} className="feedback-dialog" aria-labelledby="support-feedback-title"
      onClose={() => trigger.current?.focus()}>
      <div className="feedback-heading">
        <h2 id="support-feedback-title">Send feedback</h2>
        <button type="button" aria-label="Close feedback" onClick={() => dialog.current?.close()}>×</button>
      </div>
      <form onSubmit={event => void send(event)} aria-busy={busy}>
        <label htmlFor="support-feedback-name">Name</label>
        <input id="support-feedback-name" autoComplete="name" required maxLength={120} value={name}
          disabled={busy} onChange={event => {
            setName(event.target.value); setSent(false);
            drafts.set(ownerId, { name: event.target.value, message, submission: pendingSubmission.current });
          }} />
        <label htmlFor="support-feedback-message">Feedback</label>
        <textarea id="support-feedback-message" rows={6} required maxLength={10000} value={message}
          placeholder="Tell us what happened and what you were trying to do."
          disabled={busy} onChange={event => {
            setMessage(event.target.value); setSent(false);
            drafts.set(ownerId, { name, message: event.target.value, submission: pendingSubmission.current });
          }} />
        {error ? <p className="feedback-error" role="alert">{error}</p> : null}
        {sent ? <p className="feedback-success" role="status">Thank you! Your feedback has been received.</p> : null}
        <button className="feedback-send" type="submit" disabled={busy || !name.trim() || !message.trim()}>
          {busy ? "Sending…" : "Send feedback"}
        </button>
      </form>
    </dialog>
  </>;
}
