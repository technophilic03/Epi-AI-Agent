import "@testing-library/jest-dom/vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import Feedback from "./Feedback";

beforeEach(() => {
  HTMLDialogElement.prototype.showModal = function () { this.setAttribute("open", ""); };
  HTMLDialogElement.prototype.close = function () { this.removeAttribute("open"); this.dispatchEvent(new Event("close")); };
});
afterEach(cleanup);

it("opens a two-field form and submits without asking for email", async () => {
  const submit = vi.fn().mockResolvedValue({ id: "saved", created_at: "now" });
  render(<Feedback submit={submit} initialName="Jane" />);
  fireEvent.click(screen.getByRole("button", { name: "Feedback" }));
  expect(screen.getAllByRole("textbox")).toHaveLength(2);
  expect(screen.queryByLabelText(/email/i)).toBeNull();
  expect(screen.getByLabelText("Name")).toHaveValue("Jane");
  const send = screen.getByRole("button", { name: "Send feedback" });
  expect(send).toBeDisabled();
  fireEvent.change(screen.getByLabelText("Feedback"), { target: { value: " Upload fails " } });
  fireEvent.click(send);
  await screen.findByRole("status");
  expect(submit).toHaveBeenCalledWith({ id: expect.any(String), name: "Jane", message: "Upload fails" });
  expect(screen.getByRole("status")).toHaveTextContent("Thank you");
  expect(screen.getByLabelText("Feedback")).toHaveValue("");
});

it("keeps entered text and the same submission ID for a retry", async () => {
  const submit = vi.fn().mockRejectedValueOnce(new Error("offline")).mockResolvedValue({ id: "saved", created_at: "now" });
  render(<Feedback submit={submit} />);
  fireEvent.click(screen.getByRole("button", { name: "Feedback" }));
  fireEvent.change(screen.getByLabelText("Name"), { target: { value: "Jane" } });
  fireEvent.change(screen.getByLabelText("Feedback"), { target: { value: "Problem" } });
  fireEvent.click(screen.getByRole("button", { name: "Send feedback" }));
  await screen.findByRole("alert");
  expect(screen.getByLabelText("Feedback")).toHaveValue("Problem");
  fireEvent.click(screen.getByRole("button", { name: "Send feedback" }));
  await waitFor(() => expect(submit).toHaveBeenCalledTimes(2));
  expect(submit.mock.calls[0][0]).toEqual(submit.mock.calls[1][0]);
});

it("closes without discarding a draft", () => {
  render(<Feedback submit={vi.fn()} />);
  fireEvent.click(screen.getByRole("button", { name: "Feedback" }));
  fireEvent.change(screen.getByLabelText("Feedback"), { target: { value: "Draft" } });
  fireEvent.click(screen.getByRole("button", { name: "Close feedback" }));
  expect(screen.queryByRole("dialog")).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Feedback" }));
  expect(screen.getByLabelText("Feedback")).toHaveValue("Draft");
});

it("restores a draft and retry ID for the same account after session expiry", async () => {
  const submit = vi.fn().mockRejectedValueOnce(new Error("Session expired")).mockResolvedValue({ id: "saved", created_at: "now" });
  const first = render(<Feedback submit={submit} ownerId="expiry-account" />);
  fireEvent.click(screen.getByRole("button", { name: "Feedback" }));
  fireEvent.change(screen.getByLabelText("Name"), { target: { value: "Jane" } });
  fireEvent.change(screen.getByLabelText("Feedback"), { target: { value: "My draft" } });
  fireEvent.click(screen.getByRole("button", { name: "Send feedback" }));
  await screen.findByRole("alert");
  first.unmount();
  const other = render(<Feedback submit={submit} ownerId="other-account" />);
  fireEvent.click(screen.getByRole("button", { name: "Feedback" }));
  expect(screen.getByLabelText("Feedback")).toHaveValue("");
  other.unmount();
  render(<Feedback submit={submit} ownerId="expiry-account" />);
  fireEvent.click(screen.getByRole("button", { name: "Feedback" }));
  expect(screen.getByLabelText("Name")).toHaveValue("Jane");
  expect(screen.getByLabelText("Feedback")).toHaveValue("My draft");
  fireEvent.click(screen.getByRole("button", { name: "Send feedback" }));
  await screen.findByRole("status");
  expect(submit.mock.calls[0][0]).toEqual(submit.mock.calls[1][0]);
});

it("keeps a newer draft when an old unmounted request succeeds", async () => {
  let resolve!: (value: { id: string; created_at: string }) => void;
  const pending = new Promise<{ id: string; created_at: string }>(done => { resolve = done; });
  const submit = vi.fn(() => pending);
  const first = render(<Feedback submit={submit} ownerId="race-account" initialName="Jane" />);
  fireEvent.click(screen.getByRole("button", { name: "Feedback" }));
  fireEvent.change(screen.getByLabelText("Feedback"), { target: { value: "Old draft" } });
  fireEvent.click(screen.getByRole("button", { name: "Send feedback" }));
  first.unmount();
  const second = render(<Feedback submit={submit} ownerId="race-account" />);
  fireEvent.click(screen.getByRole("button", { name: "Feedback" }));
  fireEvent.change(screen.getByLabelText("Feedback"), { target: { value: "New draft" } });
  resolve({ id: "saved", created_at: "now" });
  await pending;
  second.unmount();
  render(<Feedback submit={submit} ownerId="race-account" />);
  fireEvent.click(screen.getByRole("button", { name: "Feedback" }));
  expect(screen.getByLabelText("Feedback")).toHaveValue("New draft");
});
