/** The small pieces every screen shares. */
import type { ReactNode } from "react";
import { ApiError } from "../api/client";

export function Panel({
  title,
  aside,
  children,
}: {
  title?: string;
  aside?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="rounded-lg border border-ink-800 bg-ink-900/60">
      {title && (
        <header className="flex items-center justify-between gap-3 border-b border-ink-800 px-4 py-3">
          <h2 className="text-sm font-semibold tracking-wide text-ink-200">{title}</h2>
          {aside}
        </header>
      )}
      <div className="p-4">{children}</div>
    </section>
  );
}

const TONES = {
  neutral: "border-ink-700 text-ink-400",
  good: "border-good/40 bg-good/10 text-good",
  warn: "border-warn/40 bg-warn/10 text-warn",
  bad: "border-bad/40 bg-bad/10 text-bad",
  signal: "border-signal/40 bg-signal/10 text-signal",
} as const;

export type Tone = keyof typeof TONES;

export function Badge({
  tone = "neutral",
  children,
  title,
}: {
  tone?: Tone;
  children: ReactNode;
  title?: string;
}) {
  return (
    <span
      title={title}
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 font-mono text-xs ${TONES[tone]}`}
    >
      {children}
    </span>
  );
}

export function Button({
  children,
  onClick,
  disabled,
  busy,
  tone = "signal",
  title,
  type = "button",
}: {
  children: ReactNode;
  onClick?: () => void;
  disabled?: boolean;
  busy?: boolean;
  tone?: "signal" | "good" | "bad" | "ghost";
  title?: string;
  type?: "button" | "submit";
}) {
  const styles = {
    signal: "bg-signal/15 text-signal border-signal/40 hover:bg-signal/25",
    good: "bg-good/15 text-good border-good/40 hover:bg-good/25",
    bad: "bg-bad/15 text-bad border-bad/40 hover:bg-bad/25",
    ghost: "border-ink-700 text-ink-400 hover:bg-ink-800",
  }[tone];

  return (
    <button
      type={type}
      title={title}
      onClick={onClick}
      disabled={disabled || busy}
      className={`rounded-md border px-3 py-1.5 text-sm font-medium transition disabled:cursor-not-allowed disabled:opacity-40 ${styles}`}
    >
      {busy ? "Working…" : children}
    </button>
  );
}

/**
 * Errors are rendered whole: the hint says what to do next and the request id is what a bug
 * report needs. Showing only the message throws both away.
 */
export function ErrorNote({ error }: { error: unknown }) {
  if (!error) return null;
  const api = error instanceof ApiError ? error : null;
  return (
    <div className="rounded-md border border-bad/40 bg-bad/10 p-3 text-sm">
      <p className="font-medium text-bad">
        {api ? `${api.body.code}: ${api.body.message}` : String(error)}
      </p>
      {api?.body.hint && <p className="mt-1 text-ink-400">{api.body.hint}</p>}
      {api?.body.request_id && (
        <p className="mt-1 font-mono text-xs text-ink-700">request {api.body.request_id}</p>
      )}
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <p className="py-6 text-center text-sm text-ink-700">{children}</p>;
}

export function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <label className="block">
      <span className="mb-1.5 block text-xs font-medium uppercase tracking-wider text-ink-400">
        {label}
      </span>
      {children}
    </label>
  );
}

export const inputClass =
  "w-full rounded-md border border-ink-700 bg-ink-950 px-3 py-2 text-sm text-ink-200 placeholder:text-ink-700";

export function severityTone(severity: string): Tone {
  return severity === "high" ? "bad" : severity === "medium" ? "warn" : "neutral";
}
