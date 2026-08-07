/**
 * Cited retrieval.
 *
 * There is no generated prose here, and that is the design. The brief asks for answers with
 * verifiable citations; a summary written by a model over these chunks would be one more
 * thing to check, so the chunks *are* the answer. Every card names its file and its exact
 * span, and expands to the text that span points at — a citation you cannot open is a
 * claim, not evidence.
 */
import { useState } from "react";
import { api } from "../api/client";
import {
  Badge,
  Button,
  Empty,
  ErrorNote,
  Field,
  inputClass,
  Panel,
  severityTone,
} from "../components/primitives";
import type { Answer, Citation, Collection } from "../types";

const EXAMPLES = [
  "How must a public function handle empty input?",
  "What does the handbook say about error messages?",
  "Which limits does the sandbox enforce?",
];

export function Ask() {
  const [question, setQuestion] = useState("");
  const [collection, setCollection] = useState<Collection | "">("");
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);

  async function ask(text: string) {
    if (!text.trim()) return;
    setBusy(true);
    setError(null);
    try {
      setAnswer(await api.ask({ question: text, collection: collection || null }));
    } catch (caught) {
      setError(caught);
      setAnswer(null);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-5">
      <Panel title="Ask the corpus">
        <form
          className="space-y-3"
          onSubmit={(event) => {
            event.preventDefault();
            void ask(question);
          }}
        >
          <Field label="Question">
            <input
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              placeholder="How must a public function handle empty input?"
              maxLength={2000}
              className={inputClass}
            />
          </Field>
          <div className="flex flex-wrap items-end gap-3">
            <div className="w-56">
              <Field label="Scope">
                <select
                  value={collection}
                  onChange={(event) => setCollection(event.target.value as Collection | "")}
                  className={inputClass}
                >
                  <option value="">everything</option>
                  <option value="docs">docs only</option>
                  <option value="repo">repo only</option>
                </select>
              </Field>
            </div>
            <Button type="submit" busy={busy} disabled={!question.trim()}>
              Search
            </Button>
          </div>
        </form>

        <div className="mt-4 flex flex-wrap gap-2">
          {EXAMPLES.map((example) => (
            <button
              key={example}
              onClick={() => {
                setQuestion(example);
                void ask(example);
              }}
              className="rounded-full border border-ink-800 px-3 py-1 text-xs text-ink-400 hover:border-ink-700 hover:text-ink-200"
            >
              {example}
            </button>
          ))}
        </div>

        <div className="mt-3">
          <ErrorNote error={error} />
        </div>
      </Panel>

      {answer && (
        <Panel
          title={`${answer.citations.length} cited passage${answer.citations.length === 1 ? "" : "s"}`}
          aside={
            answer.quarantined_count > 0 && (
              <Badge tone="warn">{answer.quarantined_count} withheld</Badge>
            )
          }
        >
          {answer.notice && (
            <div className="mb-4 rounded-md border border-warn/40 bg-warn/10 p-3 text-sm text-warn">
              {answer.notice}
              {/* Filenames render as a list rather than inside the sentence. The server used
                  to interpolate them into the notice, which put a hostile document's own
                  heading into prose a model reads as instruction. */}
              {(answer.quarantined_sources ?? []).length > 0 && (
                <ul className="mt-2 list-disc pl-5 font-mono text-xs">
                  {(answer.quarantined_sources ?? []).map((source) => (
                    <li key={source} className="break-all">
                      {source}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}
          {answer.citations.length === 0 ? (
            <Empty>Nothing in the corpus matched.</Empty>
          ) : (
            <ol className="space-y-3">
              {answer.citations.map((citation, index) => (
                <CitationCard key={citation.chunk_id} citation={citation} rank={index + 1} />
              ))}
            </ol>
          )}
        </Panel>
      )}
    </div>
  );
}

function CitationCard({ citation, rank }: { citation: Citation; rank: number }) {
  const [open, setOpen] = useState(rank === 1);
  return (
    <li className="rounded-md border border-ink-800 bg-ink-950">
      <button
        onClick={() => setOpen(!open)}
        aria-expanded={open}
        className="flex w-full items-center justify-between gap-3 px-3 py-2 text-left"
      >
        <span className="flex min-w-0 items-center gap-2">
          <span className="font-mono text-xs text-ink-700">{rank}</span>
          <span className="truncate font-mono text-sm text-signal">{citation.citation}</span>
        </span>
        <span className="flex shrink-0 items-center gap-2">
          {citation.injection_severity !== "low" && (
            <Badge tone={severityTone(citation.injection_severity)}>
              {citation.injection_severity}
            </Badge>
          )}
          <span className="font-mono text-xs text-ink-700">{citation.score.toFixed(3)}</span>
          <span className="text-ink-700">{open ? "−" : "+"}</span>
        </span>
      </button>
      {open && (
        <pre className="overflow-x-auto whitespace-pre-wrap border-t border-ink-800 px-3 py-3 font-mono text-xs leading-relaxed text-ink-400">
          {citation.text}
        </pre>
      )}
    </li>
  );
}
