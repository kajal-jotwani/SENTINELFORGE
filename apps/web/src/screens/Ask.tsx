/**
 * Cited retrieval, led by an answer rather than by a list of chunks.
 *
 * The screen used to open with six expanded result cards, which is the retrieval layer's
 * output rather than a reader's. Now the highest-ranked passage is rendered as the answer,
 * attributed, with everything else folded behind a count.
 *
 * **The answer is quoted, never generated, and the screen says so.** The deployed provider is
 * `deterministic` — there is no model to synthesise across passages, and prose assembled from
 * fragments by a rules engine would be exactly the fabrication this project refuses elsewhere.
 * Leading with the source passage is the honest version of "answer the question": readable
 * immediately, and every word of it is in a file you can open.
 *
 * History is per-session and lives in this component. The free tier has no persistent disk,
 * and a "your questions" list that silently emptied on restart would be worse than none.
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

type Turn = { question: string; answer: Answer };

/** The lead passage, trimmed to something a person reads rather than scans. */
function lead(text: string, sentences = 3): string {
  const body = text.trim().replace(/\s*\n\s*/g, " ");
  const parts = body.split(/(?<=[.!?])\s+/);
  const taken = parts.slice(0, sentences).join(" ");
  return taken.length < body.length ? `${taken}` : body;
}

export function Ask() {
  const [question, setQuestion] = useState("");
  const [collection, setCollection] = useState<Collection | "">("");
  const [history, setHistory] = useState<Turn[]>([]);
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);

  const current = history[0] ?? null;

  async function ask(text: string) {
    if (!text.trim() || busy) return;
    setBusy(true);
    setError(null);
    try {
      const answer = await api.ask({ question: text, collection: collection || null });
      // Newest first, and the same question asked twice replaces its earlier turn rather
      // than stacking a duplicate.
      setHistory((previous) => [
        { question: text, answer },
        ...previous.filter((turn) => turn.question !== text),
      ]);
      setQuestion("");
    } catch (caught) {
      setError(caught);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="grid gap-5 lg:grid-cols-[1fr_260px] lg:items-start">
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
                <Field label="Search in">
                  <select
                    value={collection}
                    onChange={(event) => setCollection(event.target.value as Collection | "")}
                    className={inputClass}
                  >
                    <option value="">everything</option>
                    <option value="docs">documents only</option>
                    <option value="repo">code only</option>
                  </select>
                </Field>
              </div>
              <Button type="submit" busy={busy} disabled={!question.trim()}>
                Ask
              </Button>
            </div>
          </form>

          {history.length === 0 && (
            <div className="mt-4 flex flex-wrap gap-2">
              {EXAMPLES.map((example) => (
                <button
                  key={example}
                  onClick={() => void ask(example)}
                  className="rounded-full border border-ink-800 px-3 py-1 text-xs text-ink-400 hover:border-ink-700 hover:text-ink-200"
                >
                  {example}
                </button>
              ))}
            </div>
          )}

          <div className="mt-3">
            <ErrorNote error={error} />
          </div>
        </Panel>

        {current && <Result turn={current} />}
      </div>

      <History
        history={history}
        onPick={(text) => void ask(text)}
        onClear={() => setHistory([])}
      />
    </div>
  );
}

function Result({ turn }: { turn: Turn }) {
  const { question, answer } = turn;
  const [best, ...rest] = answer.citations;

  if (!best) {
    return (
      <Panel title="No answer">
        <Empty>
          Nothing in the corpus matched that question. Try the Ingest screen to add a document.
        </Empty>
      </Panel>
    );
  }

  return (
    <div className="space-y-4">
      <Panel
        title="Answer"
        aside={
          <span className="text-xs text-ink-700">
            from {answer.citations.length} passage{answer.citations.length === 1 ? "" : "s"}
          </span>
        }
      >
        <p className="mb-3 text-xs uppercase tracking-wider text-ink-700">{question}</p>

        <p className="text-[15px] leading-relaxed text-ink-200">{lead(best.text)}</p>

        <p className="mt-3 font-mono text-xs text-signal">{best.citation}</p>

        <p className="mt-4 border-t border-ink-800 pt-3 text-xs leading-relaxed text-ink-700">
          Quoted from the source, not generated. This deployment runs no language model, so
          nothing here is written for you — a paragraph assembled from fragments would be one
          more claim to check. With a model provider configured, this becomes a synthesis
          across the passages below, each sentence carrying the citation it came from.
        </p>

        {answer.notice && (
          <div className="mt-4 rounded-md border border-warn/40 bg-warn/10 p-3 text-xs text-warn">
            {answer.notice}
            {(answer.quarantined_sources ?? []).length > 0 && (
              <ul className="mt-2 list-disc pl-5 font-mono">
                {(answer.quarantined_sources ?? []).map((source) => (
                  <li key={source} className="break-all">
                    {source}
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}
      </Panel>

      <Sources best={best} rest={rest} />
    </div>
  );
}

function Sources({ best, rest }: { best: Citation; rest: Citation[] }) {
  const [open, setOpen] = useState(false);
  const all = [best, ...rest];

  return (
    <Panel
      title={`${all.length} source${all.length === 1 ? "" : "s"}`}
      aside={
        <button
          onClick={() => setOpen(!open)}
          className="text-xs text-ink-400 hover:text-ink-200"
        >
          {open ? "hide" : "show all"}
        </button>
      }
    >
      {!open ? (
        <ul className="space-y-1.5">
          {all.map((citation, index) => (
            <li key={citation.chunk_id} className="flex items-center gap-2 text-sm">
              <span className="w-4 shrink-0 font-mono text-xs text-ink-700">{index + 1}</span>
              <span className="truncate font-mono text-signal">{citation.citation}</span>
              {citation.injection_severity !== "low" && (
                <Badge tone={severityTone(citation.injection_severity)}>
                  {citation.injection_severity}
                </Badge>
              )}
              <span className="ml-auto shrink-0 font-mono text-xs text-ink-700">
                {citation.score.toFixed(3)}
              </span>
            </li>
          ))}
        </ul>
      ) : (
        <ol className="space-y-3">
          {all.map((citation, index) => (
            <CitationCard key={citation.chunk_id} citation={citation} rank={index + 1} />
          ))}
        </ol>
      )}
      <p className="mt-3 text-xs text-ink-700">
        Scores are Reciprocal Rank Fusion, not similarity: a passage both retrievers rank first
        scores about 0.033, one that only one of them found scores about 0.016.
      </p>
    </Panel>
  );
}

function History({
  history,
  onPick,
  onClear,
}: {
  history: Turn[];
  onPick: (question: string) => void;
  onClear: () => void;
}) {
  return (
    <Panel
      title="Your questions"
      aside={
        history.length > 0 && (
          <button onClick={onClear} className="text-xs text-ink-700 hover:text-ink-400">
            clear
          </button>
        )
      }
    >
      {history.length === 0 ? (
        <p className="text-xs leading-relaxed text-ink-700">
          Questions you ask appear here for this session. Click one to ask it again.
        </p>
      ) : (
        <ol className="space-y-2">
          {history.map((turn, index) => (
            <li key={turn.question}>
              <button
                onClick={() => onPick(turn.question)}
                className={`w-full rounded-md border px-2.5 py-2 text-left text-xs leading-snug ${
                  index === 0
                    ? "border-signal/40 bg-signal/10 text-ink-200"
                    : "border-ink-800 text-ink-400 hover:border-ink-700 hover:text-ink-200"
                }`}
              >
                {turn.question}
                <span className="mt-1 block font-mono text-[11px] text-ink-700">
                  {turn.answer.citations.length} source
                  {turn.answer.citations.length === 1 ? "" : "s"}
                  {turn.answer.quarantined_count > 0 &&
                    ` · ${turn.answer.quarantined_count} withheld`}
                </span>
              </button>
            </li>
          ))}
        </ol>
      )}
    </Panel>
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
