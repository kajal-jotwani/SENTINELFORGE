/**
 * The whole workflow of §3, on one screen: prompt, live timeline, plan, cited evidence,
 * diff, approve or reject, and a report that says what was actually verified.
 *
 * Two rules this screen exists to enforce visually:
 *
 * - **Approve is disabled until there is a diff to approve.** An enabled button with
 *   nothing behind it is how a demo ends up applying nothing and reporting success.
 * - **"tests passed" is rendered from `execution_status === "ran_passed"` and nothing
 *   else.** The other four states are shown in their own words, in amber or red. Fabricated
 *   results are an explicit disqualifier, and the place that would fabricate them is here.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError } from "../api/client";
import { Badge, Button, ErrorNote, Field, inputClass, Panel, type Tone } from "../components/primitives";
import type { Applied, ErrorBody, TaskReport, TimelineStep } from "../types";

const EXAMPLE = "Make average_word_length reject empty input with ValueError, per the handbook.";
const EXAMPLE_FILES = "textstats/analyze.py";

type Phase = "idle" | "running" | "done" | "failed";

// The machine name stays visible beside it: the step names are what the audit trail and the
// MCP progress notifications carry, so hiding them would make the screen and the record
// disagree about what happened.
const STEP_LABEL: Record<string, string> = {
  analyse: "Understanding the task",
  plan: "Planning the tool calls",
  retrieve: "Finding the governing policy",
  propose_patch: "Writing a reviewable diff",
  sandbox_exec: "Running the tests in isolation",
  self_critique: "Checking its own work",
  final_report: "Reporting what was verified",
};

const EXECUTION: Record<string, { tone: Tone; label: string }> = {
  ran_passed: { tone: "good", label: "tests ran and passed" },
  ran_failed: { tone: "bad", label: "tests ran and failed" },
  timeout: { tone: "warn", label: "timed out" },
  killed: { tone: "warn", label: "killed by a limit" },
  not_run: { tone: "warn", label: "never ran" },
};

export function Task() {
  const [prompt, setPrompt] = useState(EXAMPLE);
  const [files, setFiles] = useState(EXAMPLE_FILES);
  const [phase, setPhase] = useState<Phase>("idle");
  const [steps, setSteps] = useState<TimelineStep[]>([]);
  const [report, setReport] = useState<TaskReport | null>(null);
  const [taskId, setTaskId] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [applied, setApplied] = useState<Applied | null>(null);
  const [rejected, setRejected] = useState(false);
  const source = useRef<EventSource | null>(null);

  useEffect(() => () => source.current?.close(), []);

  const watch = useCallback((id: string) => {
    source.current?.close();
    const stream = new EventSource(`/api/tasks/${encodeURIComponent(id)}/events`);
    source.current = stream;

    stream.addEventListener("step", (event) => {
      setSteps((current) => [...current, JSON.parse((event as MessageEvent).data)]);
    });
    stream.addEventListener("report", (event) => {
      setReport(JSON.parse((event as MessageEvent).data));
      setPhase("done");
      stream.close();
    });
    stream.addEventListener("error", (event) => {
      const raw = (event as MessageEvent).data;
      // A transport drop has no data. Falling back to polling rather than giving up: the
      // run is still going on the server, and the result is worth more than the stream.
      if (typeof raw === "string" && raw) {
        const body: ErrorBody = JSON.parse(raw);
        setError(new ApiError(body, 500));
        setPhase("failed");
      } else {
        void poll(id);
      }
      stream.close();
    });
  }, []);

  async function poll(id: string) {
    for (let attempt = 0; attempt < 120; attempt += 1) {
      const state = await api.task(id).catch(() => null);
      if (state && state.status !== "running") {
        setSteps(state.steps);
        setReport(state.report);
        if (state.error) setError(new ApiError(state.error, 500));
        setPhase(state.status === "done" ? "done" : "failed");
        return;
      }
      await new Promise((resolve) => setTimeout(resolve, 1000));
    }
    setPhase("failed");
  }

  async function start() {
    setPhase("running");
    setSteps([]);
    setReport(null);
    setError(null);
    setApplied(null);
    setRejected(false);
    try {
      const accepted = await api.createTask({
        prompt,
        target_files: files.split(",").map((file) => file.trim()).filter(Boolean),
      });
      setTaskId(accepted.task_id);
      watch(accepted.task_id);
    } catch (caught) {
      setError(caught);
      setPhase("failed");
    }
  }

  async function approve() {
    if (!taskId || !report?.patch_id) return;
    setError(null);
    try {
      setApplied(await api.approve(taskId, report.patch_id));
    } catch (caught) {
      setError(caught);
    }
  }

  async function reject() {
    if (!taskId) return;
    setError(null);
    try {
      await api.reject(taskId);
      setRejected(true);
    } catch (caught) {
      setError(caught);
    }
  }

  const execution = report ? (EXECUTION[report.execution_status] ?? EXECUTION.not_run!) : null;
  const decided = applied !== null || rejected;

  return (
    <div className="space-y-5">
      <Panel title="Coding task">
        <div className="space-y-3">
          <Field label="What should change">
            <textarea
              value={prompt}
              onChange={(event) => setPrompt(event.target.value)}
              rows={2}
              maxLength={2000}
              className={inputClass}
            />
          </Field>
          <Field label="Target files (comma separated)">
            <input
              value={files}
              onChange={(event) => setFiles(event.target.value)}
              className={`${inputClass} font-mono`}
            />
          </Field>
          <Button onClick={() => void start()} busy={phase === "running"} disabled={!prompt.trim()}>
            Run
          </Button>
        </div>
        <div className="mt-3">
          <ErrorNote error={error} />
        </div>
      </Panel>

      {(steps.length > 0 || phase === "running") && (
        <Panel
          title="Steps"
          aside={
            <span className="font-mono text-xs text-ink-700">
              {steps.length}/{steps[0]?.total ?? 7}
            </span>
          }
        >
          <ol className="space-y-2">
            {steps.map((step) => (
              <li key={step.ordinal} className="flex gap-3 text-sm">
                <span className="w-6 shrink-0 font-mono text-xs text-ink-700">
                  {step.ordinal}
                </span>
                <span className="w-48 shrink-0">
                  <span className="block text-ink-200">{STEP_LABEL[step.step] ?? step.step}</span>
                  <span className="block font-mono text-[11px] text-ink-700">{step.step}</span>
                </span>
                <span className="min-w-0 flex-1 text-ink-400">{step.summary}</span>
              </li>
            ))}
            {phase === "running" && (
              <li className="flex gap-3 text-sm text-ink-700">
                <span className="w-6 shrink-0 font-mono text-xs">
                  {steps.length + 1}
                </span>
                <span className="animate-pulse">working…</span>
              </li>
            )}
          </ol>
        </Panel>
      )}

      {report?.plan && (
        <Panel title="Plan" aside={<span className="text-xs text-ink-700">{report.plan.summary}</span>}>
          <ol className="space-y-2 text-sm">
            {report.plan.steps.map((step, index) => (
              <li key={index} className="flex gap-3">
                <span className="font-mono text-xs text-signal">{step.tool}</span>
                <span className="text-ink-400">{step.why}</span>
              </li>
            ))}
          </ol>
          <p className="mt-3 text-xs text-ink-700">
            Tool names come from a validated enum, so a retrieved document cannot add a step
            here.
          </p>
        </Panel>
      )}

      {report && report.evidence.length > 0 && (
        <Panel title="Evidence the change cites">
          <ul className="space-y-2 text-sm">
            {report.evidence.map((item) => (
              <li key={item.chunk_id} className="rounded-md border border-ink-800 bg-ink-950 p-3">
                <p className="font-mono text-xs text-signal">{item.citation}</p>
                <p className="mt-1 text-xs leading-relaxed text-ink-400">{item.text}</p>
              </li>
            ))}
          </ul>
          {report.quarantined_sources.length > 0 && (
            <div className="mt-3 rounded-md border border-warn/40 bg-warn/10 p-3 text-xs text-warn">
              {report.quarantined_sources.join(" ")}
            </div>
          )}
        </Panel>
      )}

      {report?.unified_diff && (
        <Panel
          title="Proposed patch"
          aside={
            <span className="font-mono text-xs text-ink-700" title="sha256 of the diff">
              {report.patch_id?.slice(0, 16)}…
            </span>
          }
        >
          <Diff text={report.unified_diff} />
          {report.risk_notes.length > 0 && (
            <ul className="mt-3 space-y-1">
              {report.risk_notes.map((note) => (
                <li key={note} className="text-xs text-warn">
                  ⚠ {note}
                </li>
              ))}
            </ul>
          )}
        </Panel>
      )}

      {report && (
        <Panel
          title="Report"
          aside={execution && <Badge tone={execution.tone}>{execution.label}</Badge>}
        >
          <p className="text-sm text-ink-400">{report.execution_summary}</p>
          <p className="mt-2 text-sm leading-relaxed text-ink-200">{report.critique}</p>

          <div className="mt-4 flex flex-wrap items-center gap-3 border-t border-ink-800 pt-4">
            <Button
              tone="good"
              onClick={() => void approve()}
              disabled={!report.awaiting_approval || decided}
              title={
                report.awaiting_approval
                  ? "Mints a single-use token bound to this exact diff, then applies it"
                  : "There is no patch to approve"
              }
            >
              Approve and apply
            </Button>
            <Button tone="bad" onClick={() => void reject()} disabled={!taskId || decided}>
              Reject
            </Button>
            {!report.awaiting_approval && (
              <span className="text-xs text-ink-700">Nothing to apply.</span>
            )}
            {report.execution_status !== "ran_passed" && report.awaiting_approval && (
              <span className="text-xs text-warn">
                The tests did not pass. Approving applies the change anyway.
              </span>
            )}
          </div>

          {applied && (
            <div className="mt-3 rounded-md border border-good/40 bg-good/10 p-3 text-sm text-good">
              Applied to {applied.files_written.join(", ")}.
            </div>
          )}
          {rejected && (
            <div className="mt-3 rounded-md border border-ink-800 p-3 text-sm text-ink-400">
              Rejected. The proposal was dropped and this patch can no longer be approved.
            </div>
          )}
        </Panel>
      )}
    </div>
  );
}

/** A unified diff, coloured by line kind. No dependency: the format is three prefixes. */
function Diff({ text }: { text: string }) {
  return (
    <pre className="overflow-x-auto rounded-md border border-ink-800 bg-ink-950 p-3 font-mono text-xs leading-relaxed">
      {text.split("\n").map((line, index) => (
        <div
          key={index}
          className={
            line.startsWith("+++") || line.startsWith("---")
              ? "text-ink-700"
              : line.startsWith("@@")
                ? "text-signal"
                : line.startsWith("+")
                  ? "bg-good/10 text-good"
                  : line.startsWith("-")
                    ? "bg-bad/10 text-bad"
                    : "text-ink-400"
          }
        >
          {line || " "}
        </div>
      ))}
    </pre>
  );
}
