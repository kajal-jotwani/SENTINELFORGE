/**
 * What is actually running, sourced from the running system rather than from this file.
 *
 * The tool list is the load-bearing part: it is whatever the client enumerated from the
 * live MCP session at startup, so it is evidence the protocol boundary exists rather than a
 * claim that it does. A hardcoded list here would look identical and prove nothing.
 */
import { useCallback, useEffect, useState } from "react";
import { api } from "../api/client";
import { Badge, Button, Empty, ErrorNote, Panel, severityTone } from "../components/primitives";
import type { AuditEvent, System as SystemStatus } from "../types";

const REFRESH_MS = 10_000;

export function System() {
  const [system, setSystem] = useState<SystemStatus | null>(null);
  const [health, setHealth] = useState<"ok" | "degraded" | null>(null);
  const [events, setEvents] = useState<AuditEvent[]>([]);
  const [error, setError] = useState<unknown>(null);

  const refresh = useCallback(async () => {
    try {
      const [status, healthy, audit] = await Promise.all([
        api.system(),
        api.health(),
        api.audit(50),
      ]);
      setSystem(status);
      setHealth(healthy.status);
      setEvents(audit.events);
      setError(null);
    } catch (caught) {
      setError(caught);
    }
  }, []);

  useEffect(() => {
    void refresh();
    const timer = setInterval(() => void refresh(), REFRESH_MS);
    return () => clearInterval(timer);
  }, [refresh]);

  return (
    <div className="space-y-5">
      <Panel
        title="Health"
        aside={<Button tone="ghost" onClick={() => void refresh()}>Refresh</Button>}
      >
        <div className="flex flex-wrap items-center gap-2">
          <Badge
            tone={health === "ok" ? "good" : health === "degraded" ? "bad" : "neutral"}
            title="Probed, not read off a flag: a killed MCP child would otherwise read as ok forever"
          >
            {health ?? "checking…"}
          </Badge>
          {system?.mode && <Badge>{system.mode}</Badge>}
          {system?.version && <Badge>v{system.version}</Badge>}
        </div>
        {system?.status_error && (
          <div className="mt-3 rounded-md border border-warn/40 bg-warn/10 p-3 text-sm text-warn">
            <p className="font-medium">{system.status_error.code}: {system.status_error.message}</p>
            <p className="mt-1 opacity-80">{system.status_error.hint}</p>
          </div>
        )}
        <div className="mt-3">
          <ErrorNote error={error} />
        </div>
      </Panel>

      <div className="grid gap-5 lg:grid-cols-2">
        <Panel title="Model and privacy">
          <dl className="space-y-2 text-sm">
            <Row label="Provider" value={system?.provider} />
            <Row label="Model" value={system?.model} />
            <Row label="Processing">
              {system?.data_processing ? (
                <Badge tone={system.data_processing === "local" ? "good" : "warn"}>
                  {system.data_processing === "local" ? "LOCAL" : "EXTERNAL"}
                </Badge>
              ) : (
                <Badge tone="warn">unknown</Badge>
              )}
            </Row>
            <Row label="Offline" value={system ? String(system.offline) : undefined} />
            <Row label="Embeddings" value={system?.embedding_backend} />
            <Row
              label="Dimensions"
              value={system?.embedding_dimensions ? String(system.embedding_dimensions) : undefined}
            />
          </dl>
          <p className="mt-3 text-xs text-ink-700">
            LOCAL means documents and prompts are embedded and answered on this machine.
            EXTERNAL means prompts reach a third-party provider; retrieval stays local either
            way.
          </p>
        </Panel>

        <Panel title="Sandbox">
          {system?.sandbox ? (
            <>
              <dl className="space-y-2 text-sm">
                <Row label="Backend" value={system.sandbox.backend} />
                <Row label="Network" value={system.sandbox.network} />
                <Row label="Wall timeout" value={`${system.sandbox.wall_timeout_s}s`} />
                <Row label="Memory" value={`${system.sandbox.memory_mb} MB`} />
                <Row label="Max processes" value={String(system.sandbox.max_processes)} />
                <Row label="Process limit">
                  <Badge tone={system.sandbox.process_limit_enforced ? "good" : "warn"}>
                    {system.sandbox.process_limit_enforced ? "enforced" : "not enforced"}
                  </Badge>
                </Row>
              </dl>
              {!system.sandbox.process_limit_enforced && (
                <p className="mt-3 text-xs text-warn">
                  RLIMIT_NPROC does not apply to root, so the fork-bomb control is degraded
                  here. Reported rather than assumed — the container image runs unprivileged.
                </p>
              )}
            </>
          ) : (
            <Empty>Unavailable.</Empty>
          )}
        </Panel>
      </div>

      <Panel
        title="MCP tools"
        aside={
          <span className="text-xs text-ink-700">
            discovered from the live session, not hardcoded
          </span>
        }
      >
        {!system || system.tools.length === 0 ? (
          <Empty>No session.</Empty>
        ) : (
          <ul className="grid gap-2 sm:grid-cols-2">
            {system.tools.map((tool) => (
              <li key={tool.name} className="rounded-md border border-ink-800 bg-ink-950 p-3">
                <p className="font-mono text-sm text-signal">{tool.name}</p>
                <p className="mt-1 text-xs leading-relaxed text-ink-400">{tool.description}</p>
              </li>
            ))}
          </ul>
        )}
      </Panel>

      <Panel
        title="Index"
        aside={
          system?.index && (
            <span className="font-mono text-xs text-ink-400">
              {system.index.documents} docs · {system.index.chunks} chunks
            </span>
          )
        }
      >
        {system?.index ? (
          <dl className="grid grid-cols-2 gap-3 text-sm sm:grid-cols-4">
            <Stat label="Documents" value={system.index.documents} />
            <Stat label="Chunks" value={system.index.chunks} />
            <Stat label="Embedded" value={system.index.embedded_chunks} />
            <Stat
              label="Quarantined"
              value={system.index.quarantined_documents}
              tone={system.index.quarantined_documents > 0 ? "warn" : undefined}
            />
          </dl>
        ) : (
          <Empty>Unavailable.</Empty>
        )}
      </Panel>

      <Panel title="Audit trail" aside={<span className="text-xs text-ink-700">most recent first</span>}>
        {events.length === 0 ? (
          <Empty>No sandbox activity yet.</Empty>
        ) : (
          <ul className="divide-y divide-ink-800 text-sm">
            {events.map((event) => (
              <li key={event.event_id} className="flex flex-wrap items-baseline gap-2 py-2">
                <Badge tone={severityTone(event.severity)}>{event.kind}</Badge>
                <span className="font-mono text-xs text-ink-700">{event.ts}</span>
                {event.request_id && (
                  <span
                    className="font-mono text-xs text-ink-700"
                    title="The id of the HTTP request that caused this, carried across the process boundary"
                  >
                    req {event.request_id}
                  </span>
                )}
                <span className="min-w-0 flex-1 truncate font-mono text-xs text-ink-400">
                  {JSON.stringify(event.payload)}
                </span>
              </li>
            ))}
          </ul>
        )}
      </Panel>
    </div>
  );
}

function Row({
  label,
  value,
  children,
}: {
  label: string;
  value?: string | null;
  children?: React.ReactNode;
}) {
  return (
    <div className="flex items-center justify-between gap-3 border-b border-ink-800 pb-2 last:border-0">
      <dt className="text-ink-400">{label}</dt>
      <dd className="font-mono text-xs text-ink-200">{children ?? value ?? "—"}</dd>
    </div>
  );
}

function Stat({ label, value, tone }: { label: string; value: number; tone?: "warn" }) {
  return (
    <div className="rounded-md border border-ink-800 bg-ink-950 p-3">
      <dt className="text-xs uppercase tracking-wider text-ink-700">{label}</dt>
      <dd className={`mt-1 font-mono text-lg ${tone === "warn" ? "text-warn" : "text-ink-200"}`}>
        {value}
      </dd>
    </div>
  );
}
