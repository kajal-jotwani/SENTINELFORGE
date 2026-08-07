/**
 * The shell: navigation, and the badge §4.4 requires.
 *
 * The badge is here rather than on the System screen because "is my data leaving this
 * machine" is not a question you should have to navigate to ask. It is polled, so a
 * provider change or a boundary failure shows up without a reload.
 */
import { useEffect, useState } from "react";
import { api } from "./api/client";
import { Badge } from "./components/primitives";
import { Ask } from "./screens/Ask";
import { Ingest } from "./screens/Ingest";
import { System as SystemScreen } from "./screens/System";
import { Task } from "./screens/Task";
import type { System } from "./types";

const SCREENS = {
  ingest: { label: "Ingest", render: () => <Ingest /> },
  ask: { label: "Ask", render: () => <Ask /> },
  task: { label: "Task", render: () => <Task /> },
  system: { label: "System", render: () => <SystemScreen /> },
} as const;

type ScreenName = keyof typeof SCREENS;

const HEALTH_POLL_MS = 15_000;

export function App() {
  const [screen, setScreen] = useState<ScreenName>(currentScreen);
  const [system, setSystem] = useState<System | null>(null);

  useEffect(() => {
    const onHash = () => setScreen(currentScreen());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    const poll = async () => {
      try {
        setSystem(await api.system());
      } catch {
        // The badge falls back to "unknown" on its own; a failed poll is not worth a
        // dialog, and /api/health is where a real outage is reported.
        setSystem(null);
      }
    };
    void poll();
    const timer = setInterval(() => void poll(), HEALTH_POLL_MS);
    return () => clearInterval(timer);
  }, []);

  return (
    <div className="mx-auto flex min-h-full max-w-5xl flex-col px-4 py-6">
      <header className="mb-6 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold tracking-tight text-ink-200">SentinelForge</h1>
          <p className="text-xs text-ink-700">
            MCP server · local retrieval with citations · sandboxed agent
          </p>
        </div>
        <ProcessingBadge system={system} />
      </header>

      <nav className="mb-6 flex gap-1 border-b border-ink-800">
        {(Object.keys(SCREENS) as ScreenName[]).map((name) => (
          <a
            key={name}
            href={`#/${name}`}
            aria-current={screen === name ? "page" : undefined}
            className={`-mb-px border-b-2 px-3 py-2 text-sm ${
              screen === name
                ? "border-signal text-signal"
                : "border-transparent text-ink-400 hover:text-ink-200"
            }`}
          >
            {SCREENS[name].label}
          </a>
        ))}
      </nav>

      <main className="flex-1">{SCREENS[screen].render()}</main>

      <footer className="mt-8 border-t border-ink-800 pt-4 text-xs text-ink-700">
        <a href="/docs" className="hover:text-ink-400">
          OpenAPI
        </a>
        {system?.version && <span className="ml-3">v{system.version}</span>}
      </footer>
    </div>
  );
}

/**
 * Local or external, never absent. An unlabelled system reads as "probably fine", which is
 * the wrong default for the one property the user cannot check for themselves.
 */
function ProcessingBadge({ system }: { system: System | null }) {
  if (!system || !system.data_processing) {
    return <Badge tone="warn">processing: unknown</Badge>;
  }
  const local = system.data_processing === "local";
  return (
    <div className="flex items-center gap-2">
      <Badge
        tone={local ? "good" : "warn"}
        title={
          local
            ? "Documents and prompts stay on this machine"
            : "Prompts are sent to a third-party provider"
        }
      >
        {local ? "LOCAL" : "EXTERNAL"}
      </Badge>
      {system.provider && <Badge>{system.provider}</Badge>}
      {system.offline && <Badge tone="good">offline</Badge>}
    </div>
  );
}

function currentScreen(): ScreenName {
  const name = window.location.hash.replace(/^#\/?/, "");
  return name in SCREENS ? (name as ScreenName) : "ingest";
}
