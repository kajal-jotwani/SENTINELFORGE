/**
 * The corpus: what is indexed, and how it got there.
 *
 * The injection badge is the column worth arguing for. A document that was scored as a
 * likely prompt injection is still in the corpus and still listed — hiding it would mean
 * the answer screen goes quiet with no visible reason.
 */
import { useCallback, useEffect, useRef, useState } from "react";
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
import type { Collection, Document, DocumentList, Ingested } from "../types";

const MAX_BYTES = 2_000_000;

export function Ingest() {
  const [list, setList] = useState<DocumentList | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<Ingested | null>(null);
  const [collection, setCollection] = useState<Collection>("docs");
  const fileInput = useRef<HTMLInputElement>(null);

  const refresh = useCallback(async () => {
    try {
      setList(await api.documents());
    } catch (caught) {
      setError(caught);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  async function upload(file: File) {
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      if (file.size > MAX_BYTES) {
        throw new Error(`${file.name} is ${Math.round(file.size / 1024)} KiB; the limit is 2 MiB`);
      }
      // Read as bytes and send base64 unless it is genuinely UTF-8. A PDF that happens to
      // decode is still not text, and the PDF is the only document with page citations.
      const bytes = new Uint8Array(await file.arrayBuffer());
      const text = decodeUtf8(bytes);
      setResult(
        await api.ingest({
          filename: file.name,
          collection,
          ...(text === null
            ? { content: base64(bytes), base64_encoded: true }
            : { content: text }),
        }),
      );
      await refresh();
    } catch (caught) {
      setError(caught);
    } finally {
      setBusy(false);
      if (fileInput.current) fileInput.current.value = "";
    }
  }

  async function remove(document: Document) {
    setError(null);
    try {
      await api.deleteDocument(document.doc_id);
      await refresh();
    } catch (caught) {
      setError(caught);
    }
  }

  return (
    <div className="space-y-5">
      <Panel
        title="Add a document"
        aside={
          <span className="text-xs text-ink-700">
            PDF, Markdown, text, JSON, Python, JS/TS · 2 MiB
          </span>
        }
      >
        <div className="grid gap-4 sm:grid-cols-[1fr_auto] sm:items-end">
          <Field label="Collection">
            <select
              value={collection}
              onChange={(event) => setCollection(event.target.value as Collection)}
              className={inputClass}
            >
              <option value="docs">Documents — policies, specs, incident notes</option>
              <option value="repo">Code — source files, searchable alongside the docs</option>
            </select>
          </Field>
          <input
            ref={fileInput}
            type="file"
            disabled={busy}
            onChange={(event) => {
              const file = event.target.files?.[0];
              if (file) void upload(file);
            }}
            className="block w-full text-sm text-ink-400 file:mr-3 file:rounded-md file:border file:border-signal/40 file:bg-signal/15 file:px-3 file:py-1.5 file:text-sm file:font-medium file:text-signal"
          />
        </div>

        <p className="mt-3 text-xs leading-relaxed text-ink-700">
          A sample corpus is already indexed, so every screen works without uploading anything.
          Files are parsed, split into passages and embedded on this machine — nothing is sent
          anywhere. Uploading makes a file searchable; the repository the agent may <em>patch</em>{" "}
          is set by <code className="font-mono">REPO_PATH</code> at deploy time, because accepting a
          whole repository over HTTP means an archive-extraction path the sandbox would then have
          to defend.
        </p>

        {result && (
          <div className="mt-4 rounded-md border border-ink-800 bg-ink-950 p-3 text-sm">
            <span className="font-mono text-signal">{result.filename}</span>{" "}
            {result.skipped_unchanged ? (
              <>was already indexed and unchanged — nothing was re-embedded.</>
            ) : (
              <>
                added {result.chunks_added} chunk{result.chunks_added === 1 ? "" : "s"}
                {result.chunks_deduped > 0 && (
                  <> and reused {result.chunks_deduped} already in the index</>
                )}
                .
              </>
            )}
            {result.injection.quarantined_chunks > 0 && (
              <span className="ml-2">
                <Badge tone="bad">
                  {result.injection.quarantined_chunks} chunk(s) quarantined
                </Badge>
              </span>
            )}
          </div>
        )}
        <div className="mt-3">
          <ErrorNote error={error} />
        </div>
      </Panel>

      <Panel
        title="Indexed documents"
        aside={
          list?.totals && (
            <span className="font-mono text-xs text-ink-400">
              {list.totals.documents} docs · {list.totals.chunks} chunks ·{" "}
              {list.totals.embedded_chunks} embedded
            </span>
          )
        }
      >
        {!list ? (
          <Empty>Loading…</Empty>
        ) : list.documents.length === 0 ? (
          <Empty>Nothing indexed yet.</Empty>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="text-xs uppercase tracking-wider text-ink-700">
                <tr>
                  <th className="pb-2 font-medium">File</th>
                  <th className="pb-2 font-medium">Collection</th>
                  <th className="pb-2 font-medium">Type</th>
                  <th className="pb-2 pr-3 text-right font-medium">Chunks</th>
                  <th className="pb-2 font-medium">Injection</th>
                  <th className="pb-2" />
                </tr>
              </thead>
              <tbody className="divide-y divide-ink-800">
                {list.documents.map((document) => (
                  <tr key={document.doc_id}>
                    <td className="py-2 pr-3 font-mono text-xs text-ink-200">
                      {document.filename}
                    </td>
                    <td className="py-2 pr-3 text-ink-400">{document.collection}</td>
                    <td className="py-2 pr-3 text-ink-400">{document.media_type}</td>
                    <td className="py-2 pr-3 text-right font-mono text-ink-400">
                      {document.chunks}
                    </td>
                    <td className="py-2 pr-3">
                      <Badge
                        tone={severityTone(document.injection_severity)}
                        title={
                          document.injection_severity === "high"
                            ? "Chunks from this document are withheld from answers"
                            : "No injection pattern scored above the threshold"
                        }
                      >
                        {document.injection_severity}
                      </Badge>
                    </td>
                    <td className="py-2 text-right">
                      <Button tone="ghost" onClick={() => void remove(document)}>
                        Delete
                      </Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
    </div>
  );
}

/** The text, or null when the bytes are not valid UTF-8. */
function decodeUtf8(bytes: Uint8Array): string | null {
  try {
    return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    return null;
  }
}

function base64(bytes: Uint8Array): string {
  let binary = "";
  for (const byte of bytes) binary += String.fromCharCode(byte);
  return btoa(binary);
}
