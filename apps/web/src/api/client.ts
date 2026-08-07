/**
 * The one place the browser talks to the API.
 *
 * Every failure arrives as `{error: {code, message, hint, retryable, request_id}}` — the
 * server has a single handler for that — so this rethrows an `ApiError` carrying the whole
 * envelope. Screens render `hint` and `request_id`: a message with no next action and no id
 * to quote is not much better than a spinner that stopped.
 */
import type {
  Answer,
  Applied,
  AuditTrail,
  Collection,
  Deleted,
  DocumentList,
  ErrorBody,
  Health,
  Ingested,
  Rejected,
  SandboxRun,
  System,
  TaskAccepted,
  TaskState,
} from "../types";

export class ApiError extends Error {
  constructor(
    readonly body: ErrorBody & { request_id?: string },
    readonly status: number,
  ) {
    super(body.message);
    this.name = "ApiError";
  }
}

const UNREACHABLE: ErrorBody = {
  code: "UNREACHABLE",
  message: "the API did not respond",
  hint: "check that the server is running, then retry",
  retryable: true,
};

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, {
      ...init,
      headers: { "Content-Type": "application/json", ...init?.headers },
    });
  } catch {
    // A network failure has no envelope, so it gets one — otherwise every screen needs a
    // second error shape for the case where the server is simply not there.
    throw new ApiError(UNREACHABLE, 0);
  }

  const text = await response.text();
  const payload: unknown = text ? JSON.parse(text) : null;

  if (!response.ok) {
    const envelope = (payload as { error?: ErrorBody } | null)?.error;
    throw new ApiError(envelope ?? { ...UNREACHABLE, message: response.statusText }, response.status);
  }
  return payload as T;
}

const post = <T>(path: string, body?: unknown): Promise<T> =>
  request<T>(path, { method: "POST", body: body === undefined ? undefined : JSON.stringify(body) });

export const api = {
  health: () => request<Health>("/api/health"),
  system: () => request<System>("/api/system"),
  audit: (limit = 100) => request<AuditTrail>(`/api/audit?limit=${limit}`),

  documents: () => request<DocumentList>("/api/documents"),
  ingest: (body: {
    filename: string;
    content: string;
    collection: Collection;
    base64_encoded?: boolean;
  }) => post<Ingested>("/api/ingest", body),
  deleteDocument: (docId: string) =>
    request<Deleted>(`/api/documents/${encodeURIComponent(docId)}`, { method: "DELETE" }),

  ask: (body: { question: string; k?: number; collection?: Collection | null }) =>
    post<Answer>("/api/ask", body),

  createTask: (body: { prompt: string; target_files: string[] }) =>
    post<TaskAccepted>("/api/tasks", body),
  task: (id: string) => request<TaskState>(`/api/tasks/${encodeURIComponent(id)}`),
  approve: (id: string, patchId: string) =>
    post<Applied>(`/api/tasks/${encodeURIComponent(id)}/approve`, { patch_id: patchId }),
  reject: (id: string) => post<Rejected>(`/api/tasks/${encodeURIComponent(id)}/reject`),

  runSandbox: (body: { command: string[]; patch_id?: string | null }) =>
    post<SandboxRun>("/api/sandbox/run", body),
};
