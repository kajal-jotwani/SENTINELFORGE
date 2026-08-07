/**
 * Names for the generated schema types.
 *
 * `schema.d.ts` is produced by `openapi-typescript` from `openapi.json`, which is produced
 * by `make openapi` from the FastAPI app, and a test fails the build if the committed
 * document is not the one the code produces. So these are the server's types, not a
 * parallel description of them — the aliases exist only so screens do not spell out
 * `components["schemas"]["..."]` at every use.
 */
import type { components } from "./schema";

type Schemas = components["schemas"];

export type Health = Schemas["Health"];
export type System = Schemas["System"];
export type Document = Schemas["Document"];
export type DocumentList = Schemas["DocumentList"];
export type Ingested = Schemas["Ingested"];
export type Deleted = Schemas["Deleted"];
export type Answer = Schemas["Answer"];
export type Citation = Schemas["Citation"];
export type TaskReport = Schemas["TaskReport"];
export type TaskAccepted = Schemas["TaskAccepted"];
export type TaskState = Schemas["TaskState"];
export type TimelineStep = Schemas["Step"];
export type StepRecord = Schemas["StepRecord"];
export type Plan = Schemas["Plan"];
export type Evidence = Schemas["Evidence"];
export type Applied = Schemas["Applied"];
export type Rejected = Schemas["Rejected"];
export type SandboxRun = Schemas["SandboxRun"];
export type AuditEvent = Schemas["AuditEvent"];
export type AuditTrail = Schemas["AuditTrail"];
export type ErrorBody = Schemas["ErrorBody"];
export type IndexStats = Schemas["IndexStats"];
export type SandboxStatus = Schemas["SandboxStatus"];
export type ToolSummary = Schemas["ToolSummary"];

export type Collection = "docs" | "repo";
