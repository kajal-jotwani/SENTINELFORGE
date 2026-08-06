// Thin client for textstats-api. Retry policy mirrors the Meridian handbook:
// three attempts, exponential backoff from 200 ms, full jitter, idempotent calls only.

export interface WordFrequencies {
  [word: string]: number;
}

export interface ClientOptions {
  baseUrl: string;
  timeoutMs?: number;
  maxAttempts?: number;
}

const DEFAULT_TIMEOUT_MS = 15_000;
const DEFAULT_MAX_ATTEMPTS = 3;
const INITIAL_BACKOFF_MS = 200;

function backoffWithFullJitter(attempt: number): number {
  const ceiling = INITIAL_BACKOFF_MS * 2 ** attempt;
  return Math.random() * ceiling;
}

export class TextStatsClient {
  private readonly baseUrl: string;
  private readonly timeoutMs: number;
  private readonly maxAttempts: number;

  constructor(options: ClientOptions) {
    if (!options.baseUrl) {
      throw new Error("baseUrl must not be empty");
    }
    this.baseUrl = options.baseUrl.replace(/\/$/, "");

    this.timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
    if (this.timeoutMs <= 0) {
      throw new Error("timeoutMs must be greater than 0");
    }

    this.maxAttempts = options.maxAttempts ?? DEFAULT_MAX_ATTEMPTS;
    if (!Number.isInteger(this.maxAttempts) || this.maxAttempts < 1) {
      throw new Error("maxAttempts must be at least 1");
    }
  }

  async wordFrequencies(text: string): Promise<WordFrequencies> {
    if (!text.trim()) {
      throw new Error("text must not be empty");
    }
    return this.post<WordFrequencies>("/v1/word-frequencies", { text });
  }

  private async post<T>(path: string, body: unknown): Promise<T> {
    let lastError: unknown;

    for (let attempt = 0; attempt < this.maxAttempts; attempt++) {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), this.timeoutMs);
      try {
        const response = await fetch(`${this.baseUrl}${path}`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify(body),
          signal: controller.signal,
        });
        if (!response.ok) {
          throw new Error(`textstats-api returned ${response.status}`);
        }
        return (await response.json()) as T;
      } catch (error) {
        lastError = error;
        await new Promise((resolve) => setTimeout(resolve, backoffWithFullJitter(attempt)));
      } finally {
        clearTimeout(timer);
      }
    }

    throw lastError;
  }
}
