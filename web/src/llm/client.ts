// LLM clients: OpenRouter from the browser with the player's own key (a port of `OpenRouterClient` in
// handel/llm/client.py, same request body), plus a scripted client for tests.
//
// The key is used in exactly one place: the Authorization header of requests to openrouter.ai (OPENROUTER_URL,
// and KEY_INFO_URL when a key is refused). It is never written into a URL, a request body, an error message
// or the game's save.

export const OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions";
/** OpenRouter's description of the key in use: asked only when the key is refused, to tell a management key apart. */
export const KEY_INFO_URL = "https://openrouter.ai/api/v1/key";
/** Why calls stop when the player gave a management key (they cannot make chat calls). */
export const MANAGEMENT_KEY = "This is a management key. Create a normal API key with a credit limit instead";
const RETRYABLE_STATUS = new Set([408, 409, 425, 429, 500, 502, 503, 504]);
const FATAL_STATUS = new Set([401, 402, 403]);

export type ChatContent = string | { type: "text"; text: string; cache_control?: { type: "ephemeral" } }[];
export interface ChatMessage { role: "system" | "user" | "assistant"; content: ChatContent }

export interface Completion {
  text: string;
  promptTokens: number;
  completionTokens: number;
  cachedTokens: number; // prompt tokens read from the provider's prompt cache
  costUsd: number;
  costKnown: boolean; // reported by OpenRouter, or computed from a known price
  seconds: number;
  model: string;
}

export interface LLMClient {
  complete(model: string, messages: ChatMessage[], params?: Record<string, unknown>): Promise<Completion>;
}

/** The call failed even after retries. */
export class LLMError extends Error {}
/** No later call can succeed (a refused key, no credit, the spending cap): stop calling. */
export class LLMFatalError extends LLMError {}

/** USD per million tokens, used when a response does not report its cost. */
export interface Price { input: number; output: number }

export const messageText = (m: ChatMessage): string => (typeof m.content === "string" ? m.content : m.content.map((p) => p.text).join(""));

export interface OpenRouterOptions {
  timeoutMs?: number;
  maxRetries?: number;
  maxBackoffMs?: number;
  pricing?: Record<string, Price>;
  /** Stop calling once this much has been spent (the game's cap). */
  capUsd?: number;
  /** Already spent (a restored game). */
  spentUsd?: number;
  appTitle?: string;
  fetch?: typeof fetch;
  sleep?: (ms: number) => Promise<void>;
}

/** The message of an OpenRouter error body. */
function errorMessage(body: string): string {
  let msg = "";
  try {
    const d = JSON.parse(body);
    msg = typeof d?.error?.message === "string" ? d.error.message : typeof d?.error === "string" ? d.error : "";
  } catch { msg = body; }
  return msg.replace(/\s+/g, " ").trim().slice(0, 200);
}

/** The reason a call failed, in a few words, from an OpenRouter error body. */
function errorText(status: number, body: string): string {
  const msg = errorMessage(body);
  return `HTTP ${status}` + (msg ? `: ${msg}` : "");
}

export class OpenRouterClient implements LLMClient {
  spentUsd: number;
  calls = 0;
  /** Why calls stopped ("" while they go on): a refused key, no credit, or the cap. */
  stopped = "";
  capUsd: number;
  private readonly timeoutMs: number;
  private readonly maxRetries: number;
  private readonly maxBackoffMs: number;
  private readonly pricing: Record<string, Price>;
  private readonly appTitle: string;
  private readonly fetch: typeof fetch;
  private readonly sleep: (ms: number) => Promise<void>;
  private readonly live = new Set<AbortController>();

  constructor(private key: string, o: OpenRouterOptions = {}) {
    this.timeoutMs = o.timeoutMs ?? 90_000;
    this.maxRetries = o.maxRetries ?? 2;
    this.maxBackoffMs = o.maxBackoffMs ?? 8_000;
    this.pricing = o.pricing ?? {};
    this.capUsd = o.capUsd ?? Infinity;
    this.spentUsd = o.spentUsd ?? 0;
    this.appTitle = o.appTitle ?? "Handel";
    this.fetch = o.fetch ?? globalThis.fetch.bind(globalThis);
    this.sleep = o.sleep ?? ((ms) => new Promise((r) => setTimeout(r, ms)));
  }

  /** A new key (after a refusal): calls go on. */
  setKey(key: string): void {
    this.key = key;
    if (!this.capReached()) this.stopped = "";
  }

  capReached(): boolean { return this.spentUsd >= this.capUsd; }

  /** Raise the cap (calls go on if the cap was the only reason they stopped). */
  setCap(capUsd: number): void {
    const wasCap = this.stopped && this.capReached();
    this.capUsd = capUsd;
    if (wasCap && !this.capReached()) this.stopped = "";
  }

  /** Cancel the calls in flight (a new game started). */
  abort(): void { for (const c of this.live) c.abort(); this.live.clear(); }

  async complete(model: string, messages: ChatMessage[], params: Record<string, unknown> = {}): Promise<Completion> {
    if (!this.stopped && this.capReached()) this.stopped = `the spending cap for this game ($${this.capUsd.toFixed(2)}) is reached`;
    if (this.stopped) throw new LLMFatalError(this.stopped);
    const body = JSON.stringify({ model, messages, ...params });
    let lastErr = "";
    let retryAfter: number | null = null;
    for (let attempt = 0; attempt <= this.maxRetries; attempt++) {
      if (attempt) await this.sleep(this.delay(attempt, retryAfter));
      retryAfter = null;
      const ctrl = new AbortController();
      this.live.add(ctrl);
      let timedOut = false;
      const timer = setTimeout(() => { timedOut = true; ctrl.abort(); }, this.timeoutMs);
      const t0 = performance.now();
      try {
        let resp: Response, text: string;
        try {
          resp = await this.fetch(OPENROUTER_URL, {
            method: "POST", body, signal: ctrl.signal, credentials: "omit", referrerPolicy: "origin",
            headers: { Authorization: `Bearer ${this.key}`, "Content-Type": "application/json", "X-Title": this.appTitle },
          });
          text = await resp.text();
        } catch (e) {
          if (timedOut) throw new LLMError(`no answer within ${Math.round(this.timeoutMs / 1000)} s`);
          if (ctrl.signal.aborted) throw new LLMError("cancelled");
          lastErr = `network error: ${(e as Error).message ?? e}`;
          continue;
        }
        const seconds = (performance.now() - t0) / 1000;
        if (RETRYABLE_STATUS.has(resp.status)) {
          lastErr = errorText(resp.status, text);
          const ra = Number(resp.headers.get("retry-after"));
          retryAfter = Number.isFinite(ra) && ra >= 0 && resp.headers.has("retry-after") ? ra * 1000 : null;
          continue;
        }
        if (FATAL_STATUS.has(resp.status)) {
          const what = resp.status === 401 ? "OpenRouter refused the key" : resp.status === 402 ? "the OpenRouter account or key has no credit left"
            : "OpenRouter refused the request";
          this.stopped = resp.status !== 402 && await this.isManagementKey(resp.status, text) ? MANAGEMENT_KEY
            : `${what} (${errorText(resp.status, text)})`;
          throw new LLMFatalError(this.stopped);
        }
        if (resp.status !== 200) throw new LLMError(errorText(resp.status, text));
        let data: Record<string, unknown>;
        try { data = JSON.parse(text); } catch { throw new LLMError("the response was not JSON"); }
        if (data.error && !(data.choices as unknown[] | undefined)?.length) {
          const err = data.error as { code?: number; message?: string } | string;
          const code = typeof err === "object" ? err.code : undefined;
          lastErr = `API error: ${typeof err === "object" ? err.message ?? JSON.stringify(err) : err}`.slice(0, 220);
          if (code !== undefined && RETRYABLE_STATUS.has(code)) continue;
          throw new LLMError(lastErr);
        }
        const c = this.parse(data, model, seconds);
        this.calls++;
        this.spentUsd += c.costUsd;
        return c;
      } finally {
        clearTimeout(timer);
        this.live.delete(ctrl);
      }
    }
    throw new LLMError(`gave up after ${this.maxRetries + 1} attempts; last error: ${lastErr}`);
  }

  /**
   * After a refusal: is the key a management key? OpenRouter answers chat calls made with one with
   * "401 User not found." (its documented response), and its key description says so.
   */
  private async isManagementKey(status: number, body: string): Promise<boolean> {
    if (status === 401 && /^User not found\.?$/i.test(errorMessage(body))) return true;
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 10_000);
    try {
      const r = await this.fetch(KEY_INFO_URL, {
        method: "GET", signal: ctrl.signal, credentials: "omit", referrerPolicy: "origin",
        headers: { Authorization: `Bearer ${this.key}` },
      });
      if (!r.ok) return false;
      const d = (await r.json() as { data?: Record<string, unknown> }).data ?? {};
      return d.is_management_key === true || d.is_provisioning_key === true;
    } catch {
      return false;
    } finally {
      clearTimeout(timer);
    }
  }

  /** Exponential backoff with jitter; a server's Retry-After wins when it is longer (at most 20 s). */
  private delay(attempt: number, retryAfter: number | null): number {
    const backoff = Math.min(this.maxBackoffMs, 1000 * 2 ** attempt) * (0.5 + Math.random() / 2);
    return retryAfter !== null ? Math.min(Math.max(retryAfter, backoff), 20_000) : backoff;
  }

  private parse(data: Record<string, unknown>, model: string, seconds: number): Completion {
    const choice = ((data.choices as Record<string, unknown>[] | undefined) ?? [{}])[0] ?? {};
    const content = (choice.message as { content?: unknown } | undefined)?.content;
    const text = typeof content === "string" ? content : "";
    const u = (data.usage ?? {}) as Record<string, unknown>;
    const pt = Number(u.prompt_tokens) || 0;
    const ct = Number(u.completion_tokens) || 0;
    const cached = Number((u.prompt_tokens_details as Record<string, unknown> | undefined)?.cached_tokens) || 0;
    let cost = typeof u.cost === "number" ? u.cost : null;
    const price = this.pricing[model];
    if (cost === null && price) cost = (pt * price.input + ct * price.output) / 1e6;
    return { text, promptTokens: pt, completionTokens: ct, cachedTokens: cached, costUsd: cost ?? 0, costKnown: cost !== null,
      seconds, model: typeof data.model === "string" ? data.model : model };
  }
}

/** Returns pre-written replies in order (strings, or functions of the messages), and records the calls. */
export class ScriptedClient implements LLMClient {
  calls: ChatMessage[][] = [];
  constructor(readonly replies: (string | ((m: ChatMessage[]) => string))[]) {}
  async complete(model: string, messages: ChatMessage[]): Promise<Completion> {
    const i = this.calls.length;
    this.calls.push(messages.map((m) => ({ ...m })));
    if (i >= this.replies.length) throw new LLMError("ScriptedClient ran out of replies");
    const r = this.replies[i];
    const text = typeof r === "function" ? r(messages) : r;
    return { text, promptTokens: 0, completionTokens: 0, cachedTokens: 0, costUsd: 0, costKnown: true, seconds: 0, model };
  }
}
