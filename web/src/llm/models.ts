// The models the play page offers for LLM seats, and the request settings, taken from the benchmark's
// Claude configs (configs/claude_trio.toml): low reasoning effort, room for reasoning plus the reply,
// no JSON mode (the parser handles plain or fenced JSON), the system prompt cached for Anthropic models.
import type { Price } from "./client.js";

export interface ModelInfo { id: string; name: string; price: Price }

export const LLM_MODELS: readonly ModelInfo[] = [
  { id: "anthropic/claude-haiku-5.5", name: "Claude Haiku 5.5", price: { input: 0.10, output: 0.50 } },
  { id: "anthropic/claude-sonnet-5.5", name: "Claude Sonnet 5.5", price: { input: 2.00, output: 10.00 } },
  { id: "anthropic/claude-opus-5.5", name: "Claude Opus 5.5", price: { input: 4.00, output: 20.00 } },
];

/** Fallback prices (USD per million tokens) for when a response does not report its cost. */
export const PRICING: Record<string, Price> = Object.fromEntries(LLM_MODELS.map((m) => [m.id, m.price]));

export const LLM_PARAMS = { max_tokens: 4000, reasoning: { effort: "low" } };
export const cacheSystemFor = (model: string): boolean => model.startsWith("anthropic/");

/** "Claude Haiku 5.5" for a known model, else the id without its vendor ("openai/gpt-5.2" -> "gpt-5.2"). */
export const modelName = (id: string): string => LLM_MODELS.find((m) => m.id === id)?.name ?? (id.split("/").pop() || id);

/** An OpenRouter model id: vendor/name, letters, digits and . _ - : only. */
export const validModelId = (id: string): boolean => /^[a-z0-9][\w.-]*\/[\w.:-]+$/i.test(id);
