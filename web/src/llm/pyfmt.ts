// Python's text formatting where the LLM prompts depend on it: `json.dumps` with its default separators,
// `repr` of the values a reply can contain, `str.strip` and slicing by code points. The prompts and the
// error messages sent back to a model must be the same characters as in Python (handel/llm).

/** `json.dumps(x, ensure_ascii=False)`: ", " between items, ": " after keys. */
export function pyJson(x: unknown): string {
  if (x === null || x === undefined) return "null";
  if (Array.isArray(x)) return "[" + x.map(pyJson).join(", ") + "]";
  if (typeof x === "object") return "{" + Object.entries(x as Record<string, unknown>).map(([k, v]) => JSON.stringify(k) + ": " + pyJson(v)).join(", ") + "}";
  if (typeof x === "number") return pyNumber(x);
  return JSON.stringify(x);
}

function pyNumber(x: number): string { // exact for the numbers replies use (whole numbers, short decimals)
  if (Number.isNaN(x)) return "nan";
  if (!Number.isFinite(x)) return x > 0 ? "inf" : "-inf";
  return String(x);
}

const NON_PRINTABLE = /[\p{Cc}\p{Cf}\p{Cs}\p{Co}\p{Cn}\p{Zl}\p{Zp}\p{Zs}]/u;

/** `repr(s)` for a string. */
export function pyStrRepr(s: string): string {
  const q = s.includes("'") && !s.includes('"') ? '"' : "'";
  let out = q;
  for (const ch of s) {
    if (ch === "\\") out += "\\\\";
    else if (ch === q) out += "\\" + q;
    else if (ch === "\n") out += "\\n";
    else if (ch === "\r") out += "\\r";
    else if (ch === "\t") out += "\\t";
    else if (ch !== " " && NON_PRINTABLE.test(ch)) {
      const c = ch.codePointAt(0)!;
      out += c < 0x100 ? "\\x" + c.toString(16).padStart(2, "0") : c < 0x10000 ? "\\u" + c.toString(16).padStart(4, "0") : "\\U" + c.toString(16).padStart(8, "0");
    } else out += ch;
  }
  return out + q;
}

/** `repr(x)` for a value parsed from JSON. */
export function pyRepr(x: unknown): string {
  if (x === null || x === undefined) return "None";
  if (x === true) return "True";
  if (x === false) return "False";
  if (typeof x === "number") return pyNumber(x);
  if (typeof x === "string") return pyStrRepr(x);
  if (Array.isArray(x)) return "[" + x.map(pyRepr).join(", ") + "]";
  return "{" + Object.entries(x as Record<string, unknown>).map(([k, v]) => pyStrRepr(k) + ": " + pyRepr(v)).join(", ") + "}";
}

/** `str(x)` for a value parsed from JSON. */
export const pyStr = (x: unknown): string => (typeof x === "string" ? x : pyRepr(x));

// Python's str.strip() removes characters for which str.isspace() is true.
const SPACE = "[\\s\\u001c-\\u001f\\u0085]";
const STRIP = new RegExp(`^${SPACE}+|${SPACE}+$`, "gu");
export const pyStrip = (s: string): string => s.replace(STRIP, "");

/** `s[:n]`: the first n code points. */
export function pySlice(s: string, n: number): string {
  let i = 0, k = 0;
  for (const ch of s) { if (k === n) break; i += ch.length; k++; }
  return s.slice(0, i);
}

/** `s.title()` for one word (enough for deck names: "KANS" -> "Kans"). */
export const pyTitle = (s: string): string => s.toLowerCase().replace(/(^|[^\p{L}])(\p{L})/gu, (_, a: string, b: string) => a + b.toUpperCase());
