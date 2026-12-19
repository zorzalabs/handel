// Model-written text on the page (messages, promises, reasoning) is shown the way the replay site shows
// it (handel/export.py `Redactor`): the brand-like word models use for a complete colour set becomes
// "full set". The prompts are not changed, only what the page displays.
const STEM = "mono" + "pol"; // assembled so the name itself appears nowhere in the project
const WORD = new RegExp(`\\b${STEM}(ies|y|ize|ise|izing|ising|ized|ised)\\b`, "gi");
const REPLACEMENTS: Record<string, string> = { y: "full set", ies: "full sets" };

export function redact(text: string): string {
  if (!text) return text;
  return text.replace(WORD, (m: string, suffix: string) => {
    const rep = REPLACEMENTS[suffix.toLowerCase()] ?? "lock up";
    return m[0] === m[0].toUpperCase() ? rep[0].toUpperCase() + rep.slice(1) : rep;
  });
}
