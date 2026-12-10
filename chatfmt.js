// Qwen3 chat format helpers shared by worker.js and the node tests.
// Template text is "trusted" (its special-token strings become special tokens); user text and tool output are
// "untrusted" and always encoded as plain text, so typing <|im_end|> cannot break out of a turn.
var SPECIALS = { '<|endoftext|>': 151643, '<|im_start|>': 151644, '<|im_end|>': 151645, '<tool_call>': 151657, '</tool_call>': 151658,
  '<tool_response>': 151665, '</tool_response>': 151666, '<think>': 151667, '</think>': 151668 };
// The chat format is the same across generations; only the special-token ids differ.
var SPECIALS_BY_FAMILY = { 'qwen3': SPECIALS, 'qwen3.5': { '<|endoftext|>': 248044, '<|im_start|>': 248045, '<|im_end|>': 248046, '<tool_call>': 248058,
  '</tool_call>': 248059, '<tool_response>': 248066, '</tool_response>': 248067, '<think>': 248068, '</think>': 248069 } };
SPECIALS_BY_FAMILY['supra'] = { '<|endoftext|>': 0, '<|im_start|>': 1, '<|im_end|>': 2, '<tool_call>': 5, '</tool_call>': 6,
  '<tool_response>': 7, '</tool_response>': 8, '<think>': 3, '</think>': 4 };
SPECIALS_BY_FAMILY['supra2'] = { '<|endoftext|>': 2, '<|im_start|>': 16384, '<|im_end|>': 16385, '<tool_call>': 16388, '</tool_call>': 16389,
  '<tool_response>': 16390, '</tool_response>': 16391, '<think>': 16386, '</think>': 16387 };
var SPECIAL_RE = /<\|endoftext\|>|<\|im_start\|>|<\|im_end\|>|<\/?tool_call>|<\/?tool_response>|<\/?think>/g;
var NO_THINK = '<think>\n\n</think>\n\n';
var PYTHON_TOOL = "{\"type\": \"function\", \"function\": {\"name\": \"python\", \"description\": \"Run Python 3 code in a sandbox and get back what it prints. Standard library only. Extra functions: tz_convert(time, from_city, *to_cities) converts a clock time between cities, bar_chart(dict_of_label_to_number) prints a bar chart.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"code\": {\"type\": \"string\", \"description\": \"Python source. print() the result.\"}}, \"required\": [\"code\"]}}}";

/** parts alternate trusted, untrusted, trusted, ... ; encText(str) -> token ids for plain text; family picks the special-token ids */
function encodeParts(parts, encText, family) {
  const SP = SPECIALS_BY_FAMILY[family] || SPECIALS;
  let s = ''; const cuts = [];
  parts.forEach((p, i) => { if (i % 2 === 0) for (const m of p.matchAll(SPECIAL_RE)) cuts.push([s.length + m.index, m[0]]); s += p; });
  const ids = []; let pos = 0;
  for (const [at, sp] of cuts) { if (at > pos) ids.push(...encText(s.slice(pos, at))); ids.push(SP[sp]); pos = at + sp.length; }
  if (pos < s.length) ids.push(...encText(s.slice(pos)));
  return ids;
}
/** System block with the tool list, exactly as Qwen3's chat template renders it. */
function systemWithTools(content, toolJson) {
  return ['<|im_start|>system\n', content, '\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n' +
    'You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n' + toolJson + '\n</tools>\n\n' +
    'For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n' +
    '<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call><|im_end|>\n'];
}
function userTurn(text, think) { return ['<|im_start|>user\n', text, '<|im_end|>\n<|im_start|>assistant\n' + (think ? '' : NO_THINK)]; }
function toolTurn(result, think) { return ['<|im_start|>user\n<tool_response>\n', result, '\n</tool_response><|im_end|>\n<|im_start|>assistant\n' + (think ? '' : NO_THINK)]; }
/** Pull the python source out of the text between <tool_call> and </tool_call>; tolerant of sloppy JSON. */
function parseToolCall(raw) {
  const body = raw.replace(/<\/?tool_call>/g, '').trim();
  try {
    const j = JSON.parse(body); const a = typeof j.arguments === 'string' ? JSON.parse(j.arguments) : j.arguments;
    if (a && typeof a.code === 'string') return a.code;
    // the model called a sandbox helper as if it were a tool: {"name": "tz_convert", "arguments": {...}} -> tz_convert(values...)
    if (a && typeof a === 'object' && /^[A-Za-z_]\w*$/.test(j.name || '') && j.name !== 'python') return `print(${j.name}(${Object.values(a).map(v => JSON.stringify(v)).join(', ')}))`;
  } catch (e) {}
  const m = body.match(/"code"\s*:\s*"((?:[^"\\]|\\.)*)"/s);
  if (m) try { return JSON.parse('"' + m[1].replace(/\n/g, '\\n') + '"'); } catch (e) {}
  const f = body.match(/```(?:python)?\n([\s\S]*?)```/);
  return f ? f[1] : null;
}
/** Python source from a model reply: the first ```python fenced block, else any fenced block, else the reply if it looks like code. */
function extractCode(reply) {
  const t = reply.replace(/<think>[\s\S]*?<\/think>/g, '');
  let m = t.match(/```(?:python|py)[^\n]*\n([\s\S]*?)(?:```|$)/i) || t.match(/```[^\n]*\n([\s\S]*?)(?:```|$)/);
  if (m) return m[1].replace(/\s+$/, '') || null;
  const s = t.trim();
  return /^(print\(|import |from |[A-Za-z_]\w*\s*=|[A-Za-z_][\w.]*\()/.test(s) && !/[.!?]\s+[A-Z]/.test(s.split('\n')[0]) ? s : null;
}
/** Decide whether a question needs code, and which hint to give. Returns null for normal chat. */
var CODE_BASE = 'Write Python code that prints the answer. Reply with only one ```python code block and nothing else.';
function routeToCode(text, today) {
  const t = ' ' + text.toLowerCase() + ' ';
  const base = CODE_BASE;
  if (/\b(bar chart|chart|plot|graph|histogram|sparkline)\b/.test(t))
    return base + " The function bar_chart is already defined; call it like bar_chart({'A': 3, 'B': 5}) with my labels and numbers.";
  if (/\b(time ?zones?|utc|gmt|cet|cest|ist|pst|pdt|est|edt|sgt|jst|bst)\b/.test(t) || (/\b(\d{1,2}(:\d{2})?\s*(am|pm)|\d{1,2}:\d{2}|noon|midnight)\b/.test(t) && /\b(what time|time is it|time in|convert)\b/.test(t)))
    return base + " The function tz_convert(time, from_city, *to_cities) is already defined; use it like print(tz_convert('3pm', 'Berlin', 'Tokyo', 'New York')): pass my time exactly as I wrote it, my starting place, then every place I asked about.";
  if (/\bhow many\b.{0,40}\b(in|are in|does)\b/.test(t) && /\b(letters?|characters?|vowels?|consonants?|words?|digits?)\b|\b[a-z]'?s\b/.test(t) && !/\b(days?|weeks?|months?|years?|hours?|minutes?|people|countries|states)\b/.test(t))
    return base + " Put the exact text from my question in quotes, like print('banana'.count('a')).";
  if (/\b(how many|number of) (days|weeks|months|years|hours|minutes|seconds)\b|\bdays? (until|till|to|between|since|from)\b|\bwhat (day|date)\b|\b(day of the week|leap year)\b|\bhow old\b/.test(t))
    return base + ' Use the datetime module. Today is ' + today + '.';
  if ((/\d\s*[-+*/x×÷^%]\s*\d/.test(t) || /\b(sqrt|square root|cube root|factorial|primes?|percent|percentage|average|mean|median|sum of|product of|divided by|multiplied by|times|plus|minus|to the power|squared|cubed|log|sin|cos|tan|gcd|lcm|binary|hexadecimal|hex|fibonacci|compound interest|convert)\b/.test(t)) && /\d/.test(t) && !/\b(usd|eur|euros?|dollars?|pounds?|gbp|inr|rupees?|yen|bitcoin|btc)\b/.test(t))
    return base;
  if (/\b(sort|reverse|shuffle|alphabetical)\b.{0,30}\b(list|letters|words|numbers|string)\b/.test(t)) return base;
  return null;
}
// ---- Kev decision model: typed questions about a state, answered with probabilities (no generated text) ----
// Prompt layout, from the model's own template (tokenizer.chat_template.systemone in the GGUF):
//   <|fim_prefix|>STATE<|fim_middle|>INSTRUCTIONS (<|box_start|>OPTION<|box_end|>)* <|fim_suffix|>
// The state comes first, so it is read once and every question about it starts from that saved point.
var KEV = { PRE: 248060, MID: 248061, SUF: 248062, BOX: 248049, END: 248050 };
// text written by the user must not turn into special tokens: <|name|> becomes <¦name¦> (as llama.cpp does)
function kevText(v) { return String(v == null ? '' : v).replace(/<\|([A-Za-z0-9_]+)\|>/g, '<¦$1¦>'); }
/** The options of a question, in prompt order: [{ key, text }]. Types: noul (yes/no), choice, score (ordered levels). */
function kevOptions(q) {
  const c = q.criteria, d = t => (t ? ': ' + kevText(t) : '');
  if (q.type === 'noul') return [{ key: 'false', text: 'no' + d(c && c.false) }, { key: 'true', text: 'yes' + d(c && c.true) }];
  if (q.type === 'choice') return Object.entries(c || {}).map(([k, v]) => ({ key: k, text: kevText(k) + d(v) }));
  if (q.type === 'score') return (c || []).map((v, i) => ({ key: String(i), text: kevText(v) }));
  throw Error('question type must be noul, choice or score');
}
function kevStateIds(state, encText) { return [KEV.PRE, ...encText(kevText(state)), KEV.MID]; }
function kevQuestionIds(q, encText) {
  const opts = kevOptions(q); if (!opts.length || opts.length > 255) throw Error('a question needs 1 to 255 options');
  return [...encText(kevText(q.instructions)), ...opts.flatMap(o => [KEV.BOX, ...encText(o.text), KEV.END]), KEV.SUF];
}
/** Probabilities (one per option, prompt order) -> the typed answer. */
function kevAnswer(q, probs) {
  const opts = kevOptions(q), P = Object.fromEntries(opts.map((o, i) => [o.key, probs[i]]));
  if (q.type === 'noul') return { type: 'noul', noul: P.true };
  if (q.type === 'choice') return { type: 'choice', choice: opts[probs.indexOf(Math.max(...probs))].key, probabilities: P };
  return { type: 'score', score: probs.reduce((a, p, i) => a + p * i, 0), probabilities: P, legend: Object.fromEntries((q.criteria || []).map((v, i) => [i, v])) };
}
if (typeof module !== 'undefined') module.exports = { SPECIALS, SPECIALS_BY_FAMILY, NO_THINK, PYTHON_TOOL, encodeParts, systemWithTools, userTurn, toolTurn, parseToolCall, extractCode, routeToCode, CODE_BASE, KEV, kevText, kevOptions, kevStateIds, kevQuestionIds, kevAnswer };
