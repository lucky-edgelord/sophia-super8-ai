// Qwen pre-tokenizer: NFC-normalize, then split the text into pieces that are BPE-encoded independently
// (same regex as tokenizer.json's Split pre-tokenizer; the case-insensitive group is written out).
var QWEN_SPLIT = /'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD]|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;
// Qwen3.5 also keeps combining marks (\p{M}) attached to letters.
var QWEN35_SPLIT = /'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD]|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;
function pretokenize(text, family) { return text.normalize('NFC').match((family === 'qwen3.5' || family === 'supra') ? QWEN35_SPLIT : QWEN_SPLIT) || []; }
if (typeof module !== 'undefined') module.exports = { pretokenize };
