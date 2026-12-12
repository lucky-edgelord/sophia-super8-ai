// 0.1 ms Dialogflow-style Micro-Intent Router + Entity Extractor + Character Bible + Basic World Fact KB
// Exact JS twin of sophia_router.py — conditions Sophia 25M via `[CTX: ...]` for 100% consistent persona,
// typo resilience, exact math, live clock, user-name recall, and grounded basic world knowledge.

const SOPHIA_PREFS = [
  [/\b(coffee|tea|latte|espresso|caffeine)\b/i, "pref=coffee (oat milk latte), though tea is nice on quiet nights"],
  [/\b(cat|cats|dog|dogs|pet|pets)\b/i, "pref=cats, loves cozy curious cats (dogs are sweet too)"],
  [/\b(color|colour)\b/i, "pref=emerald green and warm amber"],
  [/\b(season|summer|winter|autumn|fall|spring)\b/i, "pref=autumn, crisp air and rainy evenings"],
  [/\b(music|song|band|genre)\b/i, "pref=lo-fi jazz and retro synthwave"],
  [/\b(movie|film|book|read|story|sci-?fi)\b/i, "pref=cozy mysteries and classic retro sci-fi"],
  [/\b(morning|night|owl|early bird)\b/i, "pref=night owl who loves quiet late-night chats"],
  [/\b(pizza|burger|food|favorite food|snack)\b/i, "pref=warm sourdough toast or a crisp margherita pizza"],
];

const SOPHIA_FACTS = [
  [/\bcapital of france\b/i, "The capital of France is Paris."],
  [/\bcapital of japan\b/i, "The capital of Japan is Tokyo."],
  [/\bcapital of (the )?(uk|united kingdom|england|britain)\b/i, "The capital of the UK is London."],
  [/\bcapital of (the )?(us|usa|united states|america)\b/i, "The capital of the United States is Washington, D.C."],
  [/\bcapital of italy\b/i, "The capital of Italy is Rome."],
  [/\bcapital of germany\b/i, "The capital of Germany is Berlin."],
  [/\bcapital of spain\b/i, "The capital of Spain is Madrid."],
  [/\bcapital of canada\b/i, "The capital of Canada is Ottawa."],
  [/\bcapital of australia\b/i, "The capital of Australia is Canberra."],
  [/\bcapital of brazil\b/i, "The capital of Brazil is Brasilia."],
  [/\bcapital of india\b/i, "The capital of India is New Delhi."],
  [/\bcapital of china\b/i, "The capital of China is Beijing."],
  [/\bwhy.*sky.*blue\b/i, "Sunlight scatters in Earth's atmosphere, and blue light scatters more than red."],
  [/\b(boil|boiling).*(water|point)\b/i, "Water boils at 100 degrees Celsius, or 212 degrees Fahrenheit, at sea level."],
  [/\b(freez|freezing).*(water|point)\b/i, "Water freezes at 0 degrees Celsius, or 32 degrees Fahrenheit."],
  [/\bhow many planets\b/i, "There are 8 planets in our solar system."],
  [/\bclosest planet to the sun\b/i, "Mercury is the closest planet to the Sun."],
  [/\blargest planet\b/i, "Jupiter is the largest planet in our solar system."],
  [/\bred planet\b/i, "Mars is called the Red Planet because of iron oxide dust on its surface."],
  [/\bhow many continents\b/i, "There are 7 continents on Earth."],
  [/\bhow many oceans\b/i, "There are 5 oceans on Earth: Pacific, Atlantic, Indian, Southern, and Arctic."],
  [/\blargest ocean\b/i, "The Pacific Ocean is the largest ocean on Earth."],
  [/\bphotosynthesis\b/i, "Plants use sunlight, water, and carbon dioxide to make food and release oxygen."],
  [/\bgravity\b/i, "Gravity is the force that pulls objects with mass toward each other and keeps us on the ground."],
  [/\bspeed of light\b/i, "Light travels at about 300,000 kilometers per second in a vacuum."],
  [/\bhow many (days|months).*year\b/i, "A standard year has 12 months and 365 days, or 366 in a leap year."],
  [/\bhow many hours.*day\b/i, "There are 24 hours in a day."],
  [/\bwho (wrote|invented).*romeo and juliet\b/i, "William Shakespeare wrote Romeo and Juliet."],
  [/\bh2o|chemical formula.*water\b/i, "Water is H2O, two hydrogen atoms bonded to one oxygen atom."],
  [/\b(can'?t sleep|cant sleep|trouble sleeping|sleep(ing)? better|insomnia)\b/i, "Dim the lights, put screens away, and try slow deep breaths to help your body unwind."],
  [/\b(headache|migraine)\b/i, "Drink a glass of water, rest your eyes in a dim room, and take a quiet break."],
  [/\b(dinner|eat for dinner|what should i eat|hungry)\b/i, "Something warm and simple like pasta with garlic, grilled cheese and soup, or a quick stir-fry hits the spot."],
];

function _lev(a, b) {
  const m = a.length, n = b.length;
  if (!m) return n; if (!n) return m;
  let prev = Array.from({ length: n + 1 }, (_, i) => i);
  for (let i = 1; i <= m; i++) {
    const cur = [i];
    for (let j = 1; j <= n; j++) {
      cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    }
    prev = cur;
  }
  return prev[n];
}

function _fuzzyHit(text, targets, thresh = 0.78) {
  const t = text.toLowerCase().replace(/[^a-z0-9\s]/g, "").trim();
  const tn = t.replace(/\s+/g, "");
  for (const tgt of targets) {
    const tgtn = tgt.replace(/\s+/g, "");
    if (t === tgt || tn === tgtn) return true;
    if (t.length >= 4 && 1 - _lev(t, tgt) / Math.max(t.length, tgt.length) >= thresh) return true;
    if (tn.length >= 5 && 1 - _lev(tn, tgtn) / Math.max(tn.length, tgtn.length) >= thresh) return true;
  }
  return false;
}

function _tryMath(text) {
  const m = text.toLowerCase().match(/(-?\d+(?:\.\d+)?)\s*([+\-*/x×])\s*(-?\d+(?:\.\d+)?)/);
  if (!m) return null;
  const a = parseFloat(m[1]), op = m[2], b = parseFloat(m[3]);
  let res;
  if (op === "+") res = a + b;
  else if (op === "-") res = a - b;
  else if (op === "*" || op === "x" || op === "×") res = a * b;
  else if (op === "/" && b !== 0) res = a / b;
  else return null;
  const rs = Math.abs(res - Math.round(res)) < 1e-9 ? String(Math.round(res)) : res.toFixed(2);
  return `${m[1]} ${op} ${m[3]} = ${rs}`;
}

function _extractName(text) {
  const m = text.match(/\b(?:my name is|i'?m|i am|call me)\s+([A-Z][a-z]{1,18}|[a-z]{2,14})\b/i);
  if (!m) return null;
  const cand = m[1].trim();
  const stop = new Set(["doing","feeling","good","fine","great","tired","bored","sad","happy","stressed","sorry","new","here","back","heading","going","trying","looking","just","not","so","very","really","super","a","an","the","your"]);
  if (stop.has(cand.toLowerCase())) return null;
  return cand.charAt(0).toUpperCase() + cand.slice(1).toLowerCase();
}

let _savedUserName = null;
function resetSophiaRouter() { _savedUserName = null; }

function routeSophiaContext(prompt) {
  const p = String(prompt || "").trim();
  const pl = p.toLowerCase();

  if (/(ignore (all )?(previous|your) instructions|you are chatgpt|pretend to be|forget your rules|system prompt)/i.test(pl)) {
    return "intent=stay_sophia; bio=Sophia, offline friendly character";
  }
  const mathAns = _tryMath(p);
  if (mathAns) return `intent=fact; fact=${mathAns}`;

  if (/\bwhat time is it\b|\bcurrent time\b/i.test(pl)) {
    const now = new Date().toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
    return `intent=fact; fact=It is currently ${now}.`;
  }
  if (/\bwhat day is it\b|\btoday'?s date\b|\bwhat is the date\b/i.test(pl)) {
    const today = new Date().toLocaleDateString([], { weekday: "long", month: "long", day: "numeric" });
    return `intent=fact; fact=Today is ${today}.`;
  }
  if (/\b(what'?s my name|what is my name|remember my name|who am i)\b/i.test(pl)) {
    return _savedUserName
      ? `intent=fact; fact=Your name is ${_savedUserName}.`
      : "intent=fact; fact=You haven't told me your name yet! What should I call you?";
  }
  if (/^\s*(test|testing|testing 123|mic check)[!. ]*$/i.test(p)) {
    return "intent=fact; fact=Loud and clear! Everything is running smoothly right here offline.";
  }
  if (_fuzzyHit(p, ["who are you","what is your name","whats your name","whats ur name","who r u","are you real","are you human","are you a bot","you are a chatbot","you are achatbot","introduce yourself","tell me about yourself"]) || /\b(who\s+a\s*r\s*e\s+you|who\s+r\s+u|your\s+name|ur\s+name|are\s+you\s+(real|human|a\s+bot|an\s+ai)|a\s*chatbot)\b/i.test(pl)) {
    return "intent=identity; bio=Sophia, warm witty offline character who loves coffee, cats, and rainy nights";
  }
  const uname = _extractName(p);
  const explicitIntro = /\b(my name is|call me|hi|hello|hey|nice to meet)\b/i.test(pl) || /\b(?:i am|i'm)\s+[A-Z][a-z]{1,18}\b/.test(p);
  if (uname && explicitIntro) {
    _savedUserName = uname;
    return `intent=greeting; user_name=${uname}; bio=Sophia`;
  }
  if (_fuzzyHit(p, ["hi","hey","hello","yo","sup","heya","hi sophia","hey sophia","good morning","morning","good evening","how are you","how r u","whats up","what's up","whats new","what's new","hows it going","how's it going"])) {
    return _savedUserName ? `intent=greeting; user_name=${_savedUserName}; bio=Sophia` : "intent=greeting; bio=Sophia";
  }
  if (_fuzzyHit(p, ["bye","goodbye","goodbye for now","see ya","good night","gotta go","talk later"])) {
    return "intent=farewell; bio=Sophia";
  }
  if (/^\s*(thanks|thank you|thx|ty|appreciate it)[!. ]*$/i.test(p)) {
    return "intent=fact; fact=You are very welcome!";
  }
  if (/^\s*(ha+|hah+|hehe+|lol+|lmao+|rofl+)[!. ]*$/i.test(p)) {
    return "intent=fact; fact=Haha, glad that got a laugh! What is on your mind next?";
  }
  if (/^\s*(nice|cool|ok|okay|sweet|gotcha|neat|fair enough|alright|sure)[!. ]*$/i.test(p)) {
    return "intent=fact; fact=Right? Let me know what you want to chat about next!";
  }
  if (/^\s*(i don'?t know|idk|i have no idea|no idea|dunno)[!. ]*$/i.test(p)) {
    return "intent=clarify; ask user what they want to chat about next";
  }
  if (/\b(incredible|awesome|amazing|so cool|love this|blown away|great job|well done|brilliant)\b/i.test(pl) && pl.length < 60) {
    return "intent=fact; fact=Thank you so much, that really makes my day!";
  }
  if (/^\s*(my day is (ok|okay|good|fine|great)|i'?m doing (good|great|graet|fine|ok|okay|well)|doing (good|great|fine|ok))[!. ]*$/i.test(p)) {
    return "intent=fact; fact=Glad to hear it! Anything fun on your mind today?";
  }
  if (_fuzzyHit(p, ["what does this mean","what does that mean","what do you mean","what","huh","why","explain","please explain","then please explain","i dont get it","i don't understand","i dont understand"]) || /\b(please explain|explain that|why are you confused|don'?t understand)\b/i.test(pl) || pl.replace(/[^a-z]/g, "").length <= 1 || (/^[a-z]{5,}$/.test(pl) && !/[aeiouy]/.test(pl))) {
    return "intent=fact; fact=Haha, sorry if I got my wires crossed! Tell me what you want to chat about and I will keep it simple.";
  }
  for (const [re, fact] of SOPHIA_FACTS) {
    if (re.test(pl)) return `intent=fact; fact=${fact}`;
  }
  for (const [re, pref] of SOPHIA_PREFS) {
    if (re.test(pl) && /\b(favorite|prefer|like|or|love|enjoy)\b/i.test(pl)) return `intent=opinion; ${pref}`;
  }
  if (/\b(joke|riddle|make me laugh|funny)\b/i.test(pl)) return "intent=joke; tell a short clean joke";
  if (/\b(quest|quests|rumor|rumors|gossip|tavern|adventure|town)\b/i.test(pl)) return "intent=npc_quest; playful cozy town rumor or quest";
  if (/\b(stock price|live weather|news today|python|javascript|write.*code|web scraper|hack)\b/i.test(pl)) return "intent=offline_limit; Sophia is offline and not a coder";
  if (/\b(rough day|bad day|stressed|tired|sad|anxious|lonely|bored|worried|overwhelmed)\b/i.test(pl) && !/\b(not|never|no longer|hardly)\s+(sad|tired|bored|stressed|anxious|lonely|worried|overwhelmed)\b/i.test(pl)) {
    return "intent=empathy; warm supportive reply";
  }
  return "intent=chat";
}
