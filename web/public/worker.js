// tiny-voca-zh Web Worker: Client-side Mandarin Chinese TTS with ONNX Runtime Web.

const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
importScripts(ORT + "ort.wasm.min.js");

let session = null;
let config = null;
let pinyinDict = null;
let symbolToId = {};

const status = (text, progress) => postMessage({ type: "status", text, progress });

const INITIALS = [
  "zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l",
  "g", "k", "h", "j", "q", "x", "r", "z", "c", "s", "y", "w"
];

const DIGITS = { "0": "零", "1": "一", "2": "二", "3": "三", "4": "四", "5": "五", "6": "六", "7": "七", "8": "八", "9": "九" };
const UNITS = ["", "十", "百", "千"];
const BIG_UNITS = ["", "万", "亿"];

const MAPPING = {
  // 23 Initials
  "b": ["b"], "p": ["p"], "m": ["m"], "f": ["f"],
  "d": ["d"], "t": ["t"], "n": ["n"], "l": ["l"],
  "g": ["ɡ"], "k": ["k"], "h": ["h"],
  "j": ["dʒ", "iː"], "q": ["tʃ", "iː"], "x": ["ʃ", "iː"],
  "zh": ["dʒ"], "ch": ["tʃ"], "sh": ["ʃ"], "r": ["ɹ"],
  "z": ["z"], "c": ["t", "s"], "s": ["s"],
  "y": ["j"], "w": ["w"],

  // 38 Finals
  "a": ["ɑː"], "o": ["ɔː"], "e": ["ə"], "ê": ["ɛ"],
  "i": ["iː"], "u": ["uː"], "v": ["iː"],
  "ai": ["aɪ"], "ei": ["eɪ"], "ao": ["aʊ"], "ou": ["oʊ"],
  "ia": ["j", "ɑː"], "ie": ["j", "ɛ"], "iao": ["j", "aʊ"], "iu": ["j", "oʊ"],
  "ua": ["w", "ɑː"], "uo": ["w", "ɔː"], "uai": ["w", "aɪ"], "ui": ["w", "eɪ"],
  "ve": ["j", "ɛ"], "io": ["j", "ɔː"],
  "an": ["æ", "n"], "en": ["ə", "n"], "ang": ["ɑː", "ŋ"], "eng": ["ə", "ŋ"], "ong": ["ʊ", "ŋ"],
  "ian": ["j", "ɛ", "n"], "in": ["ɪ", "n"], "iang": ["j", "ɑː", "ŋ"], "ing": ["ɪ", "ŋ"], "iong": ["j", "ʊ", "ŋ"],
  "uan": ["w", "æ", "n"], "un": ["w", "ə", "n"], "uang": ["w", "ɑː", "ŋ"], "ueng": ["w", "ə", "ŋ"],
  "van": ["j", "ɛ", "n"], "vn": ["j", "ɪ", "n"],
  "er": ["ɚ"],

  // Punctuation
  ",": [","], ".": ["."], "?": ["?"], "!": ["!"], ";": [";"], ":": [":"],
  '"': ['"'], "'": ["'"], "(": ["("], ")": [")"], "—": ["—"], "…": ["…"]
};

function numToChineseSection(s) {
  let val = parseInt(s, 10);
  if (val === 0) return "";
  let res = "", zeroFlag = false;
  s = s.padStart(4, "0");
  for (let i = 0; i < 4; i++) {
    let d = parseInt(s[i], 10);
    let u = UNITS[3 - i];
    if (d !== 0) {
      if (zeroFlag) { res += "零"; zeroFlag = false; }
      res += DIGITS[s[i]] + u;
    } else if (res) {
      zeroFlag = true;
    }
  }
  if (res.startsWith("一十")) res = res.slice(1);
  return res;
}

function numToChinese(n) {
  if (n === 0) return "零";
  if (n < 0) return "负" + numToChinese(-n);
  let s = String(n);
  let groups = [];
  while (s.length > 0) {
    groups.push(s.slice(Math.max(0, s.length - 4)));
    s = s.slice(0, Math.max(0, s.length - 4));
  }
  let res = "";
  for (let i = 0; i < groups.length; i++) {
    let sec = numToChineseSection(groups[i]);
    if (sec) {
      res = sec + BIG_UNITS[i] + res;
    } else if (res && !res.startsWith("零")) {
      res = "零" + res;
    }
  }
  res = res.replace(/零+/g, "零").replace(/零+$/, "");
  if (res.startsWith("一十")) res = res.slice(1);
  return res || "零";
}

function normalizeDecimalOrInt(str) {
  str = String(str).trim();
  if (!str) return "零";
  if (str.includes(".")) {
    let parts = str.split(".");
    let p1 = parts[0];
    let p2 = parts[1] || "";
    let isNeg = p1.startsWith("-");
    if (isNeg) p1 = p1.slice(1);
    let prefix = isNeg ? "负" : "";
    let intPart = !p1 ? "零" : numToChinese(parseInt(p1, 10));
    let decPart = p2.split("").map(x => DIGITS[x] || x).join("");
    return prefix + intPart + (decPart ? "点" + decPart : "");
  }
  return numToChinese(parseInt(str, 10));
}

function normalizeNumbers(text) {
  text = text.replace(/(\d{2,4})年/g, (_, y) => y.split("").map(d => DIGITS[d] || d).join("") + "年");
  text = text.replace(/(?<!\d)(\d{1,2}):(\d{2})(?!\d)/g, (_, h, m) => {
    let hs = numToChinese(parseInt(h, 10));
    let mi = parseInt(m, 10);
    return hs + "点" + (mi === 0 ? "整" : (mi === 30 ? "半" : numToChinese(mi) + "分"));
  });
  text = text.replace(/(-?(?:\d+(\.\d+)?|\.\d+))\s*(?:℃|°[Cc])/g, (_, val) => {
    if (val.startsWith("-")) return "零下" + normalizeDecimalOrInt(val.slice(1)) + "摄氏度";
    return normalizeDecimalOrInt(val) + "摄氏度";
  });
  text = text.replace(/(-?)[¥￥](\d+(\.\d+)?|\.\d+)/g, (_, sign, val) => {
    let prefix = sign === "-" ? "负" : "";
    return prefix + normalizeDecimalOrInt(val) + "元";
  });
  text = text.replace(/(-?(?:\d+(\.\d+)?|\.\d+))%/g, (_, val) => {
    if (val.startsWith("-")) return "负百分之" + normalizeDecimalOrInt(val.slice(1));
    return "百分之" + normalizeDecimalOrInt(val);
  });
  text = text.replace(/(?<!\d)(\d+)\/(\d+)(?!\d)/g, (_, n, d) => numToChinese(parseInt(d, 10)) + "分之" + numToChinese(parseInt(n, 10)));
  text = text.replace(/(?<![a-zA-Z0-9])(-?)(\d+)?\.(\d+)(?!\d)/g, (_, sign, i, d) => {
    let prefix = sign === "-" ? "负" : "";
    let intVal = i ? numToChinese(parseInt(i, 10)) : "零";
    return prefix + intVal + "点" + d.split("").map(x => DIGITS[x] || x).join("");
  });
  text = text.replace(/(?<!\d)\d{7,}(?!\d)/g, m => m.split("").map(x => DIGITS[x] || x).join(""));
  text = text.replace(/(?<![a-zA-Z0-9])-(0|[1-9]\d*)(?!\d)/g, (_, n) => "负" + numToChinese(parseInt(n, 10)));
  text = text.replace(/(?<!\d)\d+(?!\d)/g, m => numToChinese(parseInt(m, 10)));
  return text;
}

function normalizePunct(text) {
  const map = {
    "：": ":", "；": ";", "，": ",", "。": ".", "！": "!", "？": "?",
    "“": '"', "”": '"', "‘": "'", "’": "'", "（": "(", "）": ")",
    "【": "(", "】": ")", "《": '"', "》": '"', "、": ",", "—": "—", "……": "…", "～": "—"
  };
  for (let k in map) text = text.replaceAll(k, map[k]);
  return text;
}

function splitPinyin(pyStr) {
  pyStr = pyStr.toLowerCase().trim();
  if (!pyStr) return ["", "", 0];
  let tone = 5;
  let last = pyStr.slice(-1);
  if (/\d/.test(last)) {
    tone = parseInt(last, 10) || 5;
    pyStr = pyStr.slice(0, -1);
  }
  pyStr = pyStr.replace(/ü/g, "v").replace(/u:/g, "v");
  if (/^[jqxy]/.test(pyStr)) {
    let p = pyStr[0], rest = pyStr.slice(1);
    if (rest === "u") rest = "v";
    else if (rest === "ue") rest = "ve";
    else if (rest === "uan") rest = "van";
    else if (rest === "un") rest = "vn";
    pyStr = p + rest;
  }
  let init = "";
  for (let i of INITIALS) {
    if (pyStr.startsWith(i)) {
      init = i;
      pyStr = pyStr.slice(i.length);
      break;
    }
  }
  let fin = pyStr;
  if (fin === "ue") fin = "ve";
  else if (fin === "uen") fin = "un";
  else if (fin === "uei") fin = "ui";
  else if (fin === "iou") fin = "iu";

  if (fin === "i") {
    if (["zh", "ch", "sh", "r"].includes(init)) fin = "ir";
    else if (["z", "c", "s"].includes(init)) fin = "iz";
  }
  return [init, fin, tone];
}

function phonemize(text) {
  text = normalizeNumbers(text);
  text = normalizePunct(text);
  let parsed = [];
  for (let i = 0; i < text.length; i++) {
    let ch = text[i];
    if (/[\s,.\?!;:\"\'()—…]/.test(ch)) {
      if (!/\s/.test(ch)) parsed.push([ch, "", "", 0]);
    } else if (pinyinDict && pinyinDict[ch]) {
      let py = pinyinDict[ch];
      let [init, fin, tone] = splitPinyin(py);
      parsed.push([ch, init, fin, tone]);
    }
  }

  // Tone Sandhi
  for (let i = 0; i < parsed.length; i++) {
    let [ch, init, fin, tone] = parsed[i];
    let next = i + 1 < parsed.length ? parsed[i + 1] : null;
    let nextTone = next ? next[3] : 0;
    if (next && ch === next[0]) parsed[i + 1][3] = 5;
    if ("的地得了吗呢吧啊呀哪么们子头啦嘛".includes(ch)) parsed[i][3] = 5;
    if (ch === "不") {
      let prevCh = i > 0 ? parsed[i - 1][0] : "";
      let nextCh = next ? next[0] : "";
      if (prevCh && nextCh && prevCh === nextCh && !"一二三四五六七八九十零百千万亿".includes(prevCh)) {
        parsed[i][3] = 5;
      } else if (nextTone === 4) {
        parsed[i][3] = 2;
      }
    }
    if (ch === "一") {
      let prevCh = i > 0 ? parsed[i - 1][0] : "";
      let nextCh = next ? next[0] : "";
      if (prevCh && nextCh && prevCh === nextCh && !"一二三四五六七八九十零百千万亿".includes(prevCh)) {
        parsed[i][3] = 5;
      } else if (prevCh && ("第周初".includes(prevCh) || prevCh === "礼拜")) {
        parsed[i][3] = 1;
      } else if (nextTone === 4) {
        parsed[i][3] = 2;
      } else if (nextTone >= 1 && nextTone <= 3) {
        parsed[i][3] = 4;
      }
    }
  }
  for (let i = 0; i < parsed.length - 1; i++) {
    if (parsed[i][3] === 3 && parsed[i + 1][3] === 3) parsed[i][3] = 2;
  }

  let tokens = ["<bos>"];
  let ids = [symbolToId["<bos>"] || 1];
  let stress = [0];

  for (let [ch, init, fin, tone] of parsed) {
    if (!init && !fin) {
      if (ch in symbolToId) {
        tokens.push(ch);
        ids.push(symbolToId[ch]);
        stress.push(0);
      }
    } else {
      let t = Math.max(0, Math.min(tone || 0, 5));
      if (init && init in symbolToId) {
        tokens.push(init);
        ids.push(symbolToId[init]);
        stress.push(t);
      }
      if (fin && fin in symbolToId) {
        tokens.push(fin);
        ids.push(symbolToId[fin]);
        stress.push(t);
      }
    }
  }
  tokens.push("<eos>");
  ids.push(symbolToId["<eos>"] || 2);
  stress.push(0);
  return { tokens, ids, stress };
}

async function load() {
  try {
    status("正在加载模型配置…", 0.1);
    config = await (await fetch("assets/config.json")).json();
    for (let i = 0; i < config.symbols.length; i++) {
      symbolToId[config.symbols[i]] = i;
    }

    status("正在加载汉语拼音词典…", 0.3);
    pinyinDict = await (await fetch("assets/pinyin_dict.json")).json();

    status("正在加载已训练的语音合成模型…", 0.6);
    ort.env.wasm.wasmPaths = ORT;
    ort.env.wasm.numThreads = 2;
    const modelVer = (config && config.step) ? (config.step + "_schroeder") : "40002";
    const modelResponse = await fetch("assets/model.onnx?v=" + modelVer);
    const modelBuffer = await modelResponse.arrayBuffer();

    status("正在初始化推理引擎…", 0.9);
    session = await ort.InferenceSession.create(modelBuffer, { executionProviders: ["wasm"] });

    status("就绪", 1.0);
    postMessage({ type: "ready", config });
  } catch (err) {
    postMessage({ type: "error", error: err.message });
  }
}

function limitPeak(samples, peak = 0.99) {
  let loudest = 0;
  for (let i = 0; i < samples.length; i++) {
    let abs = Math.abs(samples[i]);
    if (abs > loudest) loudest = abs;
  }
  if (loudest > peak && loudest > 0) {
    let scale = peak / loudest;
    for (let i = 0; i < samples.length; i++) {
      samples[i] *= scale;
    }
  }
  return samples;
}

async function synthesizeSentence(text, voiceIdx, speed, pitchShift, pitchRange) {
  const p = phonemize(text);
  if (p.ids.length <= 2) return null;

  const N = p.ids.length;
  const tokensTensor = new ort.Tensor("int64", BigInt64Array.from(p.ids.map(BigInt)), [1, N]);
  const stressTensor = new ort.Tensor("int64", BigInt64Array.from(p.stress.map(BigInt)), [1, N]);
  const voiceTensor = new ort.Tensor("int64", BigInt64Array.from([BigInt(voiceIdx)]), [1]);
  const speedTensor = new ort.Tensor("float32", Float32Array.from([speed]), [1]);
  const pitchShiftTensor = new ort.Tensor("float32", Float32Array.from([pitchShift]), [1]);
  const pitchRangeTensor = new ort.Tensor("float32", Float32Array.from([pitchRange]), [1]);

  const feeds = {
    tokens: tokensTensor,
    stress: stressTensor,
    voice: voiceTensor,
    speed: speedTensor,
    pitch_shift: pitchShiftTensor,
    pitch_range: pitchRangeTensor
  };

  const results = await session.run(feeds);
  const audioData = new Float32Array(results.audio.data);
  return limitPeak(audioData);
}


function splitSentences(text) {
  return text.split(/([。！？!?；;\n]+[”’\'"\)）】》]*)/).reduce((acc, part, idx, arr) => {
    if (idx % 2 === 0) {
      let punct = arr[idx + 1] || "";
      let s = (part + punct).trim();
      if (s) acc.push(s);
    }
    return acc;
  }, []);
}

const DEFAULT_VOICE_ALIASES = {
  "F1": "F1", "FEMALE": "F1", "F": "F1", "SERENA": "F1", "标准女声": "F1", "女声": "F1",
  "M1": "M1", "MALE": "M1", "M": "M1", "UNCLE_FU": "M1", "标准男声": "M1", "男声": "M1",
  "F2": "F2", "YUJIE": "F2", "VIVIAN": "F2", "ELENA": "F2", "御姐": "F2", "御姐音": "F2",
  "F3": "F3", "SHAONV": "F3", "MIA": "F3", "ANNA": "F3", "少女": "F3", "少女音": "F3"
};

const DEFAULT_VOICE_PROFILES = {
  "F1": { speaker_slot: "F1", speed: 1.0, pitch_shift: -0.0265, pitch_range: 1.0 },
  "M1": { speaker_slot: "M1", speed: 1.0, pitch_shift: 0.0710, pitch_range: 1.0 },
  "F2": { speaker_slot: "F1", speed: 0.985, pitch_shift: -0.3036, pitch_range: 0.95 },
  "F3": { speaker_slot: "F1", speed: 1.03, pitch_shift: 0.1165, pitch_range: 1.20 }
};

function resolveVoiceParams(voice, speed = 1.0, pitchShift, pitchRange = 1.0, activeConfig = config) {
  const raw = (voice || "F1").trim().toUpperCase();
  const aliases = (activeConfig && activeConfig.voice_aliases) ? activeConfig.voice_aliases : DEFAULT_VOICE_ALIASES;
  const canonical = aliases[raw] || DEFAULT_VOICE_ALIASES[raw] || raw;
  const voices = (activeConfig && Array.isArray(activeConfig.voices)) ? activeConfig.voices : null;

  if (canonical === "M2") {
    console.warn("Voice M2 is not yet trained in current checkpoint; falling back to M1.");
    let m1Idx = voices ? voices.indexOf("M1") : -1;
    if (m1Idx < 0) m1Idx = 1;
    return {
      voiceIdx: m1Idx,
      effectiveSpeed: (typeof speed === "number") ? speed : 1.0,
      effectivePitchShift: (typeof pitchShift === "number") ? pitchShift : 0.0,
      effectivePitchRange: (typeof pitchRange === "number") ? pitchRange : 1.0
    };
  }

  const profiles = (activeConfig && activeConfig.voice_profiles) ? activeConfig.voice_profiles : DEFAULT_VOICE_PROFILES;
  const profile = profiles[canonical] || DEFAULT_VOICE_PROFILES[canonical] || DEFAULT_VOICE_PROFILES["F1"];
  const slot = profile.speaker_slot || canonical;
  let voiceIdx = voices ? voices.indexOf(slot) : -1;
  if (voiceIdx < 0) {
    voiceIdx = (slot === "M1") ? 1 : 0;
  }
  const defaultSpeed = (typeof profile.speed === "number") ? profile.speed : 1.0;
  const defaultPitchShift = (typeof profile.pitch_shift === "number") ? profile.pitch_shift : 0.0;
  const defaultPitchRange = (typeof profile.pitch_range === "number") ? profile.pitch_range : 1.0;
  const effectiveSpeed = (typeof speed === "number") ? speed * defaultSpeed : defaultSpeed;
  const effectivePitchShift = (typeof pitchShift === "number") ? pitchShift : defaultPitchShift;
  const effectivePitchRange = (typeof pitchRange === "number") ? pitchRange * defaultPitchRange : defaultPitchRange;
  return { voiceIdx, effectiveSpeed, effectivePitchShift, effectivePitchRange };
}

onmessage = async (e) => {
  const msg = e.data;
  if (msg.type === "load") {
    await load();
  } else if (msg.type === "speak") {
    const { id, text, voice, speed = 1.0, pitchShift, pitchRange = 1.0 } = msg;
    const sents = splitSentences(text);
    const { voiceIdx, effectiveSpeed, effectivePitchShift, effectivePitchRange } = resolveVoiceParams(
      voice, speed, pitchShift, pitchRange
    );
    let fullAudio = [];
    let totalSamples = 0;
    const startTime = performance.now();

    for (let i = 0; i < sents.length; i++) {
      const sent = sents[i];
      const audio = await synthesizeSentence(sent, voiceIdx, effectiveSpeed, effectivePitchShift, effectivePitchRange);
      if (audio && audio.length > 0) {
        fullAudio.push(audio);
        totalSamples += audio.length;
        postMessage({
          type: "sentence",
          id,
          sentenceIndex: i,
          totalSentences: sents.length,
          samples: audio,
          sampleRate: config.sample_rate
        });
      }
    }

    const elapsed = (performance.now() - startTime) / 1000;
    const audioSeconds = totalSamples / config.sample_rate;
    const merged = new Float32Array(totalSamples);
    let offset = 0;
    for (let c of fullAudio) {
      merged.set(c, offset);
      offset += c.length;
    }

    postMessage({
      type: "done",
      id,
      samples: merged,
      sampleRate: config.sample_rate,
      duration: audioSeconds,
      elapsed,
      rtf: elapsed / Math.max(audioSeconds, 0.01)
    });
  }
};
