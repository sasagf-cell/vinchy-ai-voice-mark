// Machine-readable marking of Vinchy's synthetic speech (EU AI Act Art. 50(2)).
//
// A "patchwork" watermark in the frequency domain. Pairs of narrow frequencies
// (A, B) between 600 and 4000 Hz come from a public key. In every 40 ms frame
// Vinchy makes A a little louder and B a little quieter. The ear does not notice;
// a detector that averages log(|A| / |B|) over many frames sees a clear shift that
// unmarked speech does not have.
//
// Frequencies are defined in Hz and frames in milliseconds, so the mark is the
// same at any sample rate (Mistral 24 kHz, ElevenLabs 22.05 kHz, macOS say) and
// survives resampling, volume changes and moderate compression. It does not
// survive pitch shifting or deliberate removal: the key is public on purpose,
// so anyone can check Vinchy's speech (see README.md).
//
// Streaming: embed() takes int16 chunks of any size and returns marked samples
// with a delay of one frame; flush() returns the rest. Splitting the input
// differently gives exactly the same output.

const KEY = 'vinchy-ai-voice-v1';
const FRAME_MS = 40;
const DEPTH = 0.2; // A raised to 1.2x, B lowered to 0.8x (about ±1.6 dB on two narrow frequencies), about 19 dB below the speech

// Deterministic pseudo-random numbers from a text key (mulberry32 over a string hash).
function rng(key) {
  let h = 1779033703 ^ key.length;
  for (let i = 0; i < key.length; i++) { h = Math.imul(h ^ key.charCodeAt(i), 3432918353); h = (h << 13) | (h >>> 19); }
  let a = h >>> 0;
  return () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

// Pairs of frequencies in Hz: one pair per 100 Hz slot from 500 to 4500 Hz.
// A and B are 50 Hz apart (the first zero of a 40 ms Hann window, so raising A
// does not leak into B). Which one is A comes from the key, so the natural tilt
// of speech averages out over the pairs.
const GAP = 2000 / FRAME_MS;
function pairsFor(key = KEY) {
  const r = rng(key), pairs = [];
  for (let base = 500; base + 100 <= 4500; base += 100) {
    const lo = base + 10 + r() * 30, hi = lo + GAP;
    pairs.push(r() < 0.5 ? [lo, hi] : [hi, lo]);
  }
  return pairs;
}

// Sample rates outside 8-192 kHz are refused: a 0 Hz header from an untrusted
// file would otherwise make the frame length 0 and the loops never end.
function frameLen(rate) {
  if (!Number.isFinite(rate) || rate < 8000 || rate > 192000) throw new Error(`unsupported sample rate: ${rate}`);
  return Math.round((rate * FRAME_MS) / 1000) & ~1;
}

function hann(n) { const w = new Float64Array(n); for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n); return w; }

// Complex amplitude of frequency f (Hz) in a windowed frame.
function probe(frame, w, wsum, f, rate) {
  const k = (2 * Math.PI * f) / rate;
  let re = 0, im = 0;
  for (let i = 0; i < frame.length; i++) { const v = frame[i] * w[i]; re += v * Math.cos(k * i); im -= v * Math.sin(k * i); }
  return { amp: (2 * Math.hypot(re, im)) / wsum, phase: Math.atan2(im, re) };
}

function createMarker(rate, { key = KEY, depth = DEPTH } = {}) {
  const L = frameLen(rate), H = L / 2;
  const w = hann(L); let wsum = 0; for (const v of w) wsum += v;
  const pairs = pairsFor(key);
  const trig = pairs.map(([a, b]) => [a, b].map((f) => {
    const k = (2 * Math.PI * f) / rate, c = new Float64Array(L), s = new Float64Array(L);
    for (let i = 0; i < L; i++) { c[i] = Math.cos(k * i); s[i] = Math.sin(k * i); }
    return { c, s };
  }));
  let input = new Float64Array(0); // samples not yet emitted, starting at absolute index `base`
  let acc = new Float64Array(0); // watermark added to `input`, same indexing
  let base = 0, nextFrame = 0; // absolute start of the next frame to process

  function append(x) {
    const ni = new Float64Array(input.length + x.length); ni.set(input); ni.set(x, input.length); input = ni;
    const na = new Float64Array(input.length); na.set(acc); acc = na;
  }
  const B = Math.max(1, Math.round(rate * 0.005)); // 5 ms blocks for the loudness cap
  const add = new Float64Array(L);
  function processFrame(start) {
    const off = start - base, frame = input.subarray(off, off + L);
    add.fill(0);
    pairs.forEach(([fa, fb], p) => {
      for (const [gain, t] of [[depth, trig[p][0]], [-depth, trig[p][1]]]) {
        let re = 0, im = 0;
        for (let i = 0; i < L; i++) { const v = frame[i] * w[i]; re += v * t.c[i]; im -= v * t.s[i]; }
        const amp = (2 * Math.hypot(re, im)) / wsum, ph = Math.atan2(im, re);
        if (amp < 1e-9) continue;
        // Add gain × (the component already there): cos(k i + ph) = c cos ph − s sin ph
        const ca = gain * amp * Math.cos(ph), sa = gain * amp * Math.sin(ph);
        for (let i = 0; i < L; i++) add[i] += w[i] * (ca * t.c[i] - sa * t.s[i]);
      }
    });
    // Loudness cap: in every 5 ms block the mark stays at least 10 dB below the
    // speech in that same block, so it never sounds in the quiet just before a word.
    for (let b0 = 0; b0 < L; b0 += B) {
      const b1 = Math.min(L, b0 + B);
      let es = 0, ea = 0;
      for (let i = b0; i < b1; i++) { es += (frame[i] * w[i]) ** 2; ea += add[i] ** 2; }
      const g = ea > 0 ? Math.min(1, 0.316 * Math.sqrt(es / ea)) : 1;
      for (let i = b0; i < b1; i++) acc[off + i] += add[i] * g;
    }
  }
  function take(n) {
    const out = new Int16Array(n);
    for (let i = 0; i < n; i++) { const v = Math.round(input[i] + acc[i]); out[i] = v > 32767 ? 32767 : v < -32768 ? -32768 : v; }
    input = input.slice(n); acc = acc.slice(n); base += n;
    return out;
  }
  return {
    rate,
    // int16 samples in, marked int16 samples out (may be shorter: one frame of delay).
    embed(i16) {
      append(Float64Array.from(i16));
      while (nextFrame + L <= base + input.length) { processFrame(nextFrame); nextFrame += H; }
      // Samples before nextFrame are final (no later frame reaches them).
      return take(Math.max(0, nextFrame - base));
    },
    flush() {
      const end = base + input.length;
      if (end > nextFrame) { append(new Float64Array(nextFrame + L - end)); while (nextFrame + L <= base + input.length) { processFrame(nextFrame); nextFrame += H; } }
      const out = take(Math.max(0, end - base));
      input = new Float64Array(0); acc = new Float64Array(0); base = end;
      return out;
    },
  };
}

// Per pair, the average over voiced frames of log(|A| / |B|).
function pairMeans(samples, rate, key) {
  const L = frameLen(rate), H = L / 2, w = hann(L);
  let wsum = 0; for (const v of w) wsum += v;
  const pairs = pairsFor(key), sums = new Float64Array(pairs.length);
  let floor = 0; for (let i = 0; i < samples.length; i++) floor += samples[i] * samples[i];
  floor = Math.sqrt(floor / Math.max(1, samples.length)) * 0.05; // skip near-silent frames
  let frames = 0;
  for (let s = 0; s + L <= samples.length; s += H) {
    const frame = samples.subarray(s, s + L);
    let e = 0; for (let i = 0; i < L; i++) e += frame[i] * frame[i];
    if (Math.sqrt(e / L) < floor) continue;
    frames++;
    pairs.forEach(([fa, fb], p) => {
      const a = probe(frame, w, wsum, fa, rate).amp, b = probe(frame, w, wsum, fb, rate).amp;
      sums[p] += Math.log((a + 1e-6) / (b + 1e-6));
    });
  }
  return { means: Array.from(sums, (v) => v / Math.max(1, frames)), frames };
}

// Detection by a sign-permutation test: the real score is the mean over pairs of
// log(|A| / |B|). Without the mark, flipping the sign of random pairs gives scores
// from the same distribution, so z (real against 2000 random flips) is about
// N(0, 1). With the mark, the real score stands far out. z > 4 = marked.
function detect(samples, rate, { key = KEY, flips = 2000 } = {}) {
  const x = samples instanceof Float64Array ? samples : Float64Array.from(samples);
  const { means, frames } = pairMeans(x, rate, key);
  const n = means.length, real = means.reduce((s, v) => s + v, 0) / n;
  const r = rng('flips'), fake = [];
  for (let k = 0; k < flips; k++) { let s = 0; for (const v of means) s += r() < 0.5 ? v : -v; fake.push(s / n); }
  const m = fake.reduce((s, v) => s + v, 0) / flips;
  const sd = Math.sqrt(fake.reduce((s, v) => s + (v - m) ** 2, 0) / flips) || 1e-9;
  const z = (real - m) / sd;
  return { marked: z > 4 && frames >= 8, z: +z.toFixed(2), frames, seconds: +(x.length / rate).toFixed(2), key };
}

module.exports = { createMarker, detect, pairsFor, KEY, FRAME_MS, DEPTH };
