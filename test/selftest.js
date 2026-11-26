// Self-test without any audio files: a synthetic voice-like signal (gliding
// harmonics with syllable-like loudness) is marked and must be detected;
// the same signal unmarked must not be. run: npm test
const assert = require('assert');
const { createMarker, detect } = require('../lib/aimark');

function voiceLike(rate, seconds, seed) {
  let s = seed; const r = () => ((s = (s * 1103515245 + 12345) % 2147483648) / 2147483648);
  const n = Math.round(rate * seconds), x = new Int16Array(n);
  let ph = 0;
  for (let i = 0; i < n; i++) {
    const t = i / rate, f0 = 110 + 40 * Math.sin(2 * Math.PI * 0.7 * t) + 20 * Math.sin(2 * Math.PI * 3.1 * t);
    ph += (2 * Math.PI * f0) / rate;
    let v = 0; for (let h = 1; h <= 30; h++) v += Math.sin(h * ph) / h;
    const env = Math.max(0, Math.sin(2 * Math.PI * 2.5 * t)) ** 0.5;
    x[i] = Math.round(4000 * env * v + 30 * (r() - 0.5));
  }
  return x;
}

for (const rate of [16000, 22050, 24000, 44100]) {
  const x = voiceLike(rate, 3, rate);
  const m = createMarker(rate);
  const y = Int16Array.from([...m.embed(x), ...m.flush()]);
  assert.strictEqual(y.length, x.length);
  const a = detect(y, rate), b = detect(x, rate);
  assert.ok(a.marked, `marked audio at ${rate} Hz not detected: ${JSON.stringify(a)}`);
  assert.ok(!b.marked, `unmarked audio at ${rate} Hz detected: ${JSON.stringify(b)}`);
  console.log(`${rate} Hz: marked z=${a.z}, unmarked z=${b.z}`);
}
console.log('self-test passed');
