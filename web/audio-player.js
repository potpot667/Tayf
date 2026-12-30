// Plays 48 kHz mono blocks without gaps (runs in the browser's audio thread).
// It keeps about 0.4 s in reserve. The radio's clock and the sound card's are never equal, so the
// reserve slowly grows or shrinks: the playing speed is adjusted by at most 0.5 % to hold it.
const TARGET = 0.4, TOO_MUCH = 1.0, TAPS = 16, PHASES = 256;
const BANK = Array.from({ length: PHASES + 1 }, (_, p) => {       // windowed-sinc interpolation
  const h = new Float32Array(TAPS); let sum = 0;
  for (let i = 0; i < TAPS; i++) {
    const x = i - (TAPS / 2 - 1) - p / PHASES, w = 0.5 + 0.5 * Math.cos((Math.PI * x) / (TAPS / 2));
    h[i] = (Math.abs(x) < 1e-9 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x)) * Math.max(0, w); sum += h[i];
  }
  return h.map((v) => v / sum);
});

class Player extends AudioWorkletProcessor {
  constructor(o) {
    super();
    this.ratio = o.processorOptions.fsIn / sampleRate;            // 1 unless the browser refused 48 kHz
    this.fsIn = o.processorOptions.fsIn;
    this.size = 1 << 18; this.ring = new Float32Array(this.size);
    this.dropouts = 0; this.dropped = 0; this.n = 0;
    this.clear();
    this.port.onmessage = (e) => {
      if (e.data === "flush") { this.dropouts = this.dropped = 0; return this.clear(); }
      const s = new Int16Array(e.data);
      for (let i = 0; i < s.length; i++) this.ring[(this.w + i) & (this.size - 1)] = s[i] / 32768;
      this.w += s.length;
      if (this.w - this.r > TOO_MUCH * this.fsIn) {               // far too much waiting (the tab slept): catch up
        this.r = this.w - TARGET * this.fsIn; this.dropped++; this.avg = TARGET * this.fsIn;
      }
    };
  }
  clear() { this.w = TAPS; this.r = 0; this.playing = false; this.avg = TARGET * this.fsIn; this.ring.fill(0); this.level = 0; }
  process(_, outputs) {
    const out = outputs[0][0], target = TARGET * this.fsIn, fill = this.w - this.r;
    if (!this.playing && fill >= target) { this.playing = true; this.avg = fill; }
    if (this.playing) {
      this.avg += (fill - this.avg) * 0.002;                      // smoothed over about a second
      const step = this.ratio * (1 + Math.max(-0.005, Math.min(0.005, 0.05 * (this.avg - target) / this.fsIn)));
      for (let i = 0; i < out.length; i++) {
        if (this.w - this.r < TAPS + 2) { this.playing = false; this.dropouts++; break; }
        const k = Math.floor(this.r), h = BANK[Math.round((this.r - k) * PHASES)];
        let v = 0;
        for (let j = 0; j < TAPS; j++) v += h[j] * this.ring[(k + j) & (this.size - 1)];
        this.level = Math.min(1, this.level + 0.004);             // short fade in
        out[i] = v * this.level; this.r += step;
      }
      if (!this.playing) this.level = 0;
    }
    if (++this.n % 100 === 0) this.port.postMessage({ reserve: (this.w - this.r) / this.fsIn, dropouts: this.dropouts, dropped: this.dropped, playing: this.playing });
    return true;
  }
}
registerProcessor("tayf-player", Player);
