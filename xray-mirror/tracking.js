// Adaptive, time-based low-pass filtering (One Euro). No frame-rate-dependent lerp.
export class AdaptiveFilter {
  constructor(minCutoff = 1.8, beta = 0.06) { this.minCutoff = minCutoff; this.beta = beta; this.reset(); }
  reset() { this.t = null; this.value = 0; this.raw = 0; this.velocity = 0; }
  next(value, time) {
    if (!Number.isFinite(value)) return this.value;
    if(time === this.t) return this.value;
    if (this.t === null || time - this.t > 300 || time <= this.t) {
      this.t = time; this.value = this.raw = value; this.velocity = 0; return value;
    }
    const dt = Math.max(0.001, (time - this.t) / 1000);
    const alpha = hz => 1 / (1 + 1 / (2 * Math.PI * hz * dt));
    this.velocity += alpha(1) * ((value - this.raw) / dt - this.velocity);
    this.value += alpha(this.minCutoff + this.beta * Math.abs(this.velocity)) * (value - this.value);
    this.raw = value; this.t = time;
    return this.value;
  }
}
export const smoothAlpha = (dt, cutoff) => 1 - Math.exp(-2 * Math.PI * cutoff * Math.max(0.001, dt));
export const visiblePoint = p => !!p && Number.isFinite(p.x + p.y + p.z) &&
  (p.visibility ?? 1) >= 0.55 && (p.presence ?? 1) >= 0.55 && p.x > -0.05 && p.x < 1.05 && p.y > -0.05 && p.y < 1.05;
