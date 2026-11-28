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

// Choose the assignment for both hands together. Classification alone can flip
// for a side-on palm, while wrist location alone is ambiguous at a crossing.
export function matchHands(detections, slots, aspect) {
  if (!detections.length) return [];
  function cost(hand, index) {
    const slot = slots[index];
    const fresh = slot.has && slot.uv.length;
    const expected = fresh ? slot.label : index === 0 ? 'Left' : 'Right';
    const mismatch = hand.label && hand.label !== expected ? hand.confidence * 0.09 : 0;
    if (!fresh) return 0.27 + mismatch;
    const wrist = hand.lm[0], previous = slot.uv[0];
    const distance = Math.hypot((wrist.x-previous.x)*aspect,wrist.y-previous.y);
    return distance + mismatch;
  }
  const straight = cost(detections[0],0) + (detections[1] ? cost(detections[1],1) : 0);
  const swapped = cost(detections[0],1) + (detections[1] ? cost(detections[1],0) : 0);
  return (straight <= swapped ? [0,1] : [1,0]).slice(0,detections.length);
}
