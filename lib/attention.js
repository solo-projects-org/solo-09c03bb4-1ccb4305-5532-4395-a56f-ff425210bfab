'use strict';

// Streaming masked attention.
//
// For a query row i we compute s_i = (q_i . k_i) / sqrt(D) and combine logits
// with a running log-sum-exp.  The QK^T matrix is never stored: only the
// running maximum, the running normaliser and one D-vector accumulator exist
// per query, regardless of how many steps (prefix positions + shard positions)
// participate.
//
// Masked-out positions are skipped *before* the dot product, so a value such as
// 1e9 sitting behind a 0 mask can never be multiplied into a sum and can never
// overflow or poison the result.  The accumulation order is fixed (prefix
// positions by index, then shards by ascending shard number, positions by
// index) so splitting or merging shards is bit-order stable up to the final
// rounding, which is well inside the required 1e-9.

class Accumulator {
  constructor(dim) {
    this.dim = dim;
    this.max = -Infinity;
    this.sum = 0;
    this.acc = new Float64Array(dim);
    this.steps = 0;
  }

  // Add one participating step: logit and its D-dimensional value vector.
  add(logit, value, valueOffset) {
    // A legal but extreme key can overflow a dot product.  Saturate instead of
    // propagating +-Infinity, which would make exp(logit - max) NaN.
    if (!Number.isFinite(logit)) {
      logit = logit > 0 ? Number.MAX_VALUE : -Number.MAX_VALUE;
    }
    if (this.steps === 0 || logit > this.max) {
      const shift = this.max === -Infinity ? 0 : Math.exp(this.max - logit);
      if (shift !== 0) {
        for (let d = 0; d < this.dim; d++) this.acc[d] *= shift;
        this.sum *= shift;
      } else {
        this.acc.fill(0);
        this.sum = 0;
      }
      this.max = logit;
    }
    const w = Math.exp(logit - this.max);
    if (w !== 0) {
      if (valueOffset === undefined) {
        for (let d = 0; d < this.dim; d++) this.acc[d] += w * value[d];
      } else {
        for (let d = 0; d < this.dim; d++) this.acc[d] += w * value[valueOffset + d];
      }
      this.sum += w;
    }
    this.steps += 1;
    return w;
  }

  logPartition() {
    return this.steps === 0 ? null : this.max + Math.log(this.sum);
  }

  output() {
    const out = new Array(this.dim);
    if (this.steps === 0 || this.sum === 0) {
      for (let d = 0; d < this.dim; d++) out[d] = 0;
      return out;
    }
    for (let d = 0; d < this.dim; d++) out[d] = this.acc[d] / this.sum;
    return out;
  }
}

// Scale-correct dot product over D raw coordinates.
function dotScaled(q, qOff, k, kOff, dim, scale) {
  let s = 0;
  for (let d = 0; d < dim; d++) s += q[qOff + d] * k[kOff + d];
  return s * scale;
}

module.exports = { Accumulator, dotScaled };
