'use strict';

// Concurrent, snapshot-consistent evaluation.
//
// HTTP evaluate requests arrive concurrently but each one alone is a purely
// CPU-bound pass over the whole stored key/value data.  Running them back to
// back on the single event loop makes N overlapping batches cost N times a
// single batch, even though they ask for largely the same queries.  This
// module turns evaluation into a cooperative, per-session(-and-shard-snapshot)
// job:
//
//   * Every request captures the shard set and the locked prefix arrays at the
//     moment the gateway has finished reading it.  That snapshot is what the
//     batch computes against, so a shard removal or a same-number rewrite that
//     happens later affects only batches collected afterwards.
//   * Requests collected against the same snapshot share one EvalGroup.  A
//     query is evaluated at most once per snapshot; results are cached and
//     handed to every request that asked for it, in that request's own order
//     (duplicates included).  Arithmetic is identical to a lone sequential
//     evaluation, so results match it bit for bit.
//   * The group yields to the event loop between small slices of work, so
//     shard mutations (and their responses) can be handled while a large batch
//     is still running.  The snapshot keeps the old payload alive, so the
//     running batch is unaffected by the mutation.
//   * A disconnected client only loses its own waiter; the shared group keeps
//     computing for the others.

const { performance } = require('node:perf_hooks');
const { Accumulator } = require('./attention');

// Milliseconds of work between yields.  Small enough that an interleaved
// mutation gets serviced promptly even during a multi-hundred-ms batch, large
// enough that scheduling overhead stays in the noise.
const SLICE_MS = 8;
// Positions per work() call.  Purely a granularity knob: the time check (and
// therefore the yield) happens between calls.
const POSITIONS_PER_SLICE = 512;

function yieldToLoop() {
  return new Promise((resolve) => setImmediate(resolve));
}

// Streaming evaluation of one query over one immutable snapshot.
//
// The visit order is exactly the sequential order: prefix positions by
// ascending index, then shards by ascending shard number, positions by
// ascending index.  The same Accumulator is fed the same logits and the same
// value vectors in the same order, so the final numbers are indistinguishable
// from `Gateway#evaluate` evaluating this query alone.
class QueryPass {
  constructor(prefix, shards, query) {
    this.prefix = prefix;
    this.shards = shards;
    this.query = query;
    const dim = prefix.dim;
    this.dim = dim;
    const scale = 1 / Math.sqrt(dim);
    this.scale = scale;
    const q = query.vector;
    this.q = q;
    this.qs = new Float64Array(dim);
    for (let d = 0; d < dim; d++) this.qs[d] = q[d] * scale;

    this.acc = new Accumulator(dim);
    this.prefixSteps = 0;
    this.shardSteps = 0;
    this.prefixPos = 0;
    this.shardIdx = 0;
    this.shardPos = 0;
  }

  done() {
    return this.prefixPos >= this.prefix.length && this.shardIdx >= this.shards.length;
  }

  // Advance over at most `maxPositions` positions.  Masked-out positions are
  // skipped before any arithmetic, exactly as in the sequential evaluator.
  work(maxPositions) {
    let processed = 0;
    const dim = this.dim;
    while (processed < maxPositions) {
      if (this.prefixPos < this.prefix.length) {
        const i = this.prefixPos;
        this.prefixPos += 1;
        processed += 1;
        if (this.prefix.mask[i] !== 1) continue;
        const off = i * dim;
        let dot = 0;
        for (let d = 0; d < dim; d++) dot += this.qs[d] * this.prefix.keys[off + d];
        this.acc.add(dot, this.prefix.vals, off);
        this.prefixSteps += 1;
        continue;
      }
      if (this.shardIdx >= this.shards.length) break;
      const shard = this.shards[this.shardIdx];
      if (this.shardPos >= shard.length) {
        this.shardIdx += 1;
        this.shardPos = 0;
        continue;
      }
      const i = this.shardPos;
      this.shardPos += 1;
      processed += 1;
      if (shard.mask[i] !== 1) continue;
      const sd = shard.dim;
      const off = i * sd;
      let sscale = this.scale;
      if (sd !== dim) sscale = 1 / Math.sqrt(sd);
      let dot = 0;
      if (sd === dim) {
        const qs = this.qs;
        const sk = shard.keys;
        for (let d = 0; d < dim; d++) dot += qs[d] * sk[off + d];
      } else {
        const q = this.q;
        const sk = shard.keys;
        for (let d = 0; d < dim; d++) dot += q[d] * sk[off + d] * sscale;
      }
      this.acc.add(dot, shard.vals, off);
      this.shardSteps += 1;
    }
    return processed;
  }

  result() {
    const output = this.acc.output();
    const logPartition = this.acc.logPartition();
    return {
      query: this.query.qid,
      version: this.query.version,
      dim: this.dim,
      steps: this.acc.steps,
      validSteps: this.acc.steps,
      stepCount: this.acc.steps,
      prefixSteps: this.prefixSteps,
      shardSteps: this.shardSteps,
      shards: this.shards.length,
      logPartition,
      logZ: logPartition,
      logPartitionValue: logPartition,
      output,
      values: output,
      weighted: output,
      normalized: output,
    };
  }
}

class EvalGroup {
  constructor(epoch, prefixVersion, shards) {
    this.epoch = epoch;
    // Hold the payload arrays themselves rather than the version object.  A
    // session close or a retirement during a running batch may null the
    // version's fields; the snapshot stays valid either way.
    this.prefix = {
      version: prefixVersion.version,
      dim: prefixVersion.dim,
      length: prefixVersion.length,
      mask: prefixVersion.mask,
      keys: prefixVersion.keys,
      vals: prefixVersion.vals,
    };
    this.shards = shards;
    this.dim = this.prefix.dim;
    this.queries = new Map(); // qid -> Query (only ones requested by some waiter)
    this.results = new Map(); // qid -> completed result
    this.pending = new Set(); // queued or currently being evaluated
    this.queue = []; // qids waiting for their (unique) pass
    this.waiters = new Set();
    this.running = false;
    this.scheduled = false;
  }

  // Register one request's ordered query ids.  `requested` maps every id of
  // this request to its Query object.  Resolves with results in `ids` order.
  attach(ids, requested) {
    return new Promise((resolve, reject) => {
      const waiter = { ids, resolve, reject, done: false };
      this.waiters.add(waiter);
      for (const qid of ids) {
        if (this.results.has(qid) || this.pending.has(qid)) continue;
        const query = requested.get(qid);
        this.pending.add(qid);
        this.queries.set(qid, query);
        this.queue.push(qid);
      }
      // When the group is idle there is no in-progress batch whose response
      // could overtake an interleaved mutation, so an already-complete answer
      // can be delivered right away.  While running we defer to the next
      // yield, which gives pending I/O a turn first.
      if (!this.running) this._flush();
      this._schedule();
    });
  }

  _flush() {
    if (this.waiters.size === 0) return;
    for (const waiter of this.waiters) {
      if (waiter.done) continue;
      let ready = true;
      for (const qid of waiter.ids) {
        if (!this.results.has(qid)) {
          ready = false;
          break;
        }
      }
      if (!ready) continue;
      waiter.done = true;
      this.waiters.delete(waiter);
      const out = new Array(waiter.ids.length);
      for (let i = 0; i < waiter.ids.length; i++) out[i] = this.results.get(waiter.ids[i]);
      waiter.resolve(out);
    }
  }

  _schedule() {
    if (this.running || this.scheduled || this.queue.length === 0) return;
    this.scheduled = true;
    // Wait one turn before starting so that requests collected in the same
    // event-loop iteration join this batch instead of starting their own
    // overlapping passes.
    setImmediate(() => {
      this.scheduled = false;
      if (this.running || this.queue.length === 0) return;
      this.running = true;
      this._run().catch((e) => this._fail(e));
    });
  }

  async _run() {
    let last = performance.now();
    try {
      while (this.queue.length > 0) {
        const qid = this.queue.shift();
        const query = this.queries.get(qid);
        const pass = new QueryPass(this.prefix, this.shards, query);
        while (!pass.done()) {
          pass.work(POSITIONS_PER_SLICE);
          if (performance.now() - last >= SLICE_MS) {
            await yieldToLoop();
            last = performance.now();
            this._flush();
          }
        }
        this.results.set(qid, pass.result());
        this.pending.delete(qid);
        if (performance.now() - last >= SLICE_MS) {
          await yieldToLoop();
          last = performance.now();
          this._flush();
        }
      }
      // Always give the loop a turn before answering, even when the whole
      // batch fit into one slice: a mutation that arrived with the batch then
      // has its response written first.
      await yieldToLoop();
      this._flush();
      await yieldToLoop();
      this._flush();
    } catch (e) {
      this._fail(e);
    } finally {
      this.running = false;
      if (this.queue.length > 0) this._schedule();
      this._flush();
    }
  }

  _fail(err) {
    for (const waiter of this.waiters) {
      if (waiter.done) continue;
      waiter.done = true;
      waiter.reject(err);
    }
    this.waiters.clear();
    this.queue.length = 0;
    this.pending.clear();
  }
}

module.exports = { EvalGroup, QueryPass, SLICE_MS };
