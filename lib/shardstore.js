'use strict';

// Variable-length, masked key/value shards.
//
// A shard belongs to a session and is addressed by an integer shard number.
// Each shard carries its own length L, a 0/1 mask of length L, and L key
// vectors plus L value vectors of dimension D.  Only positions whose mask is 1
// ever participate in attention.
//
// The store never materialises a (queries x shards x steps) matrix: evaluation
// streams shard payloads into a per-query rolling accumulator.  Removal is a
// single map delete, so it is O(1) in the shard length and never touches the
// payload.  Duplicate shard numbers are rejected: a write only succeeds for an
// unused number, and a failed write leaves the existing shard untouched.

class Shard {
  constructor(id, length, dim, mask, keys, vals) {
    this.id = id;
    this.length = length;
    this.dim = dim;
    this.mask = mask;
    this.keys = keys;
    this.vals = vals;
    this.steps = 0;
    for (let i = 0; i < length; i++) if (mask[i] === 1) this.steps += 1;
    this.bytes = length * dim * 8 * 2;
  }
}

class ShardStore {
  constructor() {
    this.records = new Map(); // sid -> Map<number, Shard>
    this.count = 0;
    this.payloadBytes = 0;
  }

  _session(sid, create) {
    let m = this.records.get(sid);
    if (!m && create) {
      m = new Map();
      this.records.set(sid, m);
    }
    return m;
  }

  has(sid, id) {
    const m = this.records.get(sid);
    return !!(m && m.has(id));
  }

  // Insert a new shard.  Returns false (and changes nothing) for a duplicate id.
  add(sid, id, length, dim, mask, keys, vals) {
    const m = this._session(sid, true);
    if (m.has(id)) return false;
    const shard = new Shard(id, length, dim, mask, keys, vals);
    m.set(id, shard);
    this.count += 1;
    this.payloadBytes += shard.bytes;
    return shard;
  }

  get(sid, id) {
    const m = this.records.get(sid);
    return m ? m.get(id) : undefined;
  }

  // O(1): drop the map entry; the payload is left to the collector.
  remove(sid, id) {
    const m = this.records.get(sid);
    if (!m) return null;
    const shard = m.get(id);
    if (!shard) return null;
    m.delete(id);
    if (m.size === 0) this.records.delete(sid);
    this.count -= 1;
    this.payloadBytes -= shard.bytes;
    return shard;
  }

  removeSession(sid) {
    const m = this.records.get(sid);
    if (!m) return 0;
    const n = m.size;
    this.count -= n;
    for (const shard of m.values()) this.payloadBytes -= shard.bytes;
    this.records.delete(sid);
    return n;
  }

  list(sid) {
    const m = this.records.get(sid);
    if (!m) return [];
    const out = Array.from(m.values());
    out.sort((a, b) => a.id - b.id);
    return out;
  }

  // ---- persistence -------------------------------------------------------

  exportSessions() {
    const out = [];
    for (const [sid, m] of this.records) {
      const shards = [];
      for (const s of m.values()) {
        shards.push({
          shard: s.id,
          length: s.length,
          dim: s.dim,
          mask: Array.from(s.mask),
          keys: Array.from(s.keys),
          vals: Array.from(s.vals),
        });
      }
      shards.sort((a, b) => a.shard - b.shard);
      out.push({ sid, shards });
    }
    return out;
  }

  importSession(sid, shards) {
    for (const s of shards || []) {
      const mask = Uint8Array.from(s.mask);
      const keys = Float64Array.from(s.keys);
      const vals = Float64Array.from(s.vals);
      this.add(sid, s.shard, s.length, s.dim, mask, keys, vals);
    }
  }
}

module.exports = { ShardStore, Shard };
