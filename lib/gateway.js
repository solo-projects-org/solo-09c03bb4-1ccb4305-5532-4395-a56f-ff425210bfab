'use strict';

const fs = require('node:fs');
const path = require('node:path');
const { ShardStore } = require('./shardstore');
const { Accumulator } = require('./attention');
const { toId, isUint, parseMask, parseRows } = require('./validate');
const { badRequest, notFound, conflict } = require('./errors');
const { config } = require('./config');

const MAX_PREFIX_LEN = 1 << 20;
const MAX_SHARD_LEN = 1 << 24;

function countOnes(mask) {
  let n = 0;
  for (let i = 0; i < mask.length; i++) if (mask[i] === 1) n += 1;
  return n;
}

// A prefix version is an immutable (keys, values, mask) block of `length`
// positions in D dimensions.  It is reference-counted by the sessions and
// queries bound to it so that retiring it never disturbs work in progress.
class PrefixVersion {
  constructor(version, length, dim, keys, vals, mask) {
    this.version = version;
    this.length = length;
    this.dim = dim;
    this.keys = keys;
    this.vals = vals;
    this.mask = mask;
    this.retired = false;
    this.released = false;
    this.bound = 0;
    this.steps = countOnes(mask);
  }

  release() {
    if (this.released) return false;
    this.keys = null;
    this.vals = null;
    this.mask = null;
    this.released = true;
    return true;
  }
}

class Prefix {
  constructor(pid) {
    this.pid = pid;
    this.versions = new Map();
    this.live = new Set();
    this.latest = 0;
  }

  residentCount() {
    let n = 0;
    for (const v of this.versions.values()) if (!v.released) n += 1;
    return n;
  }
}

// A query is one D-dimensional vector registered in a session.  The session's
// locked prefix version decides D for the whole session.
class Query {
  constructor(qid, version, dim, vector) {
    this.qid = qid;
    this.version = version;
    this.dim = dim;
    this.vector = vector;
  }
}

class Session {
  constructor(sid, prefix, version) {
    this.sid = sid;
    this.prefix = prefix;
    this.version = version;
    this.queries = new Map();
    this.closed = false;
    this.createdAt = Date.now();
  }
}

class Gateway {
  constructor(opts) {
    this.cfg = config(opts);
    this.prefixes = new Map();
    this.sessions = new Map();
    this.shards = new ShardStore();
    this.versionSeq = 0;
    this.totalRefs = 0;
    this._dirty = false;
    this._flushTimer = null;
    this._load();
  }

  // ---- persistence -------------------------------------------------------

  _load() {
    const file = this.cfg.stateFile;
    if (!file) return;
    let snap;
    try {
      snap = JSON.parse(fs.readFileSync(file, 'utf8'));
    } catch (e) {
      return;
    }
    try {
      this.versionSeq = snap.versionSeq || 0;
      for (const p of snap.prefixes || []) {
        const pre = new Prefix(p.pid);
        for (const v of p.versions || []) {
          const pv = new PrefixVersion(
            v.version,
            v.length,
            v.dim,
            Float64Array.from(v.keys || []),
            Float64Array.from(v.vals || []),
            Uint8Array.from(v.mask || [])
          );
          pv.retired = !!v.retired;
          pre.versions.set(v.version, pv);
          if (!pv.retired) pre.live.add(v.version);
          if (v.version > pre.latest) pre.latest = v.version;
        }
        this.prefixes.set(p.pid, pre);
      }
      for (const s of snap.sessions || []) {
        const sess = new Session(s.sid, s.prefix, s.version);
        this.sessions.set(s.sid, sess);
        const pre = this.prefixes.get(s.prefix);
        const pv = pre && pre.versions.get(s.version);
        if (pv) this._ref(pv, 1);
        for (const q of s.queries || []) {
          const qv = pre && pre.versions.get(q.version);
          if (!qv) continue;
          const query = new Query(q.query, q.version, q.dim, Float64Array.from(q.vector || q.q || []));
          sess.queries.set(q.query, query);
          this._ref(qv, 1);
        }
        this.shards.importSession(s.sid, s.shards);
      }
    } catch (e) {
      this.prefixes.clear();
      this.sessions.clear();
      this.versionSeq = 0;
    }
  }

  _ref(pv, delta) {
    pv.bound += delta;
    this.totalRefs += delta;
  }

  _snapshot() {
    const prefixes = [];
    for (const p of this.prefixes.values()) {
      const versions = [];
      for (const v of p.versions.values()) {
        if (v.released) {
          versions.push({ version: v.version, length: v.length, dim: v.dim, retired: true, released: true, mask: [], keys: [], vals: [] });
          continue;
        }
        versions.push({
          version: v.version,
          length: v.length,
          dim: v.dim,
          retired: v.retired,
          mask: Array.from(v.mask),
          keys: Array.from(v.keys),
          vals: Array.from(v.vals),
        });
      }
      prefixes.push({ pid: p.pid, live: Array.from(p.live), latest: p.latest, versions });
    }
    const sessions = [];
    for (const s of this.sessions.values()) {
      const queries = [];
      for (const q of s.queries.values()) {
        queries.push({ query: q.qid, version: q.version, dim: q.dim, vector: Array.from(q.vector) });
      }
      sessions.push({ sid: s.sid, prefix: s.prefix, version: s.version, queries, shards: this.shards.list(s.sid).map(shardSnapshot) });
    }
    return { versionSeq: this.versionSeq, prefixes, sessions };
  }

  _markDirty() {
    this._dirty = true;
    if (this._flushTimer || !this.cfg.stateFile) return;
    this._flushTimer = setTimeout(() => {
      this._flushTimer = null;
      this._flush();
    }, 25);
    if (this._flushTimer.unref) this._flushTimer.unref();
  }

  _flush() {
    if (!this._dirty || !this.cfg.stateFile) return;
    this._dirty = false;
    try {
      const file = this.cfg.stateFile;
      fs.mkdirSync(path.dirname(path.resolve(file)), { recursive: true });
      const tmp = file + '.tmp.' + process.pid;
      fs.writeFileSync(tmp, JSON.stringify(this._snapshot()));
      fs.renameSync(tmp, file);
    } catch (e) {
      this._dirty = true;
    }
  }

  flushSync() {
    if (this._flushTimer) {
      clearTimeout(this._flushTimer);
      this._flushTimer = null;
    }
    if (this.cfg.stateFile) {
      this._dirty = true;
      this._flush();
    }
  }

  // ---- prefixes ----------------------------------------------------------

  // Body: {prefix, keys, vals|values, mask, dim?, length?}
  // `keys`/`vals` may be flat (length*D) or a list of length rows of D.
  publishPrefix(body) {
    const b = body || {};
    const pid = toId('prefix', pick(b, ['prefix', 'id', 'pid', 'name']));
    const mask = parseMask('mask', b.mask);
    const length = b.length === undefined ? mask.length : b.length;
    if (!isUint(length, MAX_PREFIX_LEN)) {
      throw badRequest('invalid_length', 'length must be an integer in [0, ' + MAX_PREFIX_LEN + ']');
    }
    if (mask.length !== length) throw badRequest('length_mismatch', 'mask length must equal length');
    if (length === 0) throw badRequest('invalid_prefix', 'a prefix must contain at least one position');

    const keyRaw = b.keys !== undefined ? b.keys : (b.key !== undefined ? b.key : b.bits);
    const valRaw = b.vals !== undefined ? b.vals : (b.values !== undefined ? b.values : (b.value !== undefined ? b.value : keyRaw));
    if (keyRaw === undefined) throw badRequest('missing_keys', 'keys are required');
    const keyBlock = parseRows('keys', keyRaw, length, b.dim);
    const valBlock = parseRows('vals', valRaw, length, keyBlock.dim);
    if (countOnes(mask) === 0) {
      throw badRequest('all_zero_prefix', 'a prefix version must have at least one mask-1 position');
    }

    let pre = this.prefixes.get(pid);
    if (!pre) {
      pre = new Prefix(pid);
      this.prefixes.set(pid, pre);
    }
    const version = ++this.versionSeq;
    const pv = new PrefixVersion(version, length, keyBlock.dim, keyBlock.data, valBlock.data, mask);
    pre.versions.set(version, pv);
    pre.live.add(version);
    pre.latest = version;
    this._markDirty();
    return {
      prefix: pid,
      version,
      length,
      dim: keyBlock.dim,
      steps: pv.steps,
      liveVersions: pre.live.size,
      live: pre.live.size,
      residentVersions: pre.residentCount(),
      resident: pre.residentCount(),
    };
  }

  // Version list plus the resident-version count.
  getPrefix(pidRaw) {
    const pid = toId('prefix', pidRaw);
    const pre = this.prefixes.get(pid);
    if (!pre) throw notFound('unknown_prefix', 'prefix ' + pid + ' is not known');
    const versions = [];
    for (const v of pre.versions.values()) {
      versions.push({
        version: v.version,
        length: v.length,
        dim: v.dim,
        steps: v.steps,
        live: pre.live.has(v.version),
        retired: v.retired,
        released: v.released,
        resident: !v.released,
        bound: v.bound,
      });
    }
    versions.sort((a, b) => a.version - b.version);
    return {
      prefix: pid,
      latest: pre.latest,
      liveVersions: pre.live.size,
      live: pre.live.size,
      residentVersions: pre.residentCount(),
      resident: pre.residentCount(),
      versions,
    };
  }

  // Retire a version: no new session may bind it.  In-flight sessions keep
  // working; the payload is released once the last reference disappears.
  retireVersion(pidRaw, verRaw) {
    const pid = toId('prefix', pidRaw);
    const pre = this.prefixes.get(pid);
    if (!pre) throw notFound('unknown_prefix', 'prefix ' + pid + ' is not known');
    const ver = Number(verRaw);
    if (!Number.isSafeInteger(ver)) throw badRequest('invalid_version', 'version must be an integer');
    const pv = pre.versions.get(ver);
    if (!pv) throw notFound('unknown_version', 'version ' + ver + ' is not known');
    if (pv.retired) {
      return {
        prefix: pid,
        version: ver,
        retired: true,
        released: pv.released,
        resident: !pv.released,
        bound: pv.bound,
        liveVersions: pre.live.size,
        changed: false,
      };
    }
    pv.retired = true;
    pre.live.delete(ver);
    const released = this._maybeRelease(pv);
    this._markDirty();
    return {
      prefix: pid,
      version: ver,
      retired: true,
      released,
      resident: !pv.released,
      bound: pv.bound,
      liveVersions: pre.live.size,
      live: pre.live.size,
      residentVersions: pre.residentCount(),
      changed: true,
    };
  }

  _maybeRelease(pv) {
    if (pv.retired && !pv.released && pv.bound <= 0) return pv.release();
    return false;
  }

  // ---- sessions ----------------------------------------------------------

  // Body: {session, prefix, version?}
  openSession(body) {
    const b = body || {};
    const sid = toId('session', pick(b, ['session', 'sid', 'id']));
    if (this.sessions.has(sid)) throw conflict('session_exists', 'session ' + sid + ' is already open');
    const pid = toId('prefix', pick(b, ['prefix', 'pid']));
    const pre = this.prefixes.get(pid);
    if (!pre) throw notFound('unknown_prefix', 'prefix ' + pid + ' is not known');

    let version;
    if (b.version === undefined || b.version === null) {
      if (pre.live.size === 0) throw conflict('no_live_version', 'prefix ' + pid + ' has no live version');
      version = Math.max(...pre.live);
    } else {
      version = Number(b.version);
      if (!Number.isSafeInteger(version)) throw badRequest('invalid_version', 'version must be an integer');
      const pv = pre.versions.get(version);
      if (!pv) throw notFound('unknown_version', 'version ' + version + ' is not known');
      if (pv.retired) throw conflict('version_retired', 'version ' + version + ' is retired and cannot be bound');
    }
    const pv = pre.versions.get(version);
    const sess = new Session(sid, pid, version);
    this.sessions.set(sid, sess);
    this._ref(pv, 1);
    this._markDirty();
    return {
      session: sid,
      prefix: pid,
      version,
      length: pv.length,
      dim: pv.dim,
      steps: pv.steps,
    };
  }

  sessionInfo(sidRaw) {    const sid = toId('session', sidRaw);
    const sess = this.sessions.get(sid);
    if (!sess || sess.closed) throw notFound('unknown_session', 'session ' + sid + ' is not open');
    return {
      session: sid,
      prefix: sess.prefix,
      version: sess.version,
      queries: Array.from(sess.queries.keys()),
      shards: this.shards.list(sid).map((s) => s.id),
      closed: false,
    };
  }

  // Closing releases every reference held by the session (its locked version
  // and each registered query) and drops all of its shards.
  closeSession(sidRaw) {
    const sid = toId('session', sidRaw);
    const sess = this.sessions.get(sid);
    if (!sess || sess.closed) throw notFound('unknown_session', 'session ' + sid + ' is not open');
    const pre = this.prefixes.get(sess.prefix);
    const locked = pre && pre.versions.get(sess.version);
    if (locked) this._ref(locked, -1);
    for (const q of sess.queries.values()) {
      const qv = pre && pre.versions.get(q.version);
      if (qv) this._ref(qv, -1);
    }
    const shardsRemoved = this.shards.removeSession(sid);
    sess.closed = true;
    sess.queries.clear();
    this.sessions.delete(sid);
    let released = [];
    if (pre) {
      for (const v of pre.versions.values()) {
        if (this._maybeRelease(v)) released.push(v.version);
      }
    }
    this._markDirty();
    return {
      session: sid,
      closed: true,
      shardsRemoved,
      released,
      residentVersions: pre ? pre.residentCount() : 0,
    };
  }

  // Body: {query, q|vector|values|key?, version?}.  `q` is a D-dimensional
  // vector (a scalar is treated as the first coordinate with the rest zero).
  addQuery(sidRaw, body) {
    const b = body || {};
    const sid = toId('session', sidRaw);
    const sess = this.sessions.get(sid);
    if (!sess || sess.closed) throw notFound('unknown_session', 'session ' + sid + ' is not open');
    const pre = this.prefixes.get(sess.prefix);

    const qid = toId('query', pick(b, ['query', 'qid', 'id', 'name']));
    if (sess.queries.has(qid)) throw conflict('query_exists', 'query ' + qid + ' is already registered');

    // Every query in a session is evaluated against the version the session
    // locked; a different (even live) version is rejected so the registered
    // set is always consistent with the lock.
    if (b.version !== undefined && b.version !== null) {
      const version = Number(b.version);
      if (!Number.isSafeInteger(version)) throw badRequest('invalid_version', 'version must be an integer');
      if (version !== sess.version) {
        throw conflict('version_mismatch', 'query version must equal the session locked version ' + sess.version);
      }
    }
    const pv = pre.versions.get(sess.version);
    if (!pv || pv.released) throw conflict('version_released', 'version ' + sess.version + ' has been released');

    const raw = pick(b, ['q', 'vector', 'values', 'queryVector', 'key']);
    const vector = parseVector('q', raw, pv.dim);
    const query = new Query(qid, sess.version, pv.dim, vector);
    sess.queries.set(qid, query);
    this._ref(pv, 1);
    this._markDirty();
    return { session: sid, query: qid, version: sess.version, dim: pv.dim };
  }

  listQueries(sidRaw) {
    const sid = toId('session', sidRaw);
    const sess = this.sessions.get(sid);
    if (!sess || sess.closed) throw notFound('unknown_session', 'session ' + sid + ' is not open');
    return {
      session: sid,
      queries: Array.from(sess.queries.values()).map((q) => ({ query: q.qid, version: q.version, dim: q.dim })),
    };
  }

  // ---- shards ------------------------------------------------------------

  // Body: {shard, keys, vals|values, mask} or {shard, values|bits, mask}.
  // Duplicate numbers are rejected and leave the stored shard untouched.
  addShard(sidRaw, body) {
    const b = body || {};
    const sid = toId('session', sidRaw);
    const sess = this.sessions.get(sid);
    if (!sess || sess.closed) throw notFound('unknown_session', 'session ' + sid + ' is not open');

    const shardId = b.shard !== undefined ? b.shard : pick(b, ['id', 'number', 'index']);
    if (!isUint(shardId)) throw badRequest('invalid_shard', 'shard must be a non-negative integer');
    const mask = parseMask('mask', b.mask);
    if (mask.length === 0) throw badRequest('invalid_shard', 'a shard must contain at least one position');
    if (mask.length > MAX_SHARD_LEN) throw badRequest('invalid_shard', 'shard is too long');

    const pre = this.prefixes.get(sess.prefix);
    const pv = pre.versions.get(sess.version);
    if (!pv || pv.released) throw conflict('version_released', 'the session version has been released');

    const keyRaw = pick(b, ['keys', 'key', 'bits']);
    const valRaw = pick(b, ['vals', 'values', 'value', 'bits', 'keys']);
    if (keyRaw === undefined) throw badRequest('missing_keys', 'shard keys are required');
    const keyBlock = parseRows('keys', keyRaw, mask.length, pv.dim);
    const valBlock = parseRows('vals', valRaw, mask.length, pv.dim);

    if (this.shards.has(sid, shardId)) {
      throw conflict('duplicate_shard', 'shard ' + shardId + ' already exists in session ' + sid);
    }
    const shard = this.shards.add(sid, shardId, mask.length, keyBlock.dim, mask, keyBlock.data, valBlock.data);
    this._markDirty();
    return {
      session: sid,
      shard: shardId,
      length: shard.length,
      dim: shard.dim,
      steps: shard.steps,
    };
  }

  removeShard(sidRaw, shardRaw) {
    const sid = toId('session', sidRaw);
    const sess = this.sessions.get(sid);
    if (!sess || sess.closed) throw notFound('unknown_session', 'session ' + sid + ' is not open');
    const shardId = Number(shardRaw);
    if (!isUint(shardId)) throw badRequest('invalid_shard', 'shard must be a non-negative integer');
    const removed = this.shards.remove(sid, shardId);
    if (!removed) throw notFound('unknown_shard', 'shard ' + shardId + ' is not registered in session ' + sid);
    this._markDirty();
    return { session: sid, shard: shardId, removed: true };
  }

  listShards(sidRaw) {
    const sid = toId('session', sidRaw);
    const sess = this.sessions.get(sid);
    if (!sess || sess.closed) throw notFound('unknown_session', 'session ' + sid + ' is not open');
    return {
      session: sid,
      shards: this.shards.list(sid).map((s) => ({ shard: s.id, length: s.length, dim: s.dim, steps: s.steps })),
    };
  }

  // ---- evaluation --------------------------------------------------------

  // Body: {query} for one query, {queries: [...]} for a subset, or {} for all.
  evaluate(sidRaw, body) {
    const b = body || {};
    const sid = toId('session', sidRaw);
    const sess = this.sessions.get(sid);
    if (!sess || sess.closed) throw notFound('unknown_session', 'session ' + sid + ' is not open');

    let ids;
    let single = false;
    if (Array.isArray(b.queries)) {
      ids = b.queries.map((q) => (q !== null && typeof q === 'object' ? q.query : q));
    } else if (b.query !== undefined || b.qid !== undefined) {
      ids = [b.query !== undefined ? b.query : b.qid];
      single = true;
    } else {
      ids = Array.from(sess.queries.keys());
    }

    const results = [];
    for (const rawId of ids) {
      const qid = toId('query', rawId);
      const query = sess.queries.get(qid);
      if (!query) throw notFound('unknown_query', 'query ' + qid + ' is not registered in session ' + sid);
      results.push(this._evaluateOne(sess, query));
    }
    if (single) {
      return Object.assign({ session: sid }, results[0]);
    }
    const byId = {};
    for (const r of results) byId[r.query] = r;
    return { session: sid, results, queries: byId };
  }

  _evaluateOne(sess, query) {
    const pre = this.prefixes.get(sess.prefix);
    const pv = pre.versions.get(query.version);
    if (!pv) throw notFound('unknown_version', 'version ' + query.version + ' is not known');
    if (pv.released) throw conflict('version_released', 'version ' + query.version + ' has been released');

    const dim = pv.dim;
    const q = query.vector;
    // Pre-scale the query so that a large dot product cannot overflow before
    // the division by sqrt(D); the per-step formula stays identical no matter
    // how steps are grouped into shards.
    const scale = 1 / Math.sqrt(dim);
    const qs = new Float64Array(dim);
    for (let d = 0; d < dim; d++) qs[d] = q[d] * scale;

    const acc = new Accumulator(dim);

    // Prefix steps: only mask-1 positions participate.  Mask-0 positions are
    // skipped before any arithmetic, so their (possibly huge) keys and values
    // can never overflow or bias the result.
    const keys = pv.keys;
    const vals = pv.vals;
    const pMask = pv.mask;
    let prefixSteps = 0;
    for (let i = 0, n = pv.length; i < n; i++) {
      if (pMask[i] !== 1) continue;
      const off = i * dim;
      let dot = 0;
      for (let d = 0; d < dim; d++) dot += qs[d] * keys[off + d];
      acc.add(dot, vals, off);
      prefixSteps += 1;
    }

    // Shard steps, in ascending shard-number order.  Each shard contributes
    // only its own mask-1 positions; shard geometry (length, D) is its own.
    let shardSteps = 0;
    const shards = this.shards.list(sess.sid);
    for (const shard of shards) {
      const sm = shard.mask;
      const sk = shard.keys;
      const sv = shard.vals;
      const sd = shard.dim;
      let sscale = scale;
      if (sd !== dim) sscale = 1 / Math.sqrt(sd);
      for (let i = 0, n = shard.length; i < n; i++) {
        if (sm[i] !== 1) continue;
        const off = i * sd;
        let dot = 0;
        if (sd === dim) {
          for (let d = 0; d < dim; d++) dot += qs[d] * sk[off + d];
        } else {
          for (let d = 0; d < dim; d++) dot += q[d] * sk[off + d] * sscale;
        }
        acc.add(dot, sv, off);
        shardSteps += 1;
      }
    }

    const output = acc.output();
    const logPartition = acc.logPartition();
    const result = {
      query: query.qid,
      version: query.version,
      dim,
      steps: acc.steps,
      validSteps: acc.steps,
      stepCount: acc.steps,
      prefixSteps,
      shardSteps,
      shards: shards.length,
      logPartition,
      logZ: logPartition,
      logPartitionValue: logPartition,
      output,
      values: output,
      weighted: output,
      normalized: output,
    };
    return result;
  }

  // ---- introspection -----------------------------------------------------

  stats() {
    let queries = 0;
    for (const s of this.sessions.values()) queries += s.queries.size;
    return {
      prefixes: this.prefixes.size,
      sessions: this.sessions.size,
      queries,
      shards: this.shards.count,
      shardBytes: this.shards.payloadBytes,
      refs: this.totalRefs,
    };
  }

  health() {
    return { status: 'ok' };
  }
}

function pick(obj, keys) {
  for (const k of keys) {
    if (obj[k] !== undefined && obj[k] !== null) return obj[k];
  }
  return undefined;
}

function shardSnapshot(s) {
  return {
    shard: s.id,
    length: s.length,
    dim: s.dim,
    mask: Array.from(s.mask),
    keys: Array.from(s.keys),
    vals: Array.from(s.vals),
  };
}

// A query vector: a finite scalar (first coordinate) or D finite numbers.
function parseVector(name, raw, dim) {
  if (typeof raw === 'number') {
    if (!Number.isFinite(raw)) throw badRequest('invalid_' + name, name + ' must be finite');
    const out = new Float64Array(dim);
    if (dim > 0) out[0] = raw;
    return out;
  }
  if (Array.isArray(raw) && raw.length === 1 && Array.isArray(raw[0])) raw = raw[0];
  if (!Array.isArray(raw) && !ArrayBuffer.isView(raw)) {
    throw badRequest('invalid_' + name, name + ' must be a number or an array of ' + dim + ' numbers');
  }
  if (raw.length !== dim) {
    throw badRequest('dim_mismatch', name + ' must have ' + dim + ' coordinates');
  }
  const out = new Float64Array(dim);
  for (let d = 0; d < dim; d++) {
    const v = raw[d];
    if (typeof v !== 'number' || !Number.isFinite(v)) {
      throw badRequest('invalid_' + name, name + ' entries must be finite numbers');
    }
    out[d] = v;
  }
  return out;
}

module.exports = { Gateway };
