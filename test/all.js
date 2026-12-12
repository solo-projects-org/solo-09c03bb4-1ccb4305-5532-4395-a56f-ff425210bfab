'use strict';

const assert = require('node:assert');
const { Gateway } = require('../lib/gateway');
const { Accumulator } = require('../lib/attention');

let passed = 0;
const failures = [];
const pending = [];
function test(name, fn) {
  try {
    const out = fn();
    if (out && typeof out.then === 'function') {
      pending.push(out.then(() => {
        passed += 1;
        console.log('ok   ' + name);
      }, (e) => {
        failures.push({ name, e });
        console.log('FAIL ' + name + '\n     ' + (e && e.stack ? e.stack.split('\n').slice(0, 5).join('\n     ') : e));
      }));
      return;
    }
    passed += 1;
    console.log('ok   ' + name);
  } catch (e) {
    failures.push({ name, e });
    console.log('FAIL ' + name + '\n     ' + (e && e.stack ? e.stack.split('\n').slice(0, 5).join('\n     ') : e));
  }
}

function near(actual, expected, tol, label) {
  if (!(Math.abs(actual - expected) <= tol)) {
    throw new Error((label || 'value') + ': ' + actual + ' != ' + expected + ' (tol ' + tol + ')');
  }
}

function vecNear(a, b, tol, label) {
  assert.strictEqual(a.length, b.length, (label || '') + ' length');
  for (let i = 0; i < a.length; i++) near(a[i], b[i], tol, (label || 'vec') + '[' + i + ']');
}

function newGw() {
  return new Gateway({ stateFile: null });
}

function errorCode(fn) {
  try {
    fn();
  } catch (e) {
    return e.code;
  }
  return null;
}

async function errorCodeAsync(fn) {
  try {
    await fn();
  } catch (e) {
    return e.code;
  }
  return null;
}

// The 4-D example from the specification.
//   position 0: mask 1, key 1000, value 1
//   position 1: mask 0, key 1e9, value 9   (poison)
// query = 2 (i.e. [2,0,0,0]), D = 4, so the scale is 1/sqrt(4) = 1/2.
function setupSpecExample(gw) {
  // Row-major: position 0 = (1000,0,0,0) mask 1; position 1 = (1e9,0,0,0) mask 0.
  gw.publishPrefix({
    prefix: 'p',
    keys: [1000, 0, 0, 0, 1e9, 0, 0, 0],
    vals: [1, 0, 0, 0, 9, 0, 0, 0],
    mask: [1, 0],
  });
  gw.openSession({ session: 's', prefix: 'p' });
  gw.addQuery('s', { query: 'q', q: [2, 0, 0, 0] });
}

function specExpected() {
  // Two contributing steps: logits 1000 and 1002.
  const t = 1000;
  const u = 1002;
  const m = Math.max(t, u);
  const logZ = m + Math.log(Math.exp(t - m) + Math.exp(u - m));
  const out0 = (Math.exp(t - m) * 1 + Math.exp(u - m) * 3) / (Math.exp(t - m) + Math.exp(u - m));
  return { logZ, out0 };
}

test('spec example: 2 steps, log-partition 1002.126928, first dim 2.761594', async () => {
  const gw = newGw();
  setupSpecExample(gw);
  gw.addShard('s', { shard: 1, keys: [1002, 0, 0, 0], vals: [3, 0, 0, 0], mask: [1] });
  gw.addShard('s', { shard: 2, keys: [1900, 0, 0, 0], vals: [-5, 0, 0, 0], mask: [1] });

  gw.removeShard('s', '2');
  const r = await gw.evaluate('s', { query: 'q' });
  assert.strictEqual(r.steps, 2);
  const exp = specExpected();
  near(r.logPartition, 1002.126928, 1e-5, 'logPartition');
  near(r.logPartition, exp.logZ, 1e-9, 'logPartition exact');
  near(r.output[0], 2.761594, 1e-5, 'output[0]');
  near(r.output[0], exp.out0, 1e-9, 'output[0] exact');
  near(r.output[1], 0, 1e-12, 'output[1]');
});

test('poisoned 1e9 value behind mask 0 is ignored', async () => {
  const gw = newGw();
  setupSpecExample(gw);
  gw.addShard('s', { shard: 1, keys: [1002, 0, 0, 0], vals: [3, 0, 0, 0], mask: [1] });
  const r = await gw.evaluate('s', { query: 'q' });
  assert.strictEqual(r.steps, 2);
  // A naive implementation that multiplied the 1e9 value by a weight would
  // return Inf here.
  assert.ok(Number.isFinite(r.output[0]));
  assert.ok(Number.isFinite(r.logPartition));
  near(r.output[0], specExpected().out0, 1e-12);
});

// ---------------------------------------------------------------------------
// Split / merge invariance
// ---------------------------------------------------------------------------

function makeSteps(rand, dim, n) {
  const q = Array.from({ length: dim }, () => 0);
  q[0] = 1;
  const steps = [];
  for (let i = 0; i < n; i++) {
    const logit = Math.round((rand() * 2 - 1) * 40) / 10;
    const key = new Array(dim).fill(0);
    key[0] = logit * Math.sqrt(dim);
    const value = Array.from({ length: dim }, () => Math.round((rand() * 2 - 1) * 100) / 10);
    steps.push({ logit, key, value });
  }
  return { q, steps };
}

function random(seed) {
  let x = seed >>> 0;
  return () => {
    x ^= x << 13; x >>>= 0;
    x ^= x >> 17;
    x ^= x << 5; x >>>= 0;
    return x / 0x100000000;
  };
}

// Compute expectations directly from the ordered step list.
function reference(steps, dim) {
  const acc = new Accumulator(dim);
  for (const st of steps) acc.add(st.logit, st.value);
  return { logPartition: acc.logPartition(), output: acc.output(), steps: acc.steps };
}

// Put `steps` into a session as a prefix of `prefixCount` positions plus
// shards of the given sizes.
function buildSession(gw, q, steps, dim, prefixCount, shardSizes) {
  // A prefix must not be all-zero.  When the allocation would give it zero
  // positions, promote the first step into the prefix so the test remains
  // about split/merge invariance rather than prefix validity.
  if (prefixCount === 0) prefixCount = 1;
  const pmask = new Array(prefixCount).fill(1);
  const pkeys = new Array(prefixCount * dim).fill(0);
  const pvals = new Array(prefixCount * dim).fill(0);
  for (let i = 0; i < prefixCount; i++) {
    for (let d = 0; d < dim; d++) {
      pkeys[i * dim + d] = steps[i].key[d];
      pvals[i * dim + d] = steps[i].value[d];
    }
  }
  gw.publishPrefix({ prefix: 'P', keys: pkeys, vals: pvals, mask: pmask });
  gw.openSession({ session: 'S', prefix: 'P' });
  gw.addQuery('S', { query: 'Q', q });

  let offset = prefixCount;
  for (let s = 0; s < shardSizes.length; s++) {
    const n = shardSizes[s];
    if (n === 0) continue;
    const k = new Array(n * dim).fill(0);
    const v = new Array(n * dim).fill(0);
    for (let i = 0; i < n; i++) {
      for (let d = 0; d < dim; d++) {
        k[i * dim + d] = steps[offset + i].key[d];
        v[i * dim + d] = steps[offset + i].value[d];
      }
    }
    gw.addShard('S', { shard: s + 1, keys: k, vals: v, mask: new Array(n).fill(1) });
    offset += n;
  }
  assert.strictEqual(offset, steps.length, 'all steps assigned');
}

test('split / merge / order invariance (randomized)', async () => {
  const dim = 4;
  const rand = random(0x1234abcd);
  for (let trial = 0; trial < 40; trial++) {
    const n = 1 + Math.floor(rand() * 12);
    const { q, steps } = makeSteps(rand, dim, n);
    const ref = reference(steps, dim);

    const prefixCount = Math.max(1, Math.floor(rand() * n));
    const rest = n - prefixCount;
    // Partition the non-prefix steps into 0..4 shards.
    const nShards = Math.floor(rand() * 5);
    const sizes = new Array(nShards).fill(0);
    if (nShards > 0) for (let i = 0; i < rest; i++) sizes[Math.floor(rand() * nShards)] += 1;
    if (nShards === 0 && rest > 0) sizes.push(rest);

    const gw = newGw();
    buildSession(gw, q, steps, dim, prefixCount, sizes);
    const r = await gw.evaluate('S', { query: 'Q' });
    assert.strictEqual(r.steps, ref.steps, 'trial ' + trial + ' steps');
    near(r.logPartition, ref.logPartition, 1e-9, 'trial ' + trial + ' logPartition');
    vecNear(r.output, ref.output, 1e-9, 'trial ' + trial + ' output');
  }
});

test('shard insertion order does not matter', async () => {
  const dim = 4;
  const rand = random(99);
  const { q, steps } = makeSteps(rand, dim, 9);
  const ref = reference(steps, dim);

  // Steps 0..2 go into the prefix (it must not be all-zero), 3..8 into three
  // shards inserted in different orders.  Results must agree with each other
  // and with the serial reference.
  const prefix = { key: steps[0].key, value: steps[0].value };
  const parts = [steps.slice(1, 4), steps.slice(4, 7), steps.slice(7, 9)];
  let first = null;
  for (const order of [[0, 1, 2], [2, 0, 1], [1, 2, 0]]) {
    const gw = newGw();
    gw.publishPrefix({ prefix: 'P', keys: prefix.key.slice(), vals: prefix.value.slice(), mask: [1] });
    gw.openSession({ session: 'S', prefix: 'P' });
    gw.addQuery('S', { query: 'Q', q });
    for (let i = 0; i < 3; i++) {
      const part = parts[order[i]];
      const k = [], v = [];
      for (const st of part) { k.push(...st.key); v.push(...st.value); }
      gw.addShard('S', { shard: order[i] + 1, keys: k, vals: v, mask: part.map(() => 1) });
    }
    const r = await gw.evaluate('S', { query: 'Q' });
    near(r.logPartition, ref.logPartition, 1e-9, 'order ' + order);
    vecNear(r.output, ref.output, 1e-9, 'order ' + order);
    if (first === null) first = r;
  }
});

// ---------------------------------------------------------------------------
// Shard add / remove semantics
// ---------------------------------------------------------------------------

test('all-zero shard changes nothing; removal restores exactly', async () => {
  const gw = newGw();
  gw.publishPrefix({ prefix: 'p', keys: [1, 0, 0, 0, 0, 0, 0, 0], vals: [2, 0, 0, 0, 0, 0, 0, 0], mask: [1, 0] });
  gw.openSession({ session: 's', prefix: 'p' });
  gw.addQuery('s', { query: 'q', q: [1, 0, 0, 0] });
  const base = await gw.evaluate('s', { query: 'q' });

  gw.addShard('s', { shard: 5, keys: new Array(8).fill(1e9), vals: new Array(8).fill(1e9), mask: [0, 0] });
  const withZero = await gw.evaluate('s', { query: 'q' });
  assert.strictEqual(withZero.steps, base.steps);
  near(withZero.logPartition, base.logPartition, 1e-12);
  vecNear(withZero.output, base.output, 1e-12);

  gw.removeShard('s', '5');
  const after = await gw.evaluate('s', { query: 'q' });
  near(after.logPartition, base.logPartition, 1e-12);
  vecNear(after.output, base.output, 1e-12);
});

test('duplicate shard ids and unknown removals are rejected without changing state', async () => {
  const gw = newGw();
  setupSpecExample(gw);
  gw.addShard('s', { shard: 7, keys: [1, 0, 0, 0], vals: [3, 0, 0, 0], mask: [1] });
  const before = await gw.evaluate('s', { query: 'q' });

  assert.strictEqual(errorCode(() => gw.addShard('s', { shard: 7, keys: [9, 9, 9, 9], vals: [9, 9, 9, 9], mask: [1] })), 'duplicate_shard');
  assert.deepStrictEqual(await gw.evaluate('s', { query: 'q' }), before);

  assert.strictEqual(errorCode(() => gw.removeShard('s', '404')), 'unknown_shard');
  assert.deepStrictEqual(await gw.evaluate('s', { query: 'q' }), before);

  assert.strictEqual(errorCode(() => gw.addShard('s', { shard: 8, keys: [NaN, 0, 0, 0], vals: [1, 0, 0, 0], mask: [1] })), 'invalid_keys');
  assert.strictEqual(errorCode(() => gw.addShard('s', { shard: 8, keys: [1, 0, 0, 0], vals: [1, 0, 0, 0], mask: [2] })), 'invalid_mask');
  assert.strictEqual(errorCode(() => gw.addShard('s', { shard: 8, keys: [1, 0, 0, 0], vals: [1, 0, 0, 0], mask: [1, 1] })), 'dim_mismatch');
  assert.deepStrictEqual(await gw.evaluate('s', { query: 'q' }), before);
});

test('empty and all-zero prefixes are rejected', () => {
  const gw = newGw();
  assert.strictEqual(errorCode(() => gw.publishPrefix({ prefix: 'z', keys: [0, 0, 0, 0], vals: [0, 0, 0, 0], mask: [0] })), 'all_zero_prefix');
  assert.strictEqual(errorCode(() => gw.publishPrefix({ prefix: 'z', keys: [], vals: [], mask: [] })), 'invalid_prefix');
});

// ---------------------------------------------------------------------------
// Versioning / sessions
// ---------------------------------------------------------------------------

test('new version does not disturb an open session', async () => {
  const gw = newGw();
  setupSpecExample(gw);
  gw.addShard('s', { shard: 1, keys: [1002, 0, 0, 0], vals: [3, 0, 0, 0], mask: [1] });
  const before = await gw.evaluate('s', { query: 'q' });
  const v1 = gw.getPrefix('p').latest;

  // Publish a very different new version.
  gw.publishPrefix({ prefix: 'p', keys: [10, 0, 0, 0], vals: [7, 0, 0, 0], mask: [1] });
  const afterPublish = await gw.evaluate('s', { query: 'q' });
  near(afterPublish.logPartition, before.logPartition, 1e-12);
  vecNear(afterPublish.output, before.output, 1e-12);
  assert.strictEqual(gw.getPrefix('p').liveVersions, 2);

  // Retire the locked version: in-flight session is unaffected.
  gw.retireVersion('p', v1);
  const afterRetire = await gw.evaluate('s', { query: 'q' });
  near(afterRetire.logPartition, before.logPartition, 1e-12);
  vecNear(afterRetire.output, before.output, 1e-12);

  // A new query may still be registered while the session is open.
  gw.addQuery('s', { query: 'q2', q: [1, 0, 0, 0] });
  assert.strictEqual((await gw.evaluate('s', { query: 'q2' })).steps, 2);

  // New sessions may not bind the retired version, but default to latest live.
  assert.strictEqual(errorCode(() => gw.openSession({ session: 'n', prefix: 'p', version: v1 })), 'version_retired');
  assert.strictEqual(gw.openSession({ session: 'n2', prefix: 'p' }).version, v1 + 1);
});

test('retired version is released when the last reference closes', () => {
  const gw = newGw();
  setupSpecExample(gw);
  const v1 = gw.getPrefix('p').latest;
  gw.publishPrefix({ prefix: 'p', keys: [5, 0, 0, 0], vals: [1, 0, 0, 0], mask: [1] });

  let info = gw.getPrefix('p');
  assert.strictEqual(info.residentVersions, 2);
  const ret = gw.retireVersion('p', v1);
  assert.strictEqual(ret.released, false);
  assert.strictEqual(ret.resident, true);

  gw.closeSession('s');
  info = gw.getPrefix('p');
  const v1info = info.versions.find((v) => v.version === v1);
  assert.strictEqual(v1info.released, true);
  assert.strictEqual(info.residentVersions, 1);
  // A second retirement is idempotent.
  assert.strictEqual(gw.retireVersion('p', v1).released, true);
});

test('duplicate query / session rejected; dim labels are exact', async () => {
  const gw = newGw();
  setupSpecExample(gw);
  assert.strictEqual(errorCode(() => gw.addQuery('s', { query: 'q', q: [1, 0, 0, 0] })), 'query_exists');
  assert.strictEqual(errorCode(() => gw.openSession({ session: 's', prefix: 'p' })), 'session_exists');
  assert.strictEqual(errorCode(() => gw.addQuery('s', { query: 'bad', q: [1, 2] })), 'dim_mismatch');
  assert.strictEqual(errorCode(() => gw.addQuery('s', { query: 'bad', q: [Infinity, 0, 0, 0] })), 'invalid_q');
  assert.strictEqual(await errorCodeAsync(() => gw.evaluate('s', { query: 'nope' })), 'unknown_query');
  assert.strictEqual(errorCode(() => gw.openSession({ session: 'x', prefix: 'nope' })), 'unknown_prefix');
});

// ---------------------------------------------------------------------------
// Removal is O(1) in shard length
// ---------------------------------------------------------------------------

test('shard removal time does not grow with shard length', () => {
  const gw = newGw();
  gw.publishPrefix({ prefix: 'p', keys: [1, 0], vals: [1, 0], mask: [1] });
  gw.openSession({ session: 's', prefix: 'p' });
  gw.addQuery('s', { query: 'q', q: [1, 0] });

  function timeRemove(len) {
    const dim = 2;
    gw.addShard('s', { shard: len, keys: new Array(len * dim).fill(0.5), vals: new Array(len * dim).fill(1), mask: new Array(len).fill(1) });
    const t0 = process.hrtime.bigint();
    gw.removeShard('s', String(len));
    return Number(process.hrtime.bigint() - t0) / 1e6;
  }

  timeRemove(1000); // warm-up
  const small = Math.min(timeRemove(2000), timeRemove(2000), timeRemove(2000), timeRemove(2000));
  const large = Math.min(timeRemove(400000), timeRemove(400000), timeRemove(400000), timeRemove(400000));
  console.log('     remove: 2k=' + small.toFixed(3) + 'ms 400k=' + large.toFixed(3) + 'ms');
  assert.ok(large < Math.max(0.5, small * 4 + 0.5), 'removal scaled with shard length');
});

// ---------------------------------------------------------------------------
// Persistence
// ---------------------------------------------------------------------------

test('state round-trips through the state file', async () => {
  const os = require('node:os');
  const fs = require('node:fs');
  const path = require('node:path');
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'sag-'));
  const file = path.join(dir, 'state.json');

  const gw = new Gateway({ stateFile: file });
  setupSpecExample(gw);
  gw.addShard('s', { shard: 1, keys: [1002, 0, 0, 0], vals: [3, 0, 0, 0], mask: [1] });
  const before = await gw.evaluate('s', { query: 'q' });
  gw.flushSync();

  const gw2 = new Gateway({ stateFile: file });
  const after = await gw2.evaluate('s', { query: 'q' });
  near(after.logPartition, before.logPartition, 1e-12);
  vecNear(after.output, before.output, 1e-12);
  assert.strictEqual(after.steps, before.steps);
  fs.rmSync(dir, { recursive: true, force: true });
});

// ---------------------------------------------------------------------------
// Memory + throughput
// ---------------------------------------------------------------------------

test('64-D, 16 queries, 256 shards x 256 steps: bounded memory, correct steps', async () => {
  const dim = 64;
  const nQueries = 16;
  const nShards = 256;
  const shardLen = 256;
  const plen = 64;
  const gw = newGw();

  const pk = new Array(plen * dim);
  const pv = new Array(plen * dim);
  for (let i = 0; i < plen * dim; i++) { pk[i] = Math.sin(i) * 0.1; pv[i] = Math.cos(i) * 0.1; }
  gw.publishPrefix({ prefix: 'P', keys: pk, vals: pv, mask: new Array(plen).fill(1) });
  gw.openSession({ session: 'S', prefix: 'P' });
  for (let q = 0; q < nQueries; q++) {
    const v = new Array(dim).fill(0);
    v[q % dim] = 1;
    gw.addQuery('S', { query: 'q' + q, q: v });
  }

  if (global.gc) global.gc();
  const before = process.memoryUsage().rss;
  for (let s = 0; s < nShards; s++) {
    const k = new Array(shardLen * dim);
    const v = new Array(shardLen * dim);
    for (let i = 0; i < shardLen * dim; i++) {
      k[i] = ((i * 37 + s) % 200) / 1000;
      v[i] = ((i * 11 + s) % 200) / 1000;
    }
    gw.addShard('S', { shard: s, keys: k, vals: v, mask: new Array(shardLen).fill(1) });
  }
  if (global.gc) global.gc();
  const after = process.memoryUsage().rss;
  const deltaMiB = (after - before) / (1024 * 1024);
  console.log('     rss delta: ' + deltaMiB.toFixed(1) + ' MiB (payload floor 64 MiB)');
  // The payload itself is exactly 64 MiB.  Anything that materialised a dense
  // 16 x (64 + 256x256) attention matrix would be many GiB.
  assert.ok(deltaMiB < 256, 'memory grew by ' + deltaMiB + ' MiB');

  const t0 = Date.now();
  const r = await gw.evaluate('S', {});
  const dt = Date.now() - t0;
  assert.strictEqual(r.results.length, nQueries);
  for (const res of r.results) assert.strictEqual(res.steps, plen + nShards * shardLen);
  console.log('     evaluated 16 queries x ' + (plen + nShards * shardLen) + ' steps in ' + dt + ' ms');
});

Promise.all(pending).then(() => {
  console.log('\n' + passed + ' passed, ' + failures.length + ' failed');
  if (failures.length) process.exit(1);
});
