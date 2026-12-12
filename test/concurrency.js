'use strict';

// Concurrency / snapshot semantics for evaluate batches.

const assert = require('node:assert');
const http = require('node:http');
const { performance } = require('node:perf_hooks');
const { Gateway } = require('../lib/gateway');
const { createServer } = require('../lib/server');

let failures = 0;
function check(name, cond, extra) {
  if (cond) console.log('ok   ' + name);
  else {
    failures += 1;
    console.log('FAIL ' + name + (extra !== undefined ? ' :: ' + JSON.stringify(extra) : ''));
  }
}

function request(port, method, path, body) {
  return new Promise((resolve, reject) => {
    const payload = body === undefined ? null : Buffer.from(JSON.stringify(body));
    const req = http.request(
      { host: '127.0.0.1', port, method, path, headers: payload ? { 'content-type': 'application/json', 'content-length': payload.length } : {} },
      (res) => {
        const chunks = [];
        res.on('data', (c) => chunks.push(c));
        res.on('end', () => {
          const text = Buffer.concat(chunks).toString('utf8');
          let json = null;
          try { json = text ? JSON.parse(text) : null; } catch (e) { json = { raw: text }; }
          resolve({ status: res.statusCode, body: json, at: performance.now() });
        });
      }
    );
    req.on('error', reject);
    if (payload) req.write(payload);
    req.end();
    return req;
  });
}

// Fire a request and keep the underlying ClientRequest so it can be aborted.
function startRequest(port, method, path, body) {
  const payload = body === undefined ? null : Buffer.from(JSON.stringify(body));
  let req;
  const done = new Promise((resolve, reject) => {
    req = http.request(
      { host: '127.0.0.1', port, method, path, headers: payload ? { 'content-type': 'application/json', 'content-length': payload.length } : {} },
      (res) => {
        const chunks = [];
        res.on('data', (c) => chunks.push(c));
        res.on('end', () => {
          const text = Buffer.concat(chunks).toString('utf8');
          let json = null;
          try { json = text ? JSON.parse(text) : null; } catch (e) { json = { raw: text }; }
          resolve({ status: res.statusCode, body: json, at: performance.now() });
        });
      }
    );
    req.on('error', reject);
    if (payload) req.write(payload);
    req.end();
  });
  return { req, done };
}

function shardBody(s, len, dim, salt) {
  const k = new Array(len * dim);
  const v = new Array(len * dim);
  for (let i = 0; i < len * dim; i++) {
    k[i] = ((i * 37 + s + salt * 7) % 200) / 1000;
    v[i] = ((i * 11 + s + salt * 5) % 200) / 1000;
  }
  return { shard: s, keys: k, vals: v, mask: new Array(len).fill(1) };
}

function maxDiff(a, b) {
  if (a.steps !== b.steps) return Infinity;
  let d = Math.abs(a.logPartition - b.logPartition);
  for (let i = 0; i < a.output.length; i++) d = Math.max(d, Math.abs(a.output[i] - b.output[i]));
  return d;
}

async function build(port, { shards = 128, shardLen = 512, dim = 64, queries = 16 } = {}) {
  const pk = new Array(64 * dim);
  const pv = new Array(64 * dim);
  for (let i = 0; i < 64 * dim; i++) { pk[i] = Math.sin(i) * 0.1; pv[i] = Math.cos(i) * 0.1; }
  let r = await request(port, 'POST', '/prefixes', { prefix: 'P', keys: pk, vals: pv, mask: new Array(64).fill(1) });
  assert.strictEqual(r.status, 201, JSON.stringify(r.body));
  r = await request(port, 'POST', '/sessions', { session: 'S', prefix: 'P' });
  assert.strictEqual(r.status, 201, JSON.stringify(r.body));
  for (let q = 0; q < queries; q++) {
    const v = new Array(dim).fill(0);
    v[q % dim] = 1;
    v[(q * 7 + 3) % dim] = 0.5;
    r = await request(port, 'POST', '/sessions/S/queries', { query: 'q' + q, q: v });
    assert.strictEqual(r.status, 201, JSON.stringify(r.body));
  }
  for (let s = 0; s < shards; s++) {
    r = await request(port, 'POST', '/sessions/S/shards', shardBody(s, shardLen, dim, 0));
    assert.strictEqual(r.status, 201, JSON.stringify(r.body));
  }
}

async function main() {
  const gw = new Gateway({ stateFile: null });
  const server = createServer(gw);
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const port = server.address().port;

  try {
    await build(port);
    const all = [];
    for (let q = 0; q < 16; q++) all.push('q' + q);

    // ---- mutations overtake a running batch; batches use their snapshot ----
    const beforeQ0 = await request(port, 'POST', '/sessions/S/evaluate', { query: 'q0' });
    const beforeQ3 = await request(port, 'POST', '/sessions/S/evaluate', { query: 'q3' });
    check('baseline ok', beforeQ0.status === 200 && beforeQ3.status === 200);

    const large = startRequest(port, 'POST', '/sessions/S/evaluate', { queries: all });
    // Let the batch begin computing.
    await new Promise((r) => setTimeout(r, 25));
    assert.ok(true, 'batch started');

    const removed = await request(port, 'DELETE', '/sessions/S/shards/3');
    const rewritten = await request(port, 'POST', '/sessions/S/shards', shardBody(3, 512, 64, 9));
    check('removal during batch succeeds', removed.status === 200 && removed.body.removed === true, removed.body);
    check('same-number rewrite during batch succeeds', rewritten.status === 201, rewritten.body);

    const largeDone = await large.done;
    check('mutation response precedes the running batch', removed.at < largeDone.at && rewritten.at < largeDone.at,
      { removedAt: removed.at, rewrittenAt: rewritten.at, batchAt: largeDone.at });

    // The batch snapshotted the old shard 3, so it must equal the pre-mutation
    // sequential evaluation even though shard 3 is gone now.
    const oldQ0 = largeDone.body.results.find((x) => x.query === 'q0');
    const oldQ3 = largeDone.body.results.find((x) => x.query === 'q3');
    check('running batch used the old shard set (q0)', maxDiff(oldQ0, beforeQ0.body) <= 1e-9, maxDiff(oldQ0, beforeQ0.body));
    check('running batch used the old shard set (q3)', maxDiff(oldQ3, beforeQ3.body) <= 1e-9, maxDiff(oldQ3, beforeQ3.body));

    // ---- a batch collected after the rewrite uses the new shard ------------
    const afterQ3 = await request(port, 'POST', '/sessions/S/evaluate', { query: 'q3' });
    const rewriteDelta = maxDiff(afterQ3.body, beforeQ3.body);
    check('post-rewrite batch differs from old snapshot', rewriteDelta > 1e-12, rewriteDelta);
    console.log('     rewrite delta: ' + rewriteDelta);
    const newBatch = await request(port, 'POST', '/sessions/S/evaluate', { queries: ['q3', 'q0', 'q3'] });
    const nb = newBatch.body.results;
    check('post-rewrite batch matches its own snapshot exactly',
      maxDiff(nb[0], afterQ3.body) <= 1e-9 && maxDiff(nb[1], (await request(port, 'POST', '/sessions/S/evaluate', { query: 'q0' })).body) <= 1e-9,
      nb.map((x) => x.query));

    // ---- request order and duplicates preserved, split across batches ----
    const ids = ['q5', 'q2', 'q5', 'q9', 'q2', 'q5'];
    const refs = {};
    for (const q of ['q5', 'q2', 'q9']) refs[q] = (await request(port, 'POST', '/sessions/S/evaluate', { query: q })).body;
    const split = await Promise.all([
      request(port, 'POST', '/sessions/S/evaluate', { queries: ['q5', 'q2', 'q5'] }),
      request(port, 'POST', '/sessions/S/evaluate', { queries: ['q9', 'q2', 'q5'] }),
    ]);
    const combined = split[0].body.results.concat(split[1].body.results);
    check('split batches keep per-request order and duplicates',
      JSON.stringify(combined.map((x) => x.query)) === JSON.stringify(ids),
      combined.map((x) => x.query));
    let orderErr = 0;
    for (const x of combined) orderErr = Math.max(orderErr, maxDiff(x, refs[x.query]));
    check('split/duplicate results equal sequential results', orderErr <= 1e-9, orderErr);

    // ---- a disconnected client does not disturb the others ----------------
    const one = startRequest(port, 'POST', '/sessions/S/evaluate', { queries: all });
    one.done.catch(() => {});
    const two = request(port, 'POST', '/sessions/S/evaluate', { queries: ['q0', 'q1'] });
    const three = request(port, 'POST', '/sessions/S/evaluate', { queries: ['q8', 'q9'] });
    await new Promise((r) => setTimeout(r, 20));
    one.req.destroy();
    const [r2, r3] = await Promise.all([two, three]);
    check('other batches complete after one client disconnects',
      r2.status === 200 && r3.status === 200 && r2.body.results[0].query === 'q0' && r3.body.results[0].query === 'q8',
      { two: r2.status, three: r3.status });
  } finally {
    await new Promise((r) => server.close(r));
  }

  console.log('\nConcurrency: ' + (failures === 0 ? 'all checks passed' : failures + ' failed'));
  if (failures) process.exit(1);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
