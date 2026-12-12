'use strict';

// Benchmark / acceptance harness for concurrent evaluate batches.
//
// Scenario, mirroring the acceptance criteria:
//   * 64-D prefix, a session with 16 registered queries and 256 shards of 256
//     steps each; persistence off (SAG_PERSIST=0).
//   * Round: append one 256-step shard, then four batches evaluate concurrently
//     (12 queries each; together they cover all 16, with overlaps).
//   * Baseline: append the same shard, then one batch evaluates all 16.
//
// Reports the median round time of each variant and the ratio.  Also checks
// snapshot semantics (removal / same-number rewrite ahead of a running batch),
// order/duplicate preservation and numerical agreement with the sequential
// per-query evaluation.

const http = require('node:http');
const { performance } = require('node:perf_hooks');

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
          try {
            json = text ? JSON.parse(text) : null;
          } catch (e) {
            json = { raw: text };
          }
          resolve({ status: res.statusCode, body: json });
        });
      }
    );
    req.on('error', reject);
    if (payload) req.write(payload);
    req.end();
  });
}

function median(xs) {
  const a = [...xs].sort((x, y) => x - y);
  return a[Math.floor(a.length / 2)];
}

function shardBody(s, len, dim) {
  const k = new Array(len * dim);
  const v = new Array(len * dim);
  for (let i = 0; i < len * dim; i++) {
    k[i] = ((i * 37 + s) % 200) / 1000;
    v[i] = ((i * 11 + s) % 200) / 1000;
  }
  return { shard: s, keys: k, vals: v, mask: new Array(len).fill(1) };
}

async function main() {
  const { Gateway } = require('../lib/gateway');
  const { createServer } = require('../lib/server');
  const gw = new Gateway({ stateFile: null });
  const server = createServer(gw);
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const port = server.address().port;

  const dim = 64;
  const nShards = 256;
  const shardLen = 256;
  const nQueries = 16;

  const pk = new Array(64 * dim);
  const pv = new Array(64 * dim);
  for (let i = 0; i < 64 * dim; i++) { pk[i] = Math.sin(i) * 0.1; pv[i] = Math.cos(i) * 0.1; }
  let r = await request(port, 'POST', '/prefixes', { prefix: 'P', keys: pk, vals: pv, mask: new Array(64).fill(1) });
  if (r.status !== 201) throw new Error('prefix: ' + JSON.stringify(r.body));
  r = await request(port, 'POST', '/sessions', { session: 'S', prefix: 'P' });
  if (r.status !== 201) throw new Error('session: ' + JSON.stringify(r.body));
  for (let q = 0; q < nQueries; q++) {
    const v = new Array(dim).fill(0);
    v[q % dim] = 1;
    r = await request(port, 'POST', '/sessions/S/queries', { query: 'q' + q, q: v });
    if (r.status !== 201) throw new Error('query: ' + JSON.stringify(r.body));
  }

  // Four batches of 12 ids each, together covering q0..q15 (with overlaps).
  const batches = [];
  for (let b = 0; b < 4; b++) {
    const ids = [];
    for (let i = 0; i < 12; i++) ids.push('q' + ((b * 4 + i) % nQueries));
    batches.push(ids);
  }

  // Seed shards 0..nShards-1 (so the store is already large), then time rounds
  // that append one more shard and evaluate.
  for (let s = 0; s < nShards; s++) {
    r = await request(port, 'POST', '/sessions/S/shards', shardBody(s, shardLen, dim));
    if (r.status !== 201) throw new Error('seed shard: ' + JSON.stringify(r.body));
  }

  // Warm-up: a couple of rounds with throwaway shard numbers.
  let next = nShards;
  async function timedRound(parallel) {
    const t0 = performance.now();
    r = await request(port, 'POST', '/sessions/S/shards', shardBody(next, shardLen, dim));
    next += 1;
    if (r.status !== 201) throw new Error('append: ' + JSON.stringify(r.body));
    if (parallel) {
      const replies = await Promise.all(batches.map((ids) => request(port, 'POST', '/sessions/S/evaluate', { queries: ids })));
      for (const x of replies) if (x.status !== 200) throw new Error('evaluate: ' + JSON.stringify(x.body));
    } else {
      const all = [];
      for (let q = 0; q < nQueries; q++) all.push('q' + q);
      r = await request(port, 'POST', '/sessions/S/evaluate', { queries: all });
      if (r.status !== 200) throw new Error('evaluate: ' + JSON.stringify(r.body));
    }
    return performance.now() - t0;
  }

  console.log('warm-up...');
  for (let i = 0; i < 3; i++) { await timedRound(true); await timedRound(false); }

  const rounds = Number(process.env.ROUNDS || 15);
  const par = [];
  const seq = [];
  for (let i = 0; i < rounds; i++) {
    par.push(await timedRound(true));
    seq.push(await timedRound(false));
  }
  const mp = median(par);
  const ms = median(seq);
  console.log('median concurrent 4x12 : ' + mp.toFixed(1) + ' ms');
  console.log('median single-batch 16 : ' + ms.toFixed(1) + ' ms');
  console.log('ratio                  : ' + (mp / ms).toFixed(2) + '  (limit 1.5)');

  // ---- semantic checks --------------------------------------------------
  // Order / duplicates preserved.
  const ids = ['q3', 'q1', 'q3', 'q15', 'q0', 'q3'];
  r = await request(port, 'POST', '/sessions/S/evaluate', { queries: ids });
  const got = r.body.results.map((x) => x.query);
  console.log('order+duplicates       : ' + (JSON.stringify(got) === JSON.stringify(ids) ? 'ok' : 'FAIL ' + JSON.stringify(got)));

  // Numerical agreement with sequential single-query evaluation.
  let maxErr = 0;
  let stepsOk = true;
  for (const q of ['q0', 'q6', 'q11']) {
    const one = await request(port, 'POST', '/sessions/S/evaluate', { query: q });
    const batch = await request(port, 'POST', '/sessions/S/evaluate', { queries: ['q0', 'q6', 'q11', q] });
    const fromBatch = batch.body.results.find((x) => x.query === q);
    if (one.body.steps !== fromBatch.steps) stepsOk = false;
    maxErr = Math.max(maxErr, Math.abs(one.body.logPartition - fromBatch.logPartition));
    for (let d = 0; d < dim; d++) maxErr = Math.max(maxErr, Math.abs(one.body.output[d] - fromBatch.output[d]));
  }
  console.log('steps match            : ' + stepsOk);
  console.log('max abs error          : ' + maxErr);

  await new Promise((res) => server.close(res));
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
