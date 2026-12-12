'use strict';

// HTTP-level conformance test against a live server.

const assert = require('node:assert');
const http = require('node:http');
const { Gateway } = require('../lib/gateway');
const { createServer } = require('../lib/server');

let failures = 0;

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

async function main() {
  const gw = new Gateway({ stateFile: null });
  const server = createServer(gw);
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const port = server.address().port;

  const checks = [];
  function check(name, cond, extra) {
    if (cond) {
      console.log('ok   ' + name);
    } else {
      failures += 1;
      console.log('FAIL ' + name + (extra ? ' :: ' + JSON.stringify(extra) : ''));
    }
  }

  try {
    // health
    let r = await request(port, 'GET', '/healthz');
    check('healthz', r.status === 200 && r.body.status === 'ok', r.body);

    // publish prefix
    r = await request(port, 'POST', '/prefixes', {
      prefix: 'p',
      keys: [1000, 0, 0, 0, 1e9, 0, 0, 0],
      vals: [1, 0, 0, 0, 9, 0, 0, 0],
      mask: [1, 0],
    });
    check('publish prefix', r.status === 201 && r.body.version === 1 && r.body.dim === 4, r.body);

    // versions endpoint reports resident version count
    r = await request(port, 'GET', '/prefixes/p/versions');
    check('version list resident count', r.status === 200 && r.body.residentVersions === 1, r.body);

    // invalid prefix rejected
    r = await request(port, 'POST', '/prefixes', { prefix: 'z', keys: [0, 0, 0, 0], vals: [0, 0, 0, 0], mask: [0] });
    check('all-zero prefix rejected', r.status === 400 && r.body.error === 'all_zero_prefix', r.body);

    // open session (locked to latest)
    r = await request(port, 'POST', '/sessions', { session: 's', prefix: 'p' });
    check('open session', r.status === 201 && r.body.version === 1, r.body);
    r = await request(port, 'POST', '/sessions', { session: 's', prefix: 'p' });
    check('duplicate session rejected', r.status === 409, r.body);

    // add query
    r = await request(port, 'POST', '/sessions/s/queries', { query: 'q', q: [2, 0, 0, 0] });
    check('add query', r.status === 201 && r.body.dim === 4, r.body);
    r = await request(port, 'POST', '/sessions/s/queries', { query: 'q', q: [2, 0, 0, 0] });
    check('duplicate query rejected', r.status === 409, r.body);

    // shards
    r = await request(port, 'POST', '/sessions/s/shards', { shard: 1, keys: [1002, 0, 0, 0], vals: [3, 0, 0, 0], mask: [1] });
    check('add shard 1', r.status === 201 && r.body.steps === 1, r.body);
    r = await request(port, 'POST', '/sessions/s/shards', { shard: 2, keys: [1900, 0, 0, 0], vals: [-5, 0, 0, 0], mask: [1] });
    check('add shard 2', r.status === 201, r.body);

    // duplicate + bad shard numbers
    r = await request(port, 'POST', '/sessions/s/shards', { shard: 2, keys: [1, 0, 0, 0], vals: [1, 0, 0, 0], mask: [1] });
    check('duplicate shard rejected', r.status === 409 && r.body.error === 'duplicate_shard', r.body);
    r = await request(port, 'POST', '/sessions/s/shards', { shard: -1, keys: [1, 0, 0, 0], vals: [1, 0, 0, 0], mask: [1] });
    check('invalid shard number rejected', r.status === 400, r.body);
    r = await request(port, 'POST', '/sessions/s/shards', { shard: 3, keys: [0, 0, 0, NaN], vals: [1, 0, 0, 0], mask: [1] });
    check('non-finite shard value rejected', r.status === 400, r.body);

    // evaluate with 3 steps before removal: logits 1000, 1002, 1900
    r = await request(port, 'POST', '/sessions/s/evaluate', { query: 'q' });
    check('3-step evaluation', r.status === 200 && r.body.steps === 3 && Math.abs(r.body.logPartition - 1900) < 1e-9, r.body);

    // remove shard 2 -> 2 steps; check exact spec numbers
    r = await request(port, 'DELETE', '/sessions/s/shards/2');
    check('remove shard 2', r.status === 200 && r.body.removed === true, r.body);
    r = await request(port, 'DELETE', '/sessions/s/shards/2');
    check('unknown shard removal rejected', r.status === 404 && r.body.error === 'unknown_shard', r.body);

    r = await request(port, 'POST', '/sessions/s/evaluate', { query: 'q' });
    check('2-step spec result', r.status === 200 && r.body.steps === 2, r.body);
    assert.ok(Math.abs(r.body.logPartition - 1002.126928) <= 1e-5, 'got ' + r.body.logPartition);
    assert.ok(Math.abs(r.body.output[0] - 2.761594) <= 1e-5, 'got ' + r.body.output[0]);
    check('spec log-partition and output', true);

    // publish a second version: open session unaffected
    const before = r.body;
    r = await request(port, 'POST', '/prefixes', { prefix: 'p', keys: [1, 0, 0, 0], vals: [5, 0, 0, 0], mask: [1] });
    check('publish version 2', r.status === 201 && r.body.version === 2, r.body);
    r = await request(port, 'POST', '/sessions/s/evaluate', { query: 'q' });
    check('open session unaffected by publish', Math.abs(r.body.logPartition - before.logPartition) < 1e-12, r.body);

    // retire version 1; old session still works
    r = await request(port, 'POST', '/prefixes/p/versions/1/retire');
    check('retire version 1', r.status === 200 && r.body.retired === true && r.body.released === false, r.body);
    r = await request(port, 'POST', '/sessions', { session: 'n', prefix: 'p', version: 1 });
    check('retired version cannot bind', r.status === 409, r.body);
    r = await request(port, 'POST', '/sessions/s/evaluate', { query: 'q' });
    check('in-flight session survives retirement', r.status === 200 && r.body.steps === 2, r.body);

    // add a query to the open session while its version is retired
    r = await request(port, 'POST', '/sessions/s/queries', { query: 'q2', q: [1, 0, 0, 0] });
    check('query registration during retirement', r.status === 201, r.body);

    // close session -> version released
    r = await request(port, 'DELETE', '/sessions/s');
    check('close session', r.status === 200 && r.body.closed === true, r.body);
    r = await request(port, 'GET', '/prefixes/p/versions');
    const v1 = r.body.versions.find((v) => v.version === 1);
    check('retired version released after use', v1.released === true && r.body.residentVersions === 1, r.body);

    // stats
    r = await request(port, 'GET', '/stats');
    check('stats', r.status === 200 && r.body.sessions === 0, r.body);

    // unknown routes
    r = await request(port, 'GET', '/nope');
    check('unknown route 404', r.status === 404, r.body);
    r = await request(port, 'POST', '/sessions', { session: 'x', prefix: 'missing' });
    check('unknown prefix 404', r.status === 404, r.body);
  } finally {
    await new Promise((r) => server.close(r));
  }

  console.log('\nHTTP: ' + (failures === 0 ? 'all checks passed' : failures + ' failed'));
  if (failures) process.exit(1);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
