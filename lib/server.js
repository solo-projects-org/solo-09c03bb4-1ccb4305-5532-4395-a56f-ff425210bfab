'use strict';

const http = require('node:http');
const { Gateway } = require('./gateway');
const { HttpError } = require('./errors');

const MAX_BODY = 512 * 1024 * 1024;

function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    let failed = false;
    req.on('data', (c) => {
      if (failed) return;
      size += c.length;
      if (size > MAX_BODY) {
        failed = true;
        reject(new HttpError(413, 'body_too_large', 'request body exceeds the limit'));
        req.destroy();
        return;
      }
      chunks.push(c);
    });
    req.on('end', () => {
      if (failed) return;
      const text = Buffer.concat(chunks).toString('utf8');
      if (!text.trim()) return resolve({});
      try {
        const parsed = JSON.parse(text);
        resolve(parsed === null ? {} : parsed);
      } catch (e) {
        reject(new HttpError(400, 'invalid_json', 'request body is not valid JSON'));
      }
    });
    req.on('error', (e) => {
      if (!failed) {
        failed = true;
        reject(e);
      }
    });
  });
}

function send(res, status, obj) {
  const payload = JSON.stringify(obj);
  res.writeHead(status, {
    'content-type': 'application/json; charset=utf-8',
    'content-length': Buffer.byteLength(payload),
    'cache-control': 'no-store',
  });
  res.end(payload);
}

function createHandler(gw) {
  return async function handle(req, res) {
    try {
      const url = new URL(req.url, 'http://localhost');
      let p = url.pathname;
      if (p.length > 1 && p.endsWith('/')) p = p.slice(0, -1);
      const m = req.method;
      const seg = p.split('/').filter(Boolean).map((s) => {
        try {
          return decodeURIComponent(s);
        } catch (e) {
          throw new HttpError(400, 'invalid_path', 'malformed path encoding');
        }
      });

      const body = m === 'POST' || m === 'PUT' || m === 'PATCH' || m === 'DELETE' ? await readBody(req) : {};

      if (m === 'GET' && p === '/healthz') return send(res, 200, gw.health());
      if (m === 'GET' && (p === '/stats' || p === '/v1/stats')) return send(res, 200, gw.stats());

      // Accept an optional /v1 API prefix on every route.
      const seg0 = seg.length > 1 && seg[0] === 'v1' ? seg.slice(1) : seg;
      const rest = seg0;
      const is = (name) => rest.length > 0 && rest[0] === name;

      // Prefixes ------------------------------------------------------------
      if (m === 'POST' && rest.length === 1 && is('prefixes')) {
        return send(res, 201, gw.publishPrefix(body));
      }
      if (m === 'GET' && rest.length === 2 && is('prefixes')) {
        return send(res, 200, gw.getPrefix(rest[1]));
      }
      if (rest.length === 3 && is('prefixes') && (rest[2] === 'versions' || rest[2] === 'info') && m === 'GET') {
        return send(res, 200, gw.getPrefix(rest[1]));
      }
      if (
        (m === 'POST' && rest.length === 5 && is('prefixes') && rest[2] === 'versions' && rest[4] === 'retire') ||
        (m === 'DELETE' && rest.length === 4 && is('prefixes') && rest[2] === 'versions') ||
        (m === 'POST' && rest.length === 4 && is('prefixes') && rest[2] === 'retire')
      ) {
        const ver = rest.length === 4 ? rest[3] : rest[3];
        return send(res, 200, gw.retireVersion(rest[1], ver));
      }

      // Sessions ------------------------------------------------------------
      if (m === 'POST' && rest.length === 1 && is('sessions')) {
        return send(res, 201, gw.openSession(body));
      }
      if (m === 'GET' && rest.length === 2 && is('sessions')) {
        return send(res, 200, gw.sessionInfo(rest[1]));
      }
      if ((m === 'DELETE' || m === 'POST') && rest.length === 2 && is('sessions') && url.searchParams.get('close') === '1') {
        return send(res, 200, gw.closeSession(rest[1]));
      }
      if (m === 'DELETE' && rest.length === 2 && is('sessions')) {
        return send(res, 200, gw.closeSession(rest[1]));
      }
      if ((m === 'POST' || m === 'PUT') && rest.length === 3 && is('sessions') && (rest[2] === 'queries' || rest[2] === 'query')) {
        return send(res, 201, gw.addQuery(rest[1], body));
      }
      if (m === 'GET' && rest.length === 3 && is('sessions') && (rest[2] === 'queries' || rest[2] === 'query')) {
        return send(res, 200, gw.listQueries(rest[1]));
      }
      if ((m === 'POST' || m === 'PUT') && rest.length === 3 && is('sessions') && (rest[2] === 'shards' || rest[2] === 'shard' || rest[2] === 'chunks')) {
        return send(res, 201, gw.addShard(rest[1], body));
      }
      if (m === 'GET' && rest.length === 3 && is('sessions') && (rest[2] === 'shards' || rest[2] === 'shard')) {
        return send(res, 200, gw.listShards(rest[1]));
      }
      if (m === 'DELETE' && rest.length === 4 && is('sessions') && (rest[2] === 'shards' || rest[2] === 'shard' || rest[2] === 'chunks')) {
        return send(res, 200, gw.removeShard(rest[1], rest[3]));
      }
      if (m === 'POST' && rest.length === 3 && is('sessions') && (rest[2] === 'evaluate' || rest[2] === 'eval' || rest[2] === 'attention')) {
        // The body has been fully read, so this request's snapshot is taken
        // here; evaluation itself is cooperative and yields to the loop.
        const reply = await gw.evaluate(rest[1], body);
        if (res.destroyed) return undefined;
        return send(res, 200, reply);
      }

      return send(res, 404, { error: 'not_found', message: 'no route for ' + m + ' ' + p });
    } catch (e) {
      if (e instanceof HttpError) {
        return send(res, e.status, { error: e.code, message: e.message });
      }
      return send(res, 500, { error: 'internal', message: String(e && e.message ? e.message : e) });
    }
  };
}

function createServer(gateway) {
  const gw = gateway || new Gateway();
  const handler = createHandler(gw);
  const server = http.createServer((req, res) => {
    handler(req, res);
  });
  server.gateway = gw;
  return server;
}

module.exports = { createServer, createHandler };
