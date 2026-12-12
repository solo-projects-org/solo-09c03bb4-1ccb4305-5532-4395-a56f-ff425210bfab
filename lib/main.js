'use strict';

const { config } = require('./config');
const { Gateway } = require('./gateway');
const { createServer } = require('./server');

function start(cb) {
  const cfg = config();
  const gw = new Gateway(cfg);
  const server = createServer(gw);
  server.on('error', (err) => {
    if (cb) cb(err);
    else {
      console.error(err);
      process.exit(1);
    }
  });
  server.listen(cfg.port, () => {
    const addr = server.address();
    console.log('sharded-attention-gateway listening on :' + addr.port);
    if (cb) cb(null, { server, gateway: gw, port: addr.port });
  });
  return server;
}

if (require.main === module) start();

module.exports = { start };
