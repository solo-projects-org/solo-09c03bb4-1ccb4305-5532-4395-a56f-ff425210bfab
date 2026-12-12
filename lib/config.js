'use strict';

// Environment configuration.
//
//   PORT                HTTP port (default 8300)
//   SAG_STATE_FILE      persisted state (default: disabled).  Set to a path
//                       such as data/state.json to survive restarts.
//   SAG_PERSIST         "0" forces persistence off even if SAG_STATE_FILE is set
function config(overrides) {
  const env = process.env || {};
  const port = parseInt(env.PORT, 10);
  const noPersist = env.SAG_PERSIST === '0';
  const cfg = {
    port: Number.isFinite(port) && port >= 0 ? port : 8300,
    stateFile: noPersist ? null : (env.SAG_STATE_FILE || null),
  };
  if (overrides) {
    for (const k of Object.keys(overrides)) {
      if (overrides[k] !== undefined) cfg[k] = overrides[k];
    }
  }
  return cfg;
}

module.exports = { config };
