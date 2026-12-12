'use strict';

const { badRequest } = require('./errors');

// ---- identifiers ---------------------------------------------------------

// Ids may be strings or non-negative integers; they are normalised to strings
// because they appear in URL paths.
function toId(name, v) {
  if (typeof v === 'string') {
    if (v.length === 0 || v.length > 256) throw badRequest('invalid_' + name, name + ' must be 1..256 characters');
    if (v.includes('\u0000')) throw badRequest('invalid_' + name, name + ' must not contain a NUL character');
    return v;
  }
  if (Number.isSafeInteger(v) && v >= 0) return String(v);
  throw badRequest('invalid_' + name, name + ' must be a string or a non-negative integer');
}

function isUint(v, max) {
  return Number.isSafeInteger(v) && v >= 0 && v <= (max === undefined ? 0xffffffff : max);
}

// ---- masks ---------------------------------------------------------------

// Exactly 0 / 1 (booleans accepted as a convenience).  Returns a Uint8Array.
function parseMask(name, raw, expected) {
  if (raw === undefined || raw === null) throw badRequest('missing_mask', name + ' is required');
  if (!Array.isArray(raw) && !ArrayBuffer.isView(raw)) {
    throw badRequest('invalid_mask', name + ' must be an array of 0/1');
  }
  const out = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) {
    const v = raw[i];
    if (v === 0 || v === false) out[i] = 0;
    else if (v === 1 || v === true) out[i] = 1;
    else throw badRequest('invalid_mask', name + ' entries must be exactly 0 or 1');
  }
  if (expected !== undefined && out.length !== expected) {
    throw badRequest('length_mismatch', name + ' has length ' + out.length + ', expected ' + expected);
  }
  return out;
}

// ---- numeric blocks ------------------------------------------------------

// Parse an L x D block of finite numbers.  Accepts either a flat array (D is
// inferred from L) or an array of equal-length rows.  Returns
// {data: Float64Array, dim}.
function parseRows(name, raw, rows, dimHint) {
  const nested = Array.isArray(raw) && raw.length > 0 && Array.isArray(raw[0]);
  if (!Array.isArray(raw) && !ArrayBuffer.isView(raw)) {
    throw badRequest('invalid_' + name, name + ' must be an array');
  }
  if (rows === 0) {
    if (nested ? raw.length !== 0 : raw.length !== 0) {
      throw badRequest('length_mismatch', name + ' must be empty when length is 0');
    }
    return { data: new Float64Array(0), dim: dimHint === undefined ? 0 : dimHint };
  }
  let dim;
  let data;
  if (nested) {
    if (raw.length !== rows) throw badRequest('length_mismatch', name + ' has ' + raw.length + ' rows, expected ' + rows);
    dim = raw[0].length;
    for (let i = 1; i < rows; i++) {
      const r = raw[i];
      if (!Array.isArray(r)) throw badRequest('invalid_' + name, name + ' rows must be arrays');
      if (r.length !== dim) throw badRequest('dim_mismatch', name + ' rows have differing lengths');
    }
    if (dim === 0) throw badRequest('invalid_' + name, name + ' rows must be non-empty');
    data = new Float64Array(rows * dim);
    for (let i = 0; i < rows; i++) {
      const r = raw[i];
      for (let d = 0; d < dim; d++) data[i * dim + d] = numeric(name, r[d]);
    }
  } else {
    if (raw.length === 0) throw badRequest('invalid_' + name, name + ' must not be empty');
    if (raw.length % rows !== 0) throw badRequest('length_mismatch', name + ' length is not a multiple of ' + rows);
    dim = raw.length / rows;
    data = new Float64Array(raw.length);
    for (let i = 0; i < raw.length; i++) data[i] = numeric(name, raw[i]);
  }
  if (dimHint !== undefined && dim !== dimHint) {
    throw badRequest('dim_mismatch', name + ' has dim ' + dim + ', expected ' + dimHint);
  }
  return { data, dim };
}

function numeric(name, v) {
  if (typeof v !== 'number' || !Number.isFinite(v)) {
    throw badRequest('invalid_' + name, name + ' entries must be finite numbers');
  }
  return v;
}

module.exports = { toId, isUint, parseMask, parseRows };
