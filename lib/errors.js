'use strict';

// Error type carrying an HTTP status and a stable machine-readable code.
class HttpError extends Error {
  constructor(status, code, message) {
    super(code + ': ' + (message || code));
    this.name = 'HttpError';
    this.status = status;
    this.code = code;
  }
}

const badRequest = (code, message) => new HttpError(400, code, message);
const notFound = (code, message) => new HttpError(404, code, message);
const conflict = (code, message) => new HttpError(409, code, message);

module.exports = { HttpError, badRequest, notFound, conflict };
