# Sharded-attention gateway

A small HTTP service that evaluates masked key/value attention across a
versioned prefix and a set of variable-length, independently-masked shards.

## Run

```bash
docker compose up -d --build
curl -s localhost:8300/healthz
```

or directly:

```bash
node lib/main.js          # PORT=8300 by default
```

Environment:

| variable | default | meaning |
| --- | --- | --- |
| `PORT` | `8300` | listen port |
| `SAG_STATE_FILE` | unset (no persistence) | path of the JSON state file |
| `SAG_PERSIST` | `1` | set `0` to force persistence off |

## Semantics

* **Prefix versions.** `POST /prefixes` publishes a new immutable version of a
  named prefix and returns its version number.  `GET /prefixes/:id/versions`
  lists the versions together with the live, resident and reference counts.
* **Retirement.** `POST /prefixes/:id/versions/:ver/retire` stops the version
  from accepting new sessions.  Sessions already bound to it — including
  queries registered after the retirement — keep working unchanged.  The
  payload is released once the last session referencing it is closed.
* **Sessions.** `POST /sessions` locks a prefix version: the requested one, or
  the latest live version when `version` is omitted.  Every query, shard write
  and evaluation in that session uses the locked version, so publishing a new
  version never disturbs work in progress.  `DELETE /sessions/:id` drops the
  session's shards and releases its references.
* **Queries.** `POST /sessions/:id/queries` registers a D-dimensional query
  vector; more queries may be added at any time while the session is open.
* **Shards.** `POST /sessions/:id/shards` stores a masked, variable-length
  key/value block under a session-local integer number.  `DELETE
  /sessions/:id/shards/:n` removes it.  All-zero shards are accepted but
  contribute no steps.

### Evaluation

`POST /sessions/:id/evaluate` with `{"query": id}` (or `{"queries": [...]}`, or
`{}` for every registered query) returns

* `steps` — number of participating steps,
* `logPartition` — log-sum-exp of the scaled dot products,
* `output` — the exponential-normalised, weighted value vector.

For a query `q`, every position `i` whose **prefix** (or shard) mask is 1 and
whose **query** position is valid contributes

```
s_i = (q · k_i) / sqrt(D)
```

Positions masked 0 are skipped *before* the dot product, so a huge value parked
behind a 0 mask (e.g. `1e9`) can never overflow or bias the result.  Logits are
combined with a streaming log-sum-exp, so the QK^T matrix is never
materialised; memory stays proportional to the stored key/value data rather
than to `queries × steps`.

The accumulator visits prefix positions first and then shards in ascending
shard-number order.  This makes the result independent of how the same steps
are split or merged across shards, and of the order in which shards were
inserted.  Removal is a single map delete, so its cost does not grow with shard
length.

Concurrent evaluations on the same session are cooperative: they run in
slices, yield to the event loop, and requests that were collected against the
same shard snapshot share one pass per distinct query.  Overlapping batches
therefore cost roughly one batch instead of one batch per request.  Each batch
computes against the shard set present when its request was read, so a shard
removal or a same-number rewrite issued during a large evaluation takes effect
immediately for later batches and never changes a running one.  `results`
always keeps each request's own order and duplicates; every entry is
numerically identical to evaluating that query alone.  A client that
disconnects only drops its own answer.

### Validation

Malformed input is rejected with a 4xx status and a stable `error` code, and
leaves the gateway state untouched.  This covers masks containing anything but
0/1, non-finite numbers, dimension or length mismatches, duplicate shard
numbers and removals of unknown shard numbers.

## Tests

```bash
npm test                 # unit/semantic suite
node test/http.js        # HTTP conformance against an embedded server
```

The semantic suite includes the specification example: a 4-D prefix with one
mask-1 position `(key 1000, value 1)` and three mask-0 positions holding
`1e9`; adding shards `1 = (key 1002, value 3)` and `2 = (key 1900, value -5)`
and then removing shard 2 gives 2 steps, `logPartition = 1002.126928` and
first output coordinate `2.761594`.
