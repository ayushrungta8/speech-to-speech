# Background job protocol

The gateway tracks each `delegate` call as a background job with a stable ID and a revision number. This keeps a conversation open while Mochi works, lets a lookup be corrected, and stops stale or duplicate results from being spoken. It does not execute or cancel work itself.

## Tool calls

For a `delegate` call the gateway adds two top-level fields to the function call sent to the client:

```json
{"id": "call-1", "name": "delegate", "args": {"request": "Check Friday's flight."},
 "job_id": "job_AbC123", "revision": 2}
```

`args` keeps the bot request unchanged. Legacy clients can ignore the extra fields.

- A new job gets a fresh `job_id` and revision `1`.
- To replace a read-only lookup, the model may include `job_id` in the `delegate` arguments. The gateway removes that field before forwarding `args`, keeps the same `job_id`, increments `revision`, and marks older open lookup revisions `superseded`.
- A duplicate call for an open revision with the same request is not sent to the client a second time. The engine receives the existing receipt with `job_id` and `revision`.
- Action jobs are different: an open action is never silently superseded. A changed action goes through the existing read-back confirmation and needs a fresh yes. Older action revisions stay tracked, so their real results are not discarded. Anything that is not clearly a read-only lookup is kept as an action.

## Tool responses

The existing `toolResponse` shape is unchanged. Clients may echo the top-level `job_id` and `revision` from the function call, and may include:

- `status`: `queued`, `working`, `done`, `failed`, `unknown`, `not_sent`, `needs_confirmation` or `cancelled`
- `result`: textual outcome or receipt
- `progress`: optional concrete progress

The gateway returns `job_id` and `revision` to the model with the tool result. `queued` and `working` keep the job active for check-ins; terminal statuses stop them. An unknown outcome is never turned into a failure, and a result is reported as cancelled only when the worker explicitly says `cancelled`. Raw timeout and busy errors from older Mochi versions are still translated by `bot_results.explain`.

## Updates

A new client sends a complete user turn whose text is a `[Mochi update]` (or `[OpenMausBot]`) prefix followed by a JSON envelope:

```json
{"job_id": "job_AbC123", "revision": 2, "status": "done", "result": "Friday at 18:00."}
```

`job_id` and `status` are required. `revision` defaults to the job's latest revision when omitted; clients should always send it. `progress` and `request` are optional; `request` helps recovery after a hard reconnect. `progress` or `result` may carry concrete progress for `queued`/`working` updates.

The gateway applies these rules on arrival, even if the update waits to be spoken:

- a superseded revision, an older revision, or an update for an already terminal revision is dropped;
- an identical duplicate of a delivered update is dropped, as is a late `working`/`queued` update after a terminal one;
- `unknown` is terminal, except that one later definite resolution for the same revision may be delivered;
- a progress update is delivered once per distinct progress text;
- updates for an unknown `job_id` are accepted and recorded as a recovered job, so a result can still arrive after a reconnect.

## Legacy updates and clients

Plain updates in the existing format remain supported:

```text
[Mochi update] Ryan finished: Check the weather. Result: Sunny.
```

Legacy updates settle a matching open job by title, or the only open job when the wording differs. A duplicate report for a job already settled or superseded is dropped when it matches a known title. Legacy updates with no matching job still reach the model as before. Legacy updates have no revision or reliable deduplication, so stale-revision suppression needs a client that sends the structured envelope and echoes the server's `job_id`/`revision`.

## Client requirements

- Treat `job_id` and `revision` as opaque server values; do not derive them from engine call IDs or connection state.
- Echo them from the tool call in the tool response, and send the revision from the latest matching job in every structured update.
- Send `queued`/`working` before an outcome when the worker can accept delayed work, then a terminal status or `unknown`.
- Send `cancelled` only after the worker confirms cancellation. A revised lookup being marked `superseded` is not cancellation.
- Include `progress` when the worker provides concrete progress, and optional `request` on recovery updates.
- Keep updates as complete client turns. They never gain tools in the gateway, so an update cannot start work.

## Confirmation and reconnect limits

With `REALTIME_CONFIRM_ACTIONS=1`, a revised action is still held for a fresh read-back and yes; passing `job_id` cannot bypass it. The read-back reads only the clean request, never the protocol ID.

Stable IDs survive a constrained session resumption because the gateway reuses the same session tracker. A fresh connection has a new tracker; structured updates with an old `job_id` recover that job from the first update seen, but the gateway cannot know about older unseen revisions. Clients should send the latest revision and avoid replaying stale completions after a hard reconnect.
