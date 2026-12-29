# Voice gateway rollout

As of 29 December 2026. This covers the two gateway code copies and the new listener vocabulary, job protocol and discussion memory. Nothing here requires changing the voice services' environment files.

## Gateway copies and upgrade path

| Copy | Code path | Installer | Service |
|---|---|---|---|
| Mochi calls | `/home/t3-admin/realtime-hinglish-20261226` | `deploy/install.sh` | `realtime-voice-gemini` (18774) |
| Discussion test | `/home/t3-admin/discussion-test/gateway` | `discussion/install.sh` | `discussion-test-voice` (18791) |

Both installers call `scripts/upgrade-gateway.sh` instead of replacing a gateway directly. A missing gateway is created normally. An existing gateway is left completely untouched unless it is explicitly opted in; its local configuration files (`*.yaml`, `*.yml`, `*.json`, `*.toml`, `*.conf`, `*.env`) are copied into the new code tree, and the full previous tree is kept at `<gateway>.rollback`. Python edits in the old copy are not kept. Only one rollback generation is kept; the next upgrade replaces it.

Flags:

- `GATEWAY_UPGRADE=1` — explicitly replace an existing gateway's code with `src/realtime_voice` while preserving its configs and saving rollback. Without it, fresh gateways are created and existing ones are skipped.
- `GATEWAY_ROLLBACK=1` — swap the current gateway tree with `<gateway>.rollback`; can be used again to swap back. It cannot be combined with `GATEWAY_UPGRADE=1`.
- `GATEWAY_OWNER=t3-admin:t3-admin` — optional ownership for the staged tree; both installers set this.
- `REALTIME_REPLY=hinglish` — enables the Hinglish confirmation wording. The Mochi drop-in sets it.
- `REALTIME_CONFIRM_ACTIONS=1` — turns on read-back and spoken yes for actions. This is not set by the repository files; verify the effective service environment before assuming it is on.
- `REALTIME_FILLERS=1` and `REALTIME_FILLER_DIR` — enable spoken fillers and point at their recordings; `REALTIME_FILLER_MODEL` changes their model.
- `REALTIME_SOUNDS=1` — enables the short voice sounds (off by default; the service units currently set `0`).
- `REALTIME_REVERSIBLE_INTERRUPTIONS=1` — enables client playback pause/stop acknowledgments; `REALTIME_LIVEKIT_TURN=1` selects the livekit turn adapter.
- `S2S_VOICE_ENGLISH_ONLY=0` — keeps the discussion page's Hinglish-capable mode; `1` forces the English-only setting.

The offline environment is `/home/ayush/Backups/speech-to-s2s-test-venv` (NumPy 1.26.4, SciPy 1.15.3, NLTK 3.10.4, pytest, fastapi, httpx, websockets, openai, av and the cached speech-to-speech wheel). Run tests from the repository with:

```bash
env -u REALTIME_REPLY PYTHONPATH=src /home/ayush/Backups/speech-to-s2s-test-venv/bin/python -m pytest -q -p no:cacheprovider tests
```

Include Node.js for the browser playback tests. Check the skip count because missing optional speech dependencies can hide coverage of interruptions and confirmations.

## What to measure during ordinary calls

Read the gateway's per-call `Voice timing` log after disconnect. Keep Discuss and Mochi separate. Only clients that send playback reports supply a client gap. Browser rendering is an estimate of audible output, especially over Bluetooth. A missing gap is never a zero. Count timeouts and missing playback alongside the number of successful turns, median and p95. The browser classifies a wait of 30 seconds as a timeout. A lost connection can also prevent delivery of the last report.

Use the server durations to locate delays between pause, transcription, sentence and PCM generation. Compare similar turns and check request costs, false cutoffs, corrections and action outcomes alongside the [ordinary-call targets](voice-strategy-2026-12-29.md#one-future-check-using-ordinary-calls). Never infer a speedup from the offline suite.

## Staged rollout

1. **Offline.** Run the test command above and check bash syntax with `for f in deploy/install.sh discussion/install.sh scripts/upgrade-gateway.sh; do bash -n "$f" || exit 1; done`. Confirm the isolated fixture for the upgrade helper passed; do not start any live service here.
2. **Discussion copy first.** The installer restarts shared Gemma, so first confirm both gateways and dictation are idle. Check that no call is active on 18791 (`ss -tnH state established '( sport = :18791 )' | wc -l` must be `0`). Run `sudo env GATEWAY_UPGRADE=1 bash discussion/install.sh`. It creates or upgrades the gateway, preserves its edited pipeline YAML, and restarts the page and voice test services. Check `systemctl status discussion-test-voice` and its recent journal for import or startup errors; observe the next ordinary discussion for playback and resume behavior. The page itself keeps using its own gateway copy, not Mochi's.
3. **Mochi copy second.** Check 18774 is idle the same way, then run `sudo env GATEWAY_UPGRADE=1 bash deploy/install.sh`. This updates the code and shared units but does not restart the call engine. Inspect the diff before choosing a quiet moment, then `sudo systemctl restart realtime-voice-gemini`. Restart realtime-voice-listen while both gateways and dictation are idle to load the vocabulary changes. Verify startup logs and observe normal replies and delayed updates during ordinary use.
4. **Rollback.** For the selected copy, from the repository copy used to install:

   ```bash
   sudo env GATEWAY_ROLLBACK=1 GATEWAY_OWNER=t3-admin:t3-admin \
     bash scripts/upgrade-gateway.sh "$PWD/src/realtime_voice" /home/t3-admin/discussion-test/gateway
   sudo systemctl restart discussion-test-voice
   ```

   Use `/home/t3-admin/realtime-hinglish-20261226` and `realtime-voice-gemini` for Mochi. `GATEWAY_ROLLBACK=1 bash discussion/install.sh` or `deploy/install.sh` also works, but also reapplies the rest of that installer. Rollback swaps trees, so the same command swaps back again.

## Legacy limits

- **Jobs and updates:** legacy clients can ignore the extra top-level `job_id` and `revision` fields on `delegate` calls. Plain `[Mochi update]` text still works, but settles by title or the only open job and has no revision or duplicate protection beyond settled titles. Stale-revision suppression and hard-reconnect recovery need the structured JSON envelope with the latest `job_id` and revision. A hard reconnect starts a new tracker; an old job is recovered only from the first structured update seen for it, so older unseen revisions are unknown. Superseding a lookup is not cancellation and is reported only for lookups, never for changes. Open action revisions are never silently superseded: a changed action needs a fresh read-back and yes, and its real results are still delivered. `unknown` is terminal except for one later definite resolution; `cancelled` is accepted only when a worker confirms it.
- **Check-ins:** quiet-line check-ins happen only while a tracked job is `queued` or `working`, after 20, 45 and 90 seconds with 8 seconds of quiet. Legacy unmatched plain updates do not become tracked jobs. Old workers' raw busy/timeout text is still translated only by the existing result explanation.
- **Listener vocabulary:** the new listener accepts older saved dictionaries without `heard` corrections and a missing dictionary file; deleted tombstones are excluded. It intentionally sends only a bounded shortlist rather than the whole personal dictionary, so a term absent from both the topic and ranked personal terms will not be hinted. `recent` is an optional form field: newer discussion pages send it, old callers and old listeners remain compatible. The listener reads the dictionary read-only.
- **Discussion memory and page:** topics saved before `research`, source links or new memory fields still resume; missing fields are tolerated. The page's new resume and playback behavior depends on its gateway copy: until that copy is opted into the upgrade, the page talks to the old gateway code even if the live Mochi copy is already upgraded. Custom pipeline settings are preserved as whole files, so new YAML settings introduced by a future release are not merged automatically; review the new sample YAML before upgrading.
- **Staged checks:** tests guarded by optional speech-stack imports are skipped in the offline venv (35 skips in the recorded run). Passing the offline suite does not prove a live call, GPU model, provider credential or current systemd environment, so the short calls after each stage remain required.
