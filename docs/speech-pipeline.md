# Speech pipeline handoff

As of 27 December 2026. Everything below is live unless it says otherwise.

One listener (Gemma) and one voice (Maya) serve Mochi calls and the discussion page, in Hindi and English. DeepSeek does the thinking. Mac dictation uses the same listener.

![How the speech pipeline fits together](speech-pipeline.png)

## What happens in a call

1. The call engine notices when the speaker starts, stops or interrupts.
2. Gemma turns the finished turn into text. Hindi comes out in English letters.
3. DeepSeek writes the reply, with Hindi in Devanagari because Maya reads that best.
4. Maya speaks it.
5. On Mochi calls only, DeepSeek can pass work to the bot. Lookups go straight through. Changes are read back first and wait for a yes.

The discussion page has no bots. It researches the topic before the call and gives DeepSeek those notes.

## Decisions

| Decision | Why |
|---|---|
| One listener and one voice | The owner asked for it. It also frees graphics memory, so nothing has to be paused or loaded during a call. |
| Maya 2, voice Tanushree | Handles both languages in one voice and starts speaking in about 0.04 s. Kokoro's Hindi sounded foreign to him. |
| Gemma only, Cohere off | Cohere is more accurate on strangers' Indian English (14.1% of words wrong against 19.6%) but has no Hindi. Gemma got every word right on the owner's own English recording. |
| One dictation endpoint, also Gemma | The separate Hinglish dictation model (`hinglish-apex`) is off. Apps that still ask for it by name get Gemma. |
| Dictation is polished by Gemma, calls are not | Dictated text should read as if typed. Calls use `/calls/v1` on the dictation service and recordings use `/verbatim/v1`, so their words stay as spoken and no time is added. |
| Live calls go first on Gemma | She does one thing at a time. A call stops dictation work, which then starts again (`deploy/line.py`); after giving way twice it finishes. A call in the middle of heavy work waits 0.05 s. Her answers must stay streamed, or she notices the stop only after a second. |
| DeepSeek hosts are pinned by speed | Calls: inference-net/us/fast, fireworks/ultrafast, cohere/fp8. About 0.5 s to the first sentence and 2 cents for ten minutes. The discussion page uses cohere/fp8, makora/fp8, together, because an hour of context makes the fastest host costly. |
| The bot speaks up during long jobs | After about 20, 45 and 90 s with no result and a quiet line, it says in one sentence that it is still working (`check_in` in `gemini_live.py`). |
| Gemma's instructions go before the audio | After it, she made more mistakes and repeated the word list. |
| Hinglish replies by default | It is what the owner is most comfortable in. Asking for English switches the call. |
| DeepSeek V4.1 Flash for thinking | GPT-6.2 Sol cost about 45 cents for an 11 minute call. Use cheap models only. |
| No "yeah" and "oh" reactions on the page | The owner disliked them, and they cost six times the conversation itself. |
| Changes need a spoken yes | A misheard request could otherwise send or change something real. |
| A yes may be a natural sentence | In a real call, one task took three read-backs because only exact phrases counted. |
| A yes that adds anything new is asked again | "Haan, lekin doosra wala bhi" is a different request. |
| After a yes, the saved request is sent directly | The model sometimes failed to send it again. |

## Where things run

All on the voice server. Maya and Gemma use about 11.6 of the card's 16 GB.

| Piece | Service | Port |
|---|---|---|
| Call engine, Mochi | `realtime-voice-gemini` | 18774 |
| Call engine, discussion page | `discussion-test-voice` | 18791 |
| Discussion page | `discussion-test` | 18792 |
| Listener: finds speech, cleans up text | `realtime-voice-listen` | 18796 |
| Gemma itself | `discussion-test-gemma` | 18794 |
| Maya | `realtime-voice-maya` | 18795 |
| Dictation, also the way Mochi calls reach the listener | `realtime-voice-dictation` | 19803 |

Despite its name, `realtime-voice-gemini` does not use Gemini; it only speaks Gemini's call format.

If Gemma fails, a small English-only model (Nemotron) takes over. If Maya fails, the page uses paid Gemini speech; Mochi calls have no such backup.

## Changing it

| To change | Edit |
|---|---|
| Hinglish replies and confirmation rules on Mochi calls | `src/realtime_voice/` (`gemini_live.py`, `confirm.py`, `llm_output.py`) |
| Words Gemma should know | `TERMS` in `deploy/listen_api.py`, or the dictation dictionary on the server |
| How Maya pronounces things | `deploy/spoken.py` |
| The discussion page and its prompt | `discussion/` |

Hinglish wording is used when `REALTIME_REPLY=hinglish` is set. Without it, replies are in English.

To install, copy the repository to the voice server. Run `sudo bash deploy/install.sh` for the shared parts or `sudo bash discussion/install.sh` for the page, then restart the service you changed. The page installer restarts the page itself. Both installers preserve an existing gateway unless you set `GATEWAY_UPGRADE=1`. Follow the [staged rollout and rollback guide](voice-rollout.md) for an upgrade.

Restarting cuts off a live call, so check first. This must print 0 (use 18791 for the page):

```
sudo ss -tnH state established "( sport = :18774 )" | wc -l
```

After changing the call engine, run `python -m pytest tests`. Leave `REALTIME_REPLY` unset, because some tests compare the English wording.

## Going back

| To undo | On the voice server |
|---|---|
| Maya | `sudo voices-use old` (return with `maya`) |
| Gemma | `sudo listen-use cohere` (return with `gemma`) |
| Hinglish replies and the new confirmation rules, on Mochi calls | Delete `/etc/systemd/system/realtime-voice-gemini.service.d/99-zzzzzz-hinglish.conf`, then `sudo systemctl daemon-reload` and restart the service |

The first two commands refuse to run during a call.

## Known limits

- The Mochi call engine takes one call at a time; a second caller is turned away as busy.
- It cannot tell callers apart, so everyone gets Hinglish until they ask for English.
- Gemma once wrote "theek nahi" for "galat", which softens the meaning.
- A bot's own work can still be slow. One lookup took about 85 seconds.
- The confirmation fix passed simulated calls. It has not yet been tried in a real one.

## Open

- **Verdict on Maya and Gemma:** keep the old voices and Cohere installed until the owner accepts the new ones.
- **Paused by the owner:** more voices and a voice picker, a "Start now" button, and free web search for topic research.
