# A voice assistant you can interrupt, correct and come back to

Research proposal · 29 December 2026 · No deployment decision

Keep Gemma, DeepSeek and Maya for the first round. Give the caller control over when the assistant speaks, what it remembers and what it acts on. The most valuable change is being able to correct the assistant halfway through a sentence without losing the thread or repeating a request.

## What the evidence supports

The [setup guide](speech-pipeline.md) reports roughly 0.5 seconds to DeepSeek’s first sentence on the faster call hosts and 0.04 seconds for Maya to start. Even eliminating that synthesis startup saves only about 40 ms. The discussion page uses different hosts. The GPU already uses about 11.6 of 16 GB for the two local models.

> 🧠 **From Hindsight memory** — Browser simulations on December 26 recorded 1.6–2.5 seconds to the first reply, before the December 27 routing changes.

There is no comparable current microphone-to-speaker baseline in the evidence reviewed. The [browser](../discussion/index.html#L176) counts incoming audio before it plays, skips delays of 15 seconds or more and schedules audio at least 30 ms ahead. That can hide the worst waits. The [service override](../deploy/calls-hinglish.conf) alone cannot establish which code and optional features are live.

## 1 · Make interruptions feel natural

Start with Discuss, where a mistake cannot send a bot command. Then apply the same playback contract to Mochi.

- The [player](../src/realtime_voice/floor.py#L91) estimates how much speech reached the caller using a server clock. Give each reply an ID and have the client report the last sample rendered when it pauses, stops or finishes. Save only the matching words in conversation history. A delayed packet from a cancelled reply must stay silent.
- Reuse the existing acknowledgment rules. Pause locally on credible speech, resume on “haan,” yield on “haan, lekin…”. A yes while the assistant is speaking must never double as approval of an unfinished read-back.
- Keep whole-turn recognition. The [discussion gateway](../discussion/app.py#L339) already cancels stale transcriptions. Check which preparation already overlaps the final pause before adding more. If the wait is mostly after transcription, ask for one short, useful opening sentence that Maya can stream immediately. If the wait is mostly before transcription, reuse the first stable pause transcript only while the audio is unchanged.
- Only consider generating a private draft early if a measured gap remains. Allow at most one per turn, with no tools, no playback and no history until the transcript is final. Discard it on resumed speech. It can send unfinished thoughts to a hosted provider and incur charges even when discarded, so leave it off without approval.

[Voice-Light](https://arxiv.org/abs/2609.20995) supports reversible playback and client acknowledgments. Its 758 ms median covers only 36 turns from detected endpoint to server audio. Its early learned detector caught only 12.53% of turn ends at the reported cutoff rate. Keep a timing fallback. [TurnBench’s December analysis](https://arxiv.org/abs/2612.05869) explains why high benchmark recall can hide late decisions.

## 2 · Keep talking while Mochi works

The [existing protocol](../README.md#L127) already accepts queued work and delayed results. Build on it by giving each job a stable ID that survives reconnects and a revision number for corrections.

For “check tomorrow’s flight… actually Friday,” keep the conversation open, mark the old lookup superseded, and announce only Friday’s result. Report cancellation only when the worker confirms it. If a change may already have happened, check its status before any retry. A changed booking always needs a fresh read-back and yes. Give concrete progress when available and retain quiet-line check-ins as a fallback.

[X-Live](https://arxiv.org/abs/2612.14829) reports 47% first-attempt success against 23% for its strongest external baseline on its own asynchronous benchmark. [AmphionLive](https://arxiv.org/abs/2612.13684) independently separates conversation from background work. Neither establishes performance on this hardware or Hinglish. An 85-second lookup can coexist with conversation even if the lookup itself takes just as long.

## 3 · Make Hinglish more reliable

The [listener](../deploy/listen_api.py#L110) appends up to 80 saved terms before topic terms. Rank terms locally by active topic, recent corrections and nearby words. Keep common technical terms and reserve space for the current topic. Avoid sending an entire personal dictionary to the reply model.

Try a second listen only for an ambiguous high-impact name, number or negation, initially on dictation where extra delay matters less. If meaning is still uncertain in a call, ask about that word alone. Preserve verbatim calls, polished dictation and one Gemma endpoint.

[Selective retrieval research](https://arxiv.org/abs/2609.30694) found gains across three specialist domains. Transfer to Hinglish remains unproven. [Voice of India](https://arxiv.org/abs/2604.19151) shows why spelling variants distort word-error scores. Count a changed recipient or missing “nahi” separately from harmless spelling differences.

## 4 · Make an hour-long discussion cumulative

[Resume currently takes the last 60,000 characters](../discussion/app.py#L488). Keep the recent exchange verbatim alongside a compact list of claims, source links, objections, corrections and unanswered questions. Preserve the link from each research note to its source during preparation. Retrieve the original exchange around a relevant objection, including later corrections. Use the existing topic storage and deletion lifecycle.

[December’s D-ACR paper](https://arxiv.org/abs/2612.01976) found better retrieval with fewer turns on four memory benchmarks. Start with local text search and neighboring turns. Add a model only if specific missed references justify it.

## One future check, using ordinary calls

No replay campaign. First confirm effective feature flags and build identity from local startup metadata. Collect timing and outcome counters only, with no new recordings or transcript logs. Separate Mochi from Discuss and compare similar turn lengths before and after one change. Count cancelled hosted requests in cost.

1. Record last voiced input, pause decision, transcript ready, first speakable sentence, first PCM received and first client playback. Preserve timeouts and missing playback as failures. Use one client clock for the overall gap and server durations for the breakdown.
2. Proposed target for ordinary replies is a median below 800 ms and a 95th percentile below 1.5 seconds from speech end to meaningful playback, with no increase in premature cutoffs or cost per minute. Report sample counts and individual slow cases until the tail estimate is credible.
3. Aim to stop playback within 150 ms of interruption onset. Check that a short acknowledgment resumes the right phrase, a correction cancels it, and the next answer never assumes unheard words.
4. A background lookup must allow a follow-up before completion. A revised task must suppress stale results. Any duplicate action, unconfirmed change or invented completion blocks rollout.
5. After resuming a long discussion, the assistant should explain an early objection, cite its evidence and honor a later correction. Track wrong names, numbers and negations per actual occurrence.

Treat 100× as a possible reduction in a specific failure rate only after a baseline exists. A small clean sample cannot establish it. Defer fine-tuning, another resident model and wholesale replacement until a recurring failure survives these changes.
