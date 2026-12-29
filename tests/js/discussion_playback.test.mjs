import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const html = fs.readFileSync(path.join(root, 'discussion/index.html'), 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];

const elements = new Map();
class El {
  constructor(id = '') {
    this.id = id;
    this.value = '';
    this.textContent = '';
    this.hidden = false;
    this.className = '';
    this.children = [];
    this.attributes = {};
    this.options = [];
    this.style = {};
  }
  append(...nodes) { this.children.push(...nodes); }
  setAttribute(k, v) { this.attributes[k] = v; }
}
for (const id of ['voice', 'listen']) {
  const e = new El(id);
  e.options = id === 'voice'
    ? ['tanushree', 'nivedita', 'vrinda'].map(value => ({ value }))
    : ['hinglish', 'english'].map(value => ({ value }));
  elements.set(id, e);
}
const getEl = id => {
  if (!elements.has(id)) elements.set(id, new El(id));
  return elements.get(id);
};
const sources = [];
let workletNode = null;
class FakeCtx {
  constructor() {
    this.currentTime = 0;
    this.state = 'running';
    this.destination = {};
    this.audioWorklet = { addModule: async () => {} };
  }
  resume() {}
  close() { this.state = 'closed'; }
  createBuffer(channels, length, rate) {
    const data = new Float32Array(length);
    return { length, sampleRate: rate, duration: length / rate, getChannelData: () => data };
  }
  createBufferSource() {
    const src = {
      buffer: null, startedAt: null, stopped: false, onended: null,
      connect() { return this; },
      start(at) { this.startedAt = at; },
      stop() { this.stopped = true; },
    };
    sources.push(src);
    return src;
  }
  createMediaStreamSource() { return { connect: node => node }; }
  createGain() { return { gain: { value: 0 }, connect: node => node }; }
}
class FakeWorkletNode {
  constructor() {
    this.port = { onmessage: null };
    workletNode = this;
  }
  connect(node) { return node; }
}
const sockets = [];
class FakeSocket {
  constructor(url) { this.url = url; this.readyState = 1; this.sent = []; sockets.push(this); }
  send(text) { this.sent.push(JSON.parse(text)); }
  close() { this.readyState = 3; }
}
const clock = { now: 1000 };
const storage = new Map();
const context = vm.createContext({
  console, Buffer, Blob, URL, URLSearchParams, atob, btoa, setTimeout, clearTimeout, setInterval, clearInterval,
  sockets, sources, getWorkletNode: () => workletNode,
  document: {
    getElementById: getEl,
    createElement: () => new El(),
    body: { scrollHeight: 1000 },
    addEventListener() {},
  },
  localStorage: { getItem: k => storage.get(k) ?? null, setItem: (k, v) => storage.set(k, v) },
  location: { search: '', host: 'example.test' },
  history: { replaceState() {} },
  innerHeight: 800, scrollY: 0, scrollTo() {},
  navigator: {
    mediaDevices: { getUserMedia: async () => ({ getTracks: () => [{ stop() {} }] }) },
    wakeLock: { request: async () => ({ release() {} }) },
  },
  AudioContext: FakeCtx,
  AudioWorkletNode: FakeWorkletNode,
  WebSocket: FakeSocket,
  clock,
  performance: { now: () => clock.now },
  fetch: async url => {
    if (url === '/api/topics') return { ok: true, json: async () => [] };
    if (url === '/api/voice') return { ok: true, json: async () => ({ ready: true }) };
    throw new Error('unexpected fetch ' + url);
  },
});
context.window = context;

const appended = `
;(async () => {
  const ok = (value, message) => { if (!value) throw new Error(message); };
  const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

  // Timing keeps slow waits (>15s) and records missing playback/timeouts as failures.
  {
    const t = new LatencyTracker();
    t.voice(1000); t.pcm(1200);
    const result = t.playback(21000);
    ok(result.outcome === 'ok' && result.gap_ms === 20000, 'slow gap preserved');
    ok(t.delays[0] === 20 && t.failures === 0, 'slow gap counted');
    const missing = new LatencyTracker();
    missing.voice(0); missing.pcm(50);
    ok(missing.missing(500).outcome === 'missing_playback' && missing.failures === 1, 'missing playback failure');
    const timedOut = new LatencyTracker();
    timedOut.voice(0);
    ok(timedOut.timeout(30000).outcome === 'timeout' && timedOut.failures === 1, 'timeout failure');
  }

  const topic = { id: 'abcdef123456', topic: 'Test topic', state: 'ready', turns: 0 };
  await begin(topic, false);
  ok(c && c.ws === sockets.at(-1) && c.ws.readyState === 1, 'call connected');
  handle(c, { setupComplete: {} }, false);
  const ws = c.ws;
  ok(!ws.sent.some(m => m.playback), 'no unsolicited playback frame');
  const open = ws.sent.find(m => m.clientContent);
  ok(open && open.clientContent.turns[0].parts[0].text.includes('one short, useful sentence'), 'short useful opening');

  const loud = new Int16Array(640).fill(1000);
  const speak = () => getWorkletNode().port.onmessage({ data: loud.buffer });
  clock.now = 1000;
  speak(); speak();  // last voiced input before the reply
  clock.now = 1200;
  const total = 24000; // one second at 24 kHz
  const raw = Buffer.alloc(total * 2);
  for (let i = 0; i < total; i++) raw.writeInt16LE(1000, i * 2);
  handle(c, { serverContent: {
    modelTurn: { parts: [{ inlineData: { data: raw.toString('base64') } }] },
    playback: { reply: 'r1', start: 0, samples: total },
  } }, false);
  ok(!ws.sent.some(m => m.playback && m.playback.timing), 'no timing before audio clock reaches start');
  c.ctx.currentTime = 0.03;
  clock.now = 1230;
  await sleep(60);
  const timing = ws.sent.find(m => m.playback && m.playback.timing && m.playback.timing.outcome === 'ok');
  ok(timing && timing.playback.timing.gap_ms === 230, 'first playback uses one client clock');
  ok(c.sources.size === 1 && c.replies.get('r1'), 'tagged audio scheduled');
  ok(c.contract, 'playback contract active');

  // Local credible speech pauses immediately and acknowledges only rendered samples.
  c.ctx.currentTime = 0.25;
  clock.now = 1400;
  speak();
  ok(c.pausedLocal && c.sources.size === 0, 'local pause stopped playback');
  const paused = ws.sent.filter(m => m.playback && m.playback.state === 'paused').at(-1);
  ok(paused && paused.playback.reply === 'r1', 'pause ack sent');
  const rendered = paused.playback.sample;
  ok(rendered > 5000 && rendered < 6000 && rendered < total, 'rendered sample, not whole reply: ' + rendered);

  // Resume replays from the acknowledged sample, not from the start.
  handle(c, { serverContent: { playback: { action: 'resume' } } }, false);
  ok(!c.pausedLocal, 'resumed');
  const r1 = c.replies.get('r1');
  ok(r1.segments.length === 1 && r1.segments[0].start === rendered, 'resume starts at rendered sample');
  ok(r1.segments[0].end === total, 'remaining audio is still there');

  // Stopping reports the new rendered sample and cancels the reply.
  c.ctx.currentTime = 0.4;
  handle(c, { serverContent: { interrupted: true } }, false);
  const stopped = ws.sent.filter(m => m.playback && m.playback.state === 'stopped').at(-1);
  ok(stopped && stopped.playback.reply === 'r1' && stopped.playback.sample < total, 'stop ack uses rendered sample');
  ok(c.cancelled.has('r1') && c.replies.size === 0 && c.sources.size === 0, 'reply cancelled');

  // A delayed packet for the cancelled reply stays silent.
  const sentBefore = ws.sent.length;
  handle(c, { serverContent: {
    modelTurn: { parts: [{ inlineData: { data: raw.toString('base64') } }] },
    playback: { reply: 'r1', start: 0, samples: total },
  } }, false);
  ok(c.replies.size === 0 && c.sources.size === 0 && ws.sent.length === sentBefore, 'delayed cancelled packet stayed silent');

  // Finishing the next reply reports the complete rendered length once.
  const small = Buffer.alloc(4800 * 2);
  for (let i = 0; i < 4800; i++) small.writeInt16LE(1000, i * 2);
  handle(c, { serverContent: {
    modelTurn: { parts: [{ inlineData: { data: small.toString('base64') } }] },
    playback: { reply: 'r2', start: 0, samples: 4800 },
  } }, false);
  handle(c, { serverContent: { turnComplete: true } }, false);
  const lastSource = sources.at(-1);
  ok(lastSource && lastSource.onended, 'r2 source scheduled');
  lastSource.onended();
  const finished = ws.sent.filter(m => m.playback && m.playback.state === 'finished').at(-1);
  ok(finished && finished.playback.reply === 'r2' && finished.playback.sample === 4800, 'finish ack');
  ok(!c.replies.has('r2'), 'finished reply storage freed');

  // Finished chunks release PCM before the reply as a whole finishes.
  const chunkRaw = Buffer.alloc(2400 * 2);
  for (let i = 0; i < 2400; i++) chunkRaw.writeInt16LE(1000, i * 2);
  const chunkB64 = chunkRaw.toString('base64');
  for (const start of [0, 2400]) {
    handle(c, { serverContent: {
      modelTurn: { parts: [{ inlineData: { data: chunkB64 } }] },
      playback: { reply: 'r3', start, samples: 2400 },
    } }, false);
  }
  handle(c, { serverContent: { turnComplete: true } }, false);
  const r3 = c.replies.get('r3');
  const r3Sources = sources.slice(-2);
  ok(r3 && r3.chunks.length === 2, 'r3 chunks scheduled');
  r3Sources[0].onended();
  ok(r3.chunks[0].pcm === null && c.replies.has('r3'), 'ended chunk pcm freed');
  r3Sources[1].onended();
  ok(!c.replies.has('r3'), 'finished multi-chunk reply freed');

  // Browser timeout path reports missing playback without inventing timing.
  c.tracker.cancel();
  c.tracker.limit = 5;
  c.tracker.voice(performance.now());
  armTimeout(c);
  await sleep(30);
  const failed = ws.sent.find(m => m.playback && m.playback.timing && m.playback.timing.outcome === 'timeout');
  ok(failed && failed.playback.timing.waited_ms >= 0 && c.tracker.failures === 1, 'timeout timing sent');

  const fresh = async () => {
    if (c) hang();
    await begin(topic, false);
    handle(c, { setupComplete: {} }, false);
    return c;
  };

  // Pausing before the scheduled start sends no timing success and cancels its check.
  {
    const me = await fresh();
    const sock = me.ws;
    clock.now = 2000; speak(); speak();
    clock.now = 2100;
    handle(me, { serverContent: {
      modelTurn: { parts: [{ inlineData: { data: raw.toString('base64') } }] },
      playback: { reply: 'p1', start: 0, samples: total },
    } }, false);
    handle(me, { serverContent: { playback: { action: 'pause' } } }, false);
    ok(me.pausedLocal && me.sources.size === 0, 'paused before scheduled start');
    const paused = sock.sent.filter(m => m.playback && m.playback.state === 'paused').at(-1);
    ok(paused && paused.playback.reply === 'p1' && paused.playback.sample === 0, 'pause before start acked zero');
    clock.now = 2200; me.ctx.currentTime = 0.2;
    await sleep(60);
    ok(!sock.sent.some(m => m.playback && m.playback.timing), 'no timing ok after pause before start');
    ok(me.startCheck === null, 'pause cancelled stale start check');
  }

  // Stopping before the scheduled start also cancels the pending check.
  {
    const me = await fresh();
    const sock = me.ws;
    clock.now = 3000; speak(); speak();
    clock.now = 3100;
    handle(me, { serverContent: {
      modelTurn: { parts: [{ inlineData: { data: raw.toString('base64') } }] },
      playback: { reply: 's1', start: 0, samples: total },
    } }, false);
    handle(me, { serverContent: { interrupted: true } }, false);
    const stopped = sock.sent.filter(m => m.playback && m.playback.state === 'stopped').at(-1);
    ok(stopped && stopped.playback.reply === 's1' && stopped.playback.sample === 0, 'stop before start acked zero');
    clock.now = 3200; me.ctx.currentTime = 0.2;
    await sleep(60);
    ok(!sock.sent.some(m => m.playback && m.playback.timing), 'no timing ok after stop before start');
    ok(me.startCheck === null, 'stop cancelled stale start check');
  }

  // Legacy fallback never advertises playback, and waits for real audio clock progress.
  {
    const me = await fresh();
    const sock = me.ws;
    ok(!sock.sent.some(m => m.playback), 'legacy call sends no playback frames');
    clock.now = 4000; speak(); speak();
    clock.now = 4100;
    me.ctx.state = 'suspended';
    const mini = Buffer.alloc(4800 * 2);
    for (let i = 0; i < 4800; i++) mini.writeInt16LE(1000, i * 2);
    handle(me, { serverContent: {
      modelTurn: { parts: [{ inlineData: { data: mini.toString('base64') } }] },
    } }, false);
    ok(me.sources.size === 1, 'legacy audio scheduled');
    await sleep(70);
    ok(!sock.sent.some(m => m.playback && m.playback.timing), 'suspended clock reports no playback');
    clock.now = 4130; me.ctx.state = 'running'; me.ctx.currentTime = 0.03;
    await sleep(70);
    ok(me.tracker.delays.at(-1) === 0.13, 'legacy timing stays local');
    ok(!sock.sent.some(m => m.playback), 'legacy gateway receives no playback frames');
  }

  if (c) hang();
  console.log('JS playback tests passed');
})()
`;
const result = vm.runInContext(script + appended, context);
if (result && typeof result.then === 'function') await result;
