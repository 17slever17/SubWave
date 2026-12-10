const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

function harness() {
  const sockets = [];
  const timers = new Map();
  let nextTimer = 1;
  let payload = null;
  class Socket {
    static OPEN = 1;
    static CONNECTING = 0;
    constructor(url) { this.url = url; this.readyState = 0; this.sent = []; sockets.push(this); }
    send(data) { this.sent.push(data); }
    close(code, reason) { this.closed = { code, reason }; this.readyState = 3; }
    open() { this.readyState = 1; this.onopen?.(); }
    ready() { this.onmessage({ data: JSON.stringify({ type: 'ready', protocol_version: 2, format: 'f32le' }) }); }
  }
  const context = vm.createContext({
    chrome: { runtime: { sendMessage: async () => {}, onMessage: { addListener() {} } } },
    WebSocket: Socket, AbortController, console,
    fetch: async url => ({ ok: Boolean(payload) && url.includes(':7860/'), json: async () => payload }),
    setTimeout: fn => { const id = nextTimer++; timers.set(id, fn); return id; },
    clearTimeout: id => timers.delete(id), setInterval: () => 99, clearInterval() {},
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname, '../browser-extension/offscreen.js'), 'utf8'), context);
  vm.runInContext(`mediaStream = { getTracks: () => [] }; captureTabId = 3; captureSessionStartedAt = 123;
    captureSessionId = 'session'; captureClockAnchor = { sample_cursor: 0, epoch_time_us: 1 };
    audioContext = { sampleRate: 48000, close: async () => {} };`, context);
  return {
    sockets, timers, context,
    setPayload(runtime) { payload = runtime === null ? null : { service: 'realtime-translator', runtime }; },
    poll: () => vm.runInContext('pollWebuiStatus()', context),
    run: code => vm.runInContext(code, context),
    fireTimers() { for (const [id, fn] of [...timers]) { timers.delete(id); fn(); } },
  };
}

const status = port => ({ state: 'running', browser_bridge_port: 9123, browser_audio_port: port });
const pcm = `sendPCM({ samples: new Float32Array([0.25]).buffer, sample_cursor: 0, capture_end_epoch_us: 1 })`;

test('no audio connection or PCM before discovery; invalid and null ports never guessed', async () => {
  const h = harness();
  h.run('connectAudioSocket()');
  assert.equal(h.run(pcm), false);
  await h.poll();
  for (const port of [null, 0, 65536, '8766', 1.5, -1]) {
    h.setPayload(status(port));
    // Permit a new discovery after the failed probe.
    h.run('webuiLastDiscoveryAt = 0');
    await h.poll();
  }
  assert.equal(h.sockets.length, 0);
  assert.equal(h.run('socketDroppedFrames'), 1);
});

test('advertised audio port is independent of bridge; switch invalidates old callbacks and PCM', async () => {
  const h = harness();
  h.setPayload(status(9234)); await h.poll();
  const old = h.sockets[0];
  assert.equal(old.url, 'ws://127.0.0.1:9234/audio?session_started_at=123');
  old.open(); old.ready();
  assert.equal(JSON.parse(old.sent[0]).type, 'stream_start');
  assert.equal(h.run(pcm), true);
  h.setPayload(status(9345)); await h.poll();
  const current = h.sockets[1];
  assert.equal(old.closed.code, 1000);
  assert.equal(h.run(pcm), false);
  old.ready(); old.onerror(); old.onclose({ code: 4001 });
  assert.equal(h.run('mediaStream !== null'), true);
  assert.equal(h.run('backendConnected'), false);
  assert.equal(h.timers.size, 1);
  current.open(); current.ready();
  assert.equal(h.run(pcm), true);
  assert.equal(old.sent.length, 2);
  assert.equal(current.sent.length, 2);
  h.setPayload(status(null)); await h.poll();
  assert.equal(current.closed.code, 1000);
  assert.equal(h.run(pcm), false);
});

test('reconnect backoff, unchanged port, disappearance and restart', async () => {
  const h = harness();
  h.setPayload(status(8766)); await h.poll();
  const first = h.sockets[0]; first.open(); first.ready();
  await h.poll();
  assert.equal(h.sockets.length, 1);
  first.onclose({ code: 1006 });
  assert.equal(h.timers.size, 1);
  await h.poll();
  assert.equal(h.sockets.length, 1);
  h.fireTimers();
  assert.equal(h.sockets.length, 2);
  h.setPayload(null); await h.poll();
  assert.equal(h.sockets[1].closed.code, 1000);
  assert.equal(h.run('browserAudioPort'), null);
  await h.run('stopCapture()');
  h.run(`mediaStream = { getTracks: () => [] }; captureTabId = 3; captureSessionStartedAt = 456`);
  h.setPayload(status(9555)); await h.poll();
  assert.equal(h.sockets.at(-1).url, 'ws://127.0.0.1:9555/audio?session_started_at=456');
});

test('legacy audio default requires discovered running status; explicit null does not fall back', async () => {
  const h = harness();
  h.setPayload({ state: 'idle' }); await h.poll();
  assert.equal(h.sockets.length, 0);
  h.setPayload({ state: 'running' }); await h.poll();
  assert.match(h.sockets[0].url, /^ws:\/\/127\.0\.0\.1:8766\/audio\?/);
  h.setPayload(status(null)); await h.poll();
  assert.equal(h.run('browserAudioPort'), null);
  assert.equal(h.sockets[0].closed.code, 1000);
});

test('one missed WebUI poll preserves open audio; a second miss disconnects', async () => {
  const h = harness();
  h.setPayload(status(9222)); await h.poll();
  const socket = h.sockets[0]; socket.open(); socket.ready();
  h.setPayload(null); await h.poll();
  assert.equal(socket.closed, undefined);
  assert.equal(h.run(pcm), true);
  await h.poll();
  assert.equal(socket.closed.code, 1000);
  assert.equal(h.run(pcm), false);
  assert.equal(h.run('mediaStream !== null'), true);
});

test('capture takeover from the current socket still stops capture', async () => {
  const h = harness();
  h.setPayload(status(9222)); await h.poll();
  h.sockets[0].open(); h.sockets[0].ready();
  h.sockets[0].onclose({ code: 4001 });
  assert.equal(h.run('mediaStream'), null);
  await Promise.resolve();
});

test('open socket sends nothing until valid v2 ready and preserves its capture clock', async () => {
  const h = harness();
  h.setPayload(status(9222)); await h.poll();
  const socket = h.sockets[0]; socket.open();
  assert.equal(h.run('backendConnected'), false);
  assert.equal(h.run(pcm), false);
  socket.onmessage({ data: 'not json' });
  socket.onmessage({ data: JSON.stringify({ type: 'ready', protocol_version: 1, format: 'f32le' }) });
  socket.onmessage({ data: JSON.stringify({ type: 'ready', protocol_version: 2, format: 's16le' }) });
  assert.equal(socket.sent.length, 0);
  socket.ready();
  assert.equal(h.run('backendConnected'), true);
  const metadata = JSON.parse(socket.sent[0]);
  assert.deepEqual(metadata.clock_anchor, { sample_cursor: 0, epoch_time_us: 1 });
  assert.equal(metadata.session_id, 'session');
  assert.equal(h.run(pcm), true);
  assert.equal(socket.sent.length, 2);
});

test('silent socket is closed after bounded ready timeout and retries', async () => {
  const h = harness();
  h.setPayload(status(9222)); await h.poll();
  const socket = h.sockets[0]; socket.open();
  h.fireTimers();
  assert.equal(socket.closed.reason, 'Audio ready timeout');
  assert.equal(socket.sent.length, 0);
  socket.onclose({ code: 1000 });
  assert.equal(h.timers.size, 1);
  h.fireTimers();
  assert.equal(h.sockets.length, 2);
});
