const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

function harness() {
  const statuses = new Map();
  const requests = [];
  let now = 10000;
  class Clock extends Date { static now() { return now; } }
  class Socket {
    static OPEN = 1;
    static CONNECTING = 0;
    constructor(url) { this.url = url; this.readyState = 0; }
    close() { this.readyState = 3; }
  }
  const ctx = vm.createContext({
    Date: Clock, WebSocket: Socket, AbortController, console,
    chrome: { runtime: { sendMessage: async () => {}, onMessage: { addListener() {} } } },
    fetch: async url => {
      const port = Number(new URL(url).port);
      requests.push(port);
      const runtime = statuses.get(port);
      return { ok: Boolean(runtime), json: async () => ({ service: 'realtime-translator', runtime }) };
    },
    setTimeout: () => 1, clearTimeout() {}, setInterval: () => 1, clearInterval() {},
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname, '../browser-extension/offscreen.js'), 'utf8'), ctx);
  vm.runInContext('mediaStream = {}; captureTabId = 7', ctx);
  return {
    statuses, requests,
    advance: ms => { now += ms; },
    poll: () => vm.runInContext('pollWebuiStatus()', ctx),
    get: name => vm.runInContext(name, ctx),
    run: code => vm.runInContext(code, ctx),
  };
}

const idle = () => ({ state: 'idle', browser_bridge_port: null, browser_audio_port: null });
const active = (state = 'running') => ({ state, browser_bridge_port: 51518, browser_audio_port: 8766 });

test('active service wins the live idle/active split and remains sticky', async () => {
  const h = harness();
  h.statuses.set(7860, idle()); h.statuses.set(7861, active());
  await h.poll();
  assert.equal(h.get('webuiPort'), 7861);
  assert.equal(h.get('browserBridgePort'), 51518);
  assert.equal(h.get('browserAudioPort'), 8766);
  h.statuses.set(7860, active()); h.advance(5000); h.requests.length = 0;
  await h.poll();
  assert.deepEqual(h.requests, [7861]);
  assert.equal(h.get('webuiPort'), 7861);
});

test('idle periodically rescans and finds a later start without retoggling', async () => {
  const h = harness();
  h.statuses.set(7860, idle()); await h.poll();
  h.statuses.set(7861, active()); h.advance(1200); h.requests.length = 0;
  await h.poll();
  assert.deepEqual(h.requests, [7860]);
  assert.equal(h.get('runtimeState'), 'idle');
  h.advance(1200); await h.poll();
  assert.equal(h.get('webuiPort'), 7861);
  assert.equal(h.get('runtimeState'), 'running');
});

test('pause remains selected; stopping and idle clear endpoints and allow discovery', async () => {
  const h = harness();
  h.statuses.set(7860, idle()); h.statuses.set(7861, active()); await h.poll();
  h.statuses.set(7861, active('paused')); h.advance(1200); await h.poll();
  assert.equal(h.get('runtimeState'), 'paused');
  assert.equal(h.get('webuiPort'), 7861);
  h.statuses.set(7861, { ...idle(), state: 'stopping' }); h.advance(1200); await h.poll();
  assert.equal(h.get('browserAudioPort'), null);
  assert.equal(h.get('browserBridgePort'), null);
  h.statuses.set(7860, active()); h.advance(2400); await h.poll();
  assert.equal(h.get('webuiPort'), 7860);
  assert.equal(h.get('runtimeState'), 'running');
  h.statuses.set(7860, idle()); h.advance(2400); await h.poll();
  assert.equal(h.get('runtimeState'), 'idle');
  assert.equal(h.get('browserAudioPort'), null);
});

test('starting is preferred to idle and is rescanned for a ready service', async () => {
  const h = harness();
  h.statuses.set(7860, idle()); h.statuses.set(7861, { ...idle(), state: 'starting' });
  await h.poll(); assert.equal(h.get('webuiPort'), 7861);
  h.statuses.set(7862, active()); h.advance(2400); await h.poll();
  assert.equal(h.get('webuiPort'), 7862);
});

test('bridge-only or invalid audio does not pin out a ready instance', async () => {
  for (const audio of [null, 0, '8766']) {
    const h = harness();
    h.statuses.set(7860, { ...active(), browser_audio_port: audio });
    await h.poll();
    h.statuses.set(7861, active()); h.advance(2400); await h.poll();
    assert.equal(h.get('webuiPort'), 7861);
    assert.equal(h.get('browserAudioPort'), 8766);
  }
});

test('downloading outranks idle but yields to a ready instance', async () => {
  const h = harness();
  h.statuses.set(7860, idle()); h.statuses.set(7861, { ...idle(), state: 'downloading' });
  await h.poll(); assert.equal(h.get('webuiPort'), 7861);
  h.statuses.set(7862, active()); h.advance(2400); await h.poll();
  assert.equal(h.get('webuiPort'), 7862);
});

test('one missed active probe does not switch to an idle neighbor', async () => {
  const h = harness();
  h.statuses.set(7860, idle()); h.statuses.set(7861, active()); await h.poll();
  h.statuses.delete(7861); h.advance(2400); await h.poll();
  assert.equal(h.get('webuiPort'), 7861);
  h.statuses.set(7861, active()); await h.poll();
  assert.equal(h.get('webuiPort'), 7861);
  assert.equal(h.get('runtimeState'), 'running');
});

test('a stale discovery cannot select a port after capture generation changes', async () => {
  const h = harness();
  h.statuses.set(7861, active());
  const pending = h.poll();
  h.run('webuiGeneration += 1; webuiPort = null');
  await pending;
  assert.equal(h.get('webuiPort'), null);
  assert.equal(h.get('browserAudioPort'), null);
});
