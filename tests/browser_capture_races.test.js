const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

const worker = fs.readFileSync(path.join(__dirname, '../browser-extension/service-worker.js'), 'utf8');
const popup = fs.readFileSync(path.join(__dirname, '../browser-extension/capture-popup.js'), 'utf8');
const deferred = () => { let resolve; const promise = new Promise(r => { resolve = r; }); return { promise, resolve }; };

function harness() {
  const events = {};
  const event = name => ({ addListener: fn => { events[name] = fn; } });
  const tabs = new Map([[1, { id: 1, url: 'https://www.bilibili.com/video/BV1' }], [2, { id: 2, url: 'https://www.youtube.com/watch?v=2' }]]);
  const calls = [];
  const storage = {};
  const action = async ({ tabId }) => { if (!tabs.has(tabId)) throw new Error(`No tab with id: ${tabId}.`); };
  const chrome = {
    storage: { session: { get: async key => ({ [key]: storage[key] }), set: async value => Object.assign(storage, value), remove: async key => { delete storage[key]; } } },
    action: { setIcon: action, setBadgeText: action, setTitle: action, setBadgeBackgroundColor: action },
    tabs: { get: async id => { if (!tabs.has(id)) throw new Error(`No tab with id: ${id}.`); return { ...tabs.get(id) }; }, query: async () => [...tabs.values()], sendMessage: async () => {}, onActivated: event('activated'), onUpdated: event('updated'), onRemoved: event('removed') },
    tabCapture: { getCapturedTabs: async () => [], getMediaStreamId: async () => 'stream', onStatusChanged: event('captureStatus') },
    offscreen: { createDocument: async () => {} },
    runtime: { getURL: x => x, getContexts: async () => [{}], sendMessage: async msg => { calls.push(msg); return { ok: true }; }, onMessage: event('message'), onInstalled: event('installed'), onStartup: event('startup') },
  };
  const context = vm.createContext({ chrome, URL, console });
  vm.runInContext(worker, context);
  const call = expression => vm.runInContext(expression, context);
  return { chrome, tabs, calls, events, call };
}

test('closing captured tab does not reject cleanup when action no longer exists', async () => {
  const h = harness();
  await h.call('startCapture({id: 1, url: "https://www.bilibili.com/video/BV1"}, "stream")');
  h.tabs.delete(1);
  await h.call('stopCapture()');
  assert.equal(h.call('captureTabId'), null);
  assert.ok(h.calls.some(x => x.type === 'STOP_CAPTURE'));
});

test('replacement target closing during offscreen readiness leaves old capture armed', async () => {
  const h = harness();
  await h.call('startCapture({id: 2, url: "https://www.youtube.com/watch?v=2"}, "old")');
  h.calls.length = 0;
  const gate = deferred();
  const entered = deferred();
  h.chrome.runtime.getContexts = async () => { entered.resolve(); return gate.promise; };
  const replacement = h.call('startCapture({id: 1, url: "https://www.bilibili.com/video/BV1"}, "new")');
  await entered.promise;
  h.tabs.delete(1);
  h.events.removed(1);
  gate.resolve([{}]);
  await assert.rejects(replacement);
  assert.equal(h.call('captureTabId'), 2);
  assert.ok(!h.calls.some(x => x.type === 'STOP_CAPTURE' || x.type === 'START_CAPTURE'));
});

test('closed tab during offscreen start is stopped and never marked captured', async () => {
  const h = harness();
  const gate = deferred();
  h.chrome.runtime.sendMessage = async msg => { h.calls.push(msg); if (msg.type === 'START_CAPTURE') return gate.promise; return { ok: true }; };
  const start = h.call('startCapture({id: 1, url: "https://www.bilibili.com/video/BV1"}, "stream")');
  while (!h.calls.some(x => x.type === 'START_CAPTURE')) await new Promise(r => setImmediate(r));
  h.tabs.delete(1);
  h.events.removed(1);
  gate.resolve({ ok: true });
  await assert.rejects(start);
  assert.equal(h.call('captureTabId'), null);
  assert.ok(h.calls.some(x => x.type === 'STOP_CAPTURE'));
});

test('navigation to non-video during startup is not captured', async () => {
  const h = harness();
  const gate = deferred();
  h.chrome.runtime.sendMessage = async msg => { h.calls.push(msg); if (msg.type === 'START_CAPTURE') return gate.promise; return { ok: true }; };
  const start = h.call('startCapture({id: 1, url: "https://www.bilibili.com/video/BV1"}, "stream")');
  while (!h.calls.some(x => x.type === 'START_CAPTURE')) await new Promise(r => setImmediate(r));
  h.tabs.set(1, { id: 1, url: 'https://www.bilibili.com/bangumi/play/1' });
  h.events.updated(1, { url: 'https://www.bilibili.com/bangumi/play/1' }, h.tabs.get(1));
  gate.resolve({ ok: true });
  await assert.rejects(start);
  assert.equal(h.call('captureTabId'), null);
  assert.ok(h.calls.some(x => x.type === 'STOP_CAPTURE'));
});

test('failed cleanup preserves the target-change error', async () => {
  const h = harness();
  const gate = deferred();
  h.chrome.runtime.sendMessage = async msg => {
    if (msg.type === 'START_CAPTURE') return gate.promise;
    if (msg.type === 'STOP_CAPTURE') throw new Error('stop failed');
    return { ok: true };
  };
  const start = h.call('startCapture({id: 1, url: "https://www.bilibili.com/video/BV1"}, "stream")');
  await new Promise(r => setImmediate(r));
  h.tabs.set(1, { id: 1, url: 'https://www.bilibili.com/bangumi/play/1' });
  h.events.updated(1, { url: 'https://www.bilibili.com/bangumi/play/1' });
  gate.resolve({ ok: true });
  await assert.rejects(start, /target tab changed/i);
  assert.equal(h.call('captureTabId'), null);
});

test('popup hands the original URL to a successful worker start', async () => {
  const h = harness();
  const messages = [];
  const chrome = { storage: { session: { get: async () => ({}), remove: async () => {} } },
    tabs: { query: async () => [{ ...h.tabs.get(1) }] },
    tabCapture: { getMediaStreamId: async () => 'stream' },
    runtime: { sendMessage: msg => {
      messages.push(msg);
      return new Promise(resolve => h.events.message(msg, {}, resolve));
    } } };
  const closed = deferred();
  vm.runInNewContext(popup, { chrome, window: { close: closed.resolve }, Date });
  await closed.promise;
  assert.equal(messages.find(x => x.type === 'START_CAPTURE_WITH_STREAM').tabUrl, 'https://www.bilibili.com/video/BV1');
  assert.equal(h.call('captureTabId'), 1);
});

test('popup does not stop another captured tab before capture grant', async () => {
  const calls = [];
  const chrome = { storage: { session: { get: async () => ({}), remove: async () => {} } },
    tabs: { query: async () => [{ id: 1 }] },
    tabCapture: { getMediaStreamId: async () => { throw new Error('Permission denied'); } },
    runtime: { sendMessage: async msg => { calls.push(msg); return { captureTabId: 2 }; } } };
  vm.runInNewContext(popup, { chrome, window: { close() {} }, Date });
  await new Promise(r => setTimeout(r, 20));
  assert.ok(!calls.some(x => x.type === 'STOP_CAPTURE_REQUEST'));
  assert.ok(calls.some(x => x.type === 'POPUP_CAPTURE_ERROR' && x.error === 'Permission denied'));
});

test('popup target changed after grant returns error without starting or stopping another capture', async () => {
  const h = harness();
  await h.call('startCapture({id: 2, url: "https://www.youtube.com/watch?v=2"}, "old")');
  h.calls.length = 0;
  h.tabs.set(1, { id: 1, url: 'https://www.youtube.com/watch?v=changed' });
  const response = await new Promise(resolve => h.events.message({ type: 'START_CAPTURE_WITH_STREAM', tabId: 1, tabUrl: 'https://www.bilibili.com/video/BV1', streamId: 'new' }, {}, resolve));
  assert.equal(response.ok, false);
  assert.match(response.error, /target tab changed/i);
  assert.equal(h.call('captureTabId'), 2);
  assert.equal(h.calls.length, 0);
});

test('error response survives unrelated action failure', async () => {
  const h = harness();
  h.chrome.action.setBadgeText = async () => { throw new Error('Badge permission failed'); };
  const response = await new Promise(resolve => h.events.message({ type: 'START_CAPTURE_WITH_STREAM', tabId: 1, tabUrl: 'https://wrong.example/', streamId: 'new' }, {}, resolve));
  assert.equal(response.ok, false);
  assert.match(response.error, /target tab changed/i);
});

test('delayed stop for another tab does not stop current capture', async () => {
  const h = harness();
  await h.call('startCapture({id: 2, url: "https://www.youtube.com/watch?v=2"}, "stream")');
  h.events.message({ type: 'CAPTURE_STOPPED', tabId: 1 }, {}, () => {});
  await new Promise(r => setImmediate(r));
  assert.equal(h.call('captureTabId'), 2);
});
