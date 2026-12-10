const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const source = name => fs.readFileSync(path.join(__dirname, '../browser-extension', name), 'utf8');
const tick = () => new Promise(resolve => setImmediate(resolve));

test('offscreen discovers, validates, resets and publishes bridge ports', async () => {
  let payload = { service: 'realtime-translator', runtime: { state: 'running', browser_bridge_port: 9123, browser_audio_port: null } };
  const messages = [];
  const ctx = vm.createContext({
    chrome: { runtime: { sendMessage: m => { messages.push(m); return Promise.resolve(); }, onMessage: { addListener() {} } } },
    fetch: async url => ({ ok: url.includes(':7862/'), json: async () => payload }),
    AbortController, setTimeout, clearTimeout, setInterval, clearInterval, console,
  });
  vm.runInContext(source('offscreen.js'), ctx);
  vm.runInContext('mediaStream = {}; captureTabId = 7', ctx);
  await vm.runInContext('pollWebuiStatus()', ctx);
  assert.equal(messages.at(-1).browserBridgePort, 9123);
  payload.runtime.browser_bridge_port = 9124;
  await vm.runInContext('pollWebuiStatus()', ctx);
  assert.equal(messages.at(-1).browserBridgePort, 9124);
  payload.runtime.browser_bridge_port = null;
  await vm.runInContext('pollWebuiStatus()', ctx);
  assert.equal(messages.at(-1).browserBridgePort, null);
  payload.runtime.browser_bridge_port = '8765';
  await vm.runInContext('pollWebuiStatus()', ctx);
  assert.equal(messages.at(-1).browserBridgePort, null);
  delete payload.runtime.browser_bridge_port;
  await vm.runInContext('pollWebuiStatus()', ctx);
  assert.equal(messages.at(-1).browserBridgePort, 8765);
  payload.runtime.state = 'idle';
  await vm.runInContext('pollWebuiStatus()', ctx);
  assert.equal(messages.at(-1).browserBridgePort, null);
  vm.runInContext('mediaStream = null', ctx);
  await vm.runInContext('stopCapture()', ctx);
  assert.equal(vm.runInContext('browserBridgePort', ctx), null);
});

test('capture state invalidates cached subtitles on port changes and restart', () => {
  const code = source('content-script.js');
  const start = code.indexOf('    function applyCaptureState(');
  const end = code.indexOf('\n    chrome.runtime.onMessage', start);
  const ctx = vm.createContext({});
  vm.runInContext(`let isCapturing=false, backendConnected=false, browserBridgePort=null, bridgeRevision=0, latestSubtitlePayload=null, lastSubtitleSeq=-1, webuiAvailable=false, runtimeState='unavailable', hidden=0;
    function setPageOverlayVisible() { hidden++; }
    ${code.slice(start, end)}`, ctx);
  vm.runInContext("applyCaptureState({active:true, backendConnected:true, browserBridgePort:9123}); latestSubtitlePayload={translation:'old'}; lastSubtitleSeq=3; applyCaptureState({active:true, backendConnected:true, browserBridgePort:null})", ctx);
  assert.equal(vm.runInContext('latestSubtitlePayload', ctx), null);
  assert.equal(vm.runInContext('lastSubtitleSeq', ctx), -1);
  assert.equal(vm.runInContext('hidden', ctx), 2);
  vm.runInContext("applyCaptureState({active:true, backendConnected:true, browserBridgePort:9124}); latestSubtitlePayload={translation:'new'}; applyCaptureState({active:false}); applyCaptureState({active:true, backendConnected:true, browserBridgePort:9124})", ctx);
  assert.equal(vm.runInContext('latestSubtitlePayload', ctx), null);
});

test('service worker relays port-only changes and resets on stop', async () => {
  let listener;
  const sent = [];
  const event = () => ({ addListener() {} });
  const ctx = vm.createContext({ chrome: {
    runtime: { onMessage: { addListener: fn => { listener = fn; } }, onInstalled: event(), onStartup: event(), sendMessage: async () => ({ ok: true }) },
    storage: { session: { get: async () => ({ captureTabId: 7 }), remove: async () => {}, set: async () => {} } },
    tabCapture: { getCapturedTabs: async () => [{ tabId: 7, status: 'active' }], onStatusChanged: event() },
    tabs: { sendMessage: async (_id, m) => sent.push(m), onActivated: event(), onUpdated: event(), onRemoved: event() },
    action: { setIcon: async () => {}, setBadgeText: async () => {}, setTitle: async () => {} },
  }, URL, console });
  vm.runInContext(source('service-worker.js'), ctx);
  await vm.runInContext('stateReady', ctx);
  const state = { type: 'SERVICE_STATE', tabId: 7, webuiAvailable: true, backendConnected: true, runtimeState: 'running', browserBridgePort: 9123, heartbeat: true };
  listener(state, {}, () => {}); await tick(); await tick();
  listener({ ...state, browserBridgePort: 9124 }, {}, () => {}); await tick(); await tick();
  assert.equal(sent.at(-1).browserBridgePort, 9124);
  let response;
  listener({ type: 'GET_CAPTURE_STATE' }, { tab: { id: 7 } }, r => { response = r; }); await tick();
  assert.equal(response.browserBridgePort, 9124);
  await vm.runInContext('stopCapture()', ctx);
  assert.equal(sent.at(-1).browserBridgePort, null);
});

test('subtitle fetch ignores responses and JSON from a previous bridge', async () => {
  const code = source('content-script.js');
  // Run the production functions with minimal DOM-independent collaborators.
  const getFunction = name => {
    const start = code.indexOf(`    async function ${name}(`);
    const end = code.indexOf('\n    async function ', start + 1);
    return code.slice(start, end);
  };
  let resolveFetch, resolveJson;
  const rendered = [];
  const ctx = vm.createContext({
    fetch: () => new Promise(resolve => { resolveFetch = resolve; }),
    Date, document: { hidden: false }, rendered,
  });
  vm.runInContext(`let isCapturing=true, backendConnected=true, browserBridgePort=9123, bridgeRevision=0, lastMode='', latestSubtitlePayload=null, lastSubtitleSeq=-1;
    function renderPageOverlay(p) { rendered.push(p.translation); }
    function setPageOverlayVisible() {} function attachOverlayToPlayer() {}
    ${getFunction('pullSubtitles')}`, ctx);
  let pending = vm.runInContext('pullSubtitles()', ctx);
  vm.runInContext('browserBridgePort=9124; bridgeRevision++', ctx);
  resolveFetch({ ok: true, json: async () => ({ mode: 'browser', translation: 'old' }) });
  await pending;
  assert.deepEqual(rendered, []);
  pending = vm.runInContext('pullSubtitles()', ctx);
  resolveFetch({ ok: true, json: () => new Promise(resolve => { resolveJson = resolve; }) });
  await tick();
  vm.runInContext('browserBridgePort=null; bridgeRevision++', ctx);
  resolveJson({ mode: 'browser', translation: 'stale' });
  await pending;
  assert.deepEqual(rendered, []);
});
