const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { createRequire } = require('node:module');
const { JSDOM } = createRequire(path.join(__dirname, '../frontend/package.json'))('jsdom');

const root = path.join(__dirname, '..', 'browser-extension');
const script = fs.readFileSync(path.join(root, 'content-script.js'), 'utf8');
const manifest = JSON.parse(fs.readFileSync(path.join(root, 'manifest.json'), 'utf8'));
const tick = () => new Promise(resolve => setTimeout(resolve, 10));

function page(host, html, pathname = '/room') {
    const dom = new JSDOM(`<!doctype html><html><head><link rel="icon" href="/icon.ico"></head><body>${html}</body></html>`, {
        url: `https://${host}${pathname}`, runScripts: 'outside-only', pretendToBeVisual: true,
    });
    const { window } = dom;
    const messages = [];
    let listener;
    window.chrome = { runtime: {
        sendMessage: async message => { messages.push(message.type); return { ok: true, active: false }; },
        onMessage: { addListener: fn => { listener = fn; } },
    } };
    window.fetch = async () => ({ ok: true, json: async () => ({ mode: 'browser', translation: 'hello', sequence: 1 }) });
    window.setInterval = () => 0;
    vm.runInContext(script, dom.getInternalVMContext());
    window.document.dispatchEvent(new window.Event('DOMContentLoaded'));
    return { dom, window, messages, state: message => listener(message) };
}

test('Bilibili player mounts, follows replacement and fullscreen, and toggles capture', async () => {
    const p = page('live.bilibili.com', '<div id="player-ctnr"><div class="player-section"><div id="live-player-ctnr"><div id="live-player" class="live-player-mounter"></div></div></div></div>');
    const d = p.window.document;
    await tick();
    let player = d.querySelector('#live-player');
    assert.equal(d.querySelector('#rt-browser-overlay-host').parentElement, player);
    assert.equal(d.querySelector('#audio-redirect-indicator').parentElement, player);
    assert.equal(d.querySelector('#audio-redirect-indicator').style.inset, '12px 12px auto auto');
    assert.equal(d.querySelector('#audio-redirect-indicator').style.color, 'rgb(143, 143, 143)');
    d.querySelector('#audio-redirect-indicator').click();
    await tick();
    assert.ok(p.messages.includes('TOGGLE_CAPTURE'));
    p.state({ type: 'CAPTURE_STATE', active: true, webuiAvailable: true, backendConnected: true, runtimeState: 'running' });
    assert.equal(d.querySelector('#audio-redirect-indicator').dataset.realtimeState, 'translating');
    assert.equal(d.querySelector('#audio-redirect-indicator').style.color, 'rgb(70, 200, 120)');
    p.state({ type: 'CAPTURE_STATE', active: true, webuiAvailable: false });
    assert.equal(d.querySelector('#audio-redirect-indicator').dataset.realtimeState, 'webui-offline');
    assert.equal(d.querySelector('#audio-redirect-indicator').style.color, 'rgb(240, 100, 67)');
    p.state({ type: 'CAPTURE_STATE', active: true, webuiAvailable: true, backendConnected: false });
    assert.equal(d.querySelector('#audio-redirect-indicator').dataset.realtimeState, 'translator-idle');
    assert.equal(d.querySelector('#audio-redirect-indicator').style.color, 'rgb(62, 166, 255)');
    Object.defineProperty(d, 'fullscreenElement', { configurable: true, value: player });
    d.dispatchEvent(new p.window.Event('fullscreenchange'));
    p.window.dispatchEvent(new p.window.Event('resize'));
    assert.equal(d.querySelector('#rt-browser-overlay-host').parentElement, player);
    player.remove();
    await tick();
    assert.equal(d.querySelector('#audio-redirect-indicator').parentElement.id, 'live-player-ctnr');
    player = d.createElement('div'); player.id = 'live-player'; player.className = 'live-player-mounter';
    const wrapper = d.createElement('div'); wrapper.appendChild(player);
    d.querySelector('#live-player-ctnr').appendChild(wrapper);
    await tick();
    assert.equal(d.querySelector('#rt-browser-overlay-host').parentElement, player);
    assert.equal(d.querySelector('#audio-redirect-indicator').parentElement, player);
    assert.equal(d.querySelectorAll('#rt-browser-overlay-host').length, 1);
    assert.equal(d.querySelectorAll('#audio-redirect-indicator').length, 1);
    assert.equal(d.querySelector('link[rel=icon]').getAttribute('href'), '/icon.ico');
});

test('late player and existing site mounts', async () => {
    const p = page('live.bilibili.com', '');
    await tick();
    assert.equal(p.window.document.querySelector('#audio-redirect-indicator'), null);
    p.window.document.body.innerHTML = '<div id="player-ctnr"><div class="player-section"><div id="live-player-ctnr"><div id="live-player" class="live-player-mounter"></div></div></div></div>';
    await tick();
    assert.ok(p.window.document.querySelector('#live-player > #audio-redirect-indicator'));
    for (const [host, html, selector] of [
        ['www.youtube.com', '<div id="masthead-container"><div id="container"><div id="buttons"></div></div></div><div id="movie_player"></div>', '#movie_player'],
        ['www.twitch.tv', '<div class="top-nav__menu"></div><div class="video-ref"></div>', '.video-ref'],
    ]) {
        const q = page(host, html); await tick();
        assert.equal(q.window.document.querySelector('#rt-browser-overlay-host').parentElement, q.window.document.querySelector(selector));
        assert.ok(q.window.document.querySelector('#audio-redirect-indicator'));
    }
});

test('VOD mounts late, follows player replacement and fullscreen, and leaves other paths', async () => {
    const p = page('www.bilibili.com', '<div id="playerWrap"></div>', '/video/BV1P4CuzZED6');
    const d = p.window.document;
    await tick();
    assert.equal(d.querySelector('#audio-redirect-indicator'), null);
    d.querySelector('#playerWrap').innerHTML = '<div id="bilibili-player"><div class="bpx-docker bpx-docker-major"></div></div>';
    await tick();
    const root = d.querySelector('#bilibili-player');
    assert.equal(d.querySelector('#audio-redirect-indicator').parentElement, root);
    const docker = root.querySelector('.bpx-docker');
    docker.insertAdjacentHTML('beforeend', '<div class="bpx-player-container"><div class="bpx-player-primary-area"><div class="bpx-player-video-area"><div class="bpx-player-video-perch"><div class="bpx-player-video-wrap"><video></video></div></div></div></div></div>');
    await tick();
    let player = d.querySelector('.bpx-player-container');
    assert.equal(d.querySelector('#rt-browser-overlay-host').parentElement, player);
    assert.equal(d.querySelector('#audio-redirect-indicator').parentElement, player);
    const screen = d.querySelector('.bpx-player-primary-area');
    Object.defineProperty(d, 'fullscreenElement', { configurable: true, value: screen });
    d.dispatchEvent(new p.window.Event('fullscreenchange'));
    assert.equal(d.querySelector('#audio-redirect-indicator').parentElement, screen);
    assert.equal(d.querySelector('#rt-browser-overlay-host').parentElement, screen);
    Object.defineProperty(d, 'fullscreenElement', { configurable: true, value: null });
    player.remove();
    root.insertAdjacentHTML('beforeend', '<div class="bpx-player-container"></div>');
    await tick();
    player = d.querySelector('.bpx-player-container');
    assert.equal(d.querySelector('#audio-redirect-indicator').parentElement, player);
    assert.equal(d.querySelector('#rt-browser-overlay-host').parentElement, player);
    d.querySelector('#playerWrap').remove();
    await tick();
    assert.equal(d.querySelector('#audio-redirect-indicator'), null);
    assert.equal(d.querySelector('#rt-browser-overlay-host'), null);
    p.window.history.pushState({}, '', '/bangumi/play/ss1');
    d.body.insertAdjacentHTML('beforeend', '<div id="playerWrap"><div id="bilibili-player"><div class="bpx-player-container"></div></div></div>');
    d.body.appendChild(d.createElement('span'));
    await tick();
    assert.equal(d.querySelector('#audio-redirect-indicator'), null);
    assert.equal(d.querySelector('#rt-browser-overlay-host'), null);
});

test('manifest and worker restrict Bilibili VOD to the video path', () => {
    const live = 'https://live.bilibili.com/*';
    assert.deepEqual(manifest.host_permissions.filter(x => x.includes('bilibili.com')), [live, 'https://www.bilibili.com/*']);
    assert.deepEqual(manifest.content_scripts[0].matches.filter(x => x.includes('bilibili.com')), [live, 'https://www.bilibili.com/video/*']);
    assert.ok(manifest.permissions.includes('tabCapture'));
    const worker = fs.readFileSync(path.join(root, 'service-worker.js'), 'utf8');
    const prefix = worker.slice(0, worker.indexOf('const UI_STATES'));
    const check = worker.slice(worker.indexOf('function isSupportedTab'), worker.indexOf('function currentUiState'));
    const supported = vm.runInNewContext(`${prefix}\n${check}\nisSupportedTab`, { URL });
    for (const host of ['live.bilibili.com', 'www.youtube.com', 'www.twitch.tv']) assert.equal(supported({ url: `https://${host}/` }), true);
    for (const host of ['www.bilibili.com', 'bilibili.com', 'live.bilibili.com.evil.example']) assert.equal(supported({ url: `https://${host}/` }), false);
    for (const url of ['https://www.bilibili.com/video/BV1', 'https://www.bilibili.com/video/']) assert.equal(supported({ url }), true);
    for (const url of ['http://www.bilibili.com/video/BV1', 'https://www.bilibili.com/bangumi/play/1', 'https://www.bilibili.com/video', 'https://www.bilibili.com.evil.example/video/BV1']) assert.equal(supported({ url }), false);
});
