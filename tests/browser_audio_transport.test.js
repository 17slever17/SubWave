const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const root = path.resolve(__dirname, '..');
const workletSource = fs.readFileSync(
  path.join(root, 'browser-extension', 'audio-worklet.js'),
  'utf8',
);
const offscreenSource = fs.readFileSync(
  path.join(root, 'browser-extension', 'offscreen.js'),
  'utf8',
);

function makeWorklet() {
  let Processor;
  const context = {
    currentFrame: 0,
    sampleRate: 48000,
    AudioWorkletProcessor: class {
      constructor() {
        this.port = {
          messages: [],
          onmessage: null,
          postMessage(message) {
            this.messages.push(message);
          },
        };
      }
    },
    registerProcessor(_name, implementation) {
      Processor = implementation;
    },
  };
  vm.createContext(context);
  vm.runInContext(workletSource, context, { filename: 'audio-worklet.js' });
  return { context, Processor };
}

function renderSamples(processor, context, count, sample = 0.25) {
  assert.equal(count % 128, 0);
  for (let offset = 0; offset < count; offset += 128) {
    const block = new Float32Array(128).fill(sample);
    processor.process([[block]]);
    context.currentFrame += 128;
  }
}

function makeOffscreen() {
  const sockets = [];
  class FakeWebSocket {
    static OPEN = 1;
    static CONNECTING = 0;

    constructor(url) {
      this.url = url;
      this.readyState = FakeWebSocket.CONNECTING;
      this.bufferedAmount = 0;
      sockets.push(this);
    }

    close(code = 1000, reason = '') {
      this.readyState = 3;
      this.onclose?.({ code, reason });
    }
  }
  const context = {
    chrome: { runtime: { onMessage: { addListener() {} } } },
    WebSocket: FakeWebSocket,
    console: { warn() {} },
    crypto: { randomUUID: () => 'test-session' },
    performance: { timeOrigin: 1_800_000_000_000, now: () => 0 },
    Date,
    setTimeout,
    clearTimeout,
    setInterval,
    clearInterval,
    AbortController,
    fetch: async () => ({ ok: true, json: async () => ({}) }),
  };
  vm.createContext(context);
  vm.runInContext(
    `${offscreenSource}\n\n` +
      `globalThis.transportTest = {\n` +
      `  sendPCM, sendStreamMetadata, serializePCMFrame, bindWorkletPort, stopCapture,\n` +
      `  connectAudioSocket, setBrowserAudioPort,\n` +
      `  setSocket(value) { audioSocket = value; backendConnected = Boolean(value); },\n` +
      `  getSocket() { return audioSocket; },\n` +
      `  setMediaStream(value) { mediaStream = value; },\n` +
      `  setAudioContext(value) { audioContext = value; },\n` +
      `  setSession(id, anchor) { captureSessionId = id; captureClockAnchor = anchor; },\n` +
      `  setWorkletNode(value) { workletNode = value; },\n` +
      `  setAnchorPending(value) { clockAnchorPending = value; },\n` +
      `  makeMessage(cursor, epochUs) { return {\n` +
      `    sample_cursor: cursor, capture_end_epoch_us: epochUs,\n` +
      `    discontinuity: false, dropped_frames_before: 0,\n` +
      `    samples: new Float32Array(1920).fill(0.25).buffer,\n` +
      `  }; },\n` +
      `};`,
    context,
    { filename: 'offscreen.js' },
  );
  return { ...context.transportTest, sockets };
}

test('worklet timestamp stays capture-relative when dispatch is delayed', () => {
  const { context, Processor } = makeWorklet();
  const anchorUs = 1_800_000_000_000_000;
  const processor = new Processor({
    processorOptions: {
      chunkMs: 40,
      initialClockAnchor: { sample_cursor: 96000, epoch_time_us: anchorUs },
    },
  });

  context.currentFrame = 96000;
  renderSamples(processor, context, 1920, 0.625);
  const captured = processor.port.messages[0];
  assert.equal(captured.sample_cursor, 96000);
  assert.equal(captured.capture_end_epoch_us, anchorUs + 40000);

  const delayedOffscreenDispatchAt = anchorUs + 5_000_000;
  assert.ok(delayedOffscreenDispatchAt - captured.capture_end_epoch_us > 4_900_000);
  assert.equal(captured.capture_end_epoch_us, anchorUs + 40000);
  assert.ok(Math.abs(new Float32Array(captured.samples)[0] - 0.625) < 0.0001);
});

test('worklet caps in-flight frames and reports skipped sample cursors', () => {
  const { context, Processor } = makeWorklet();
  const processor = new Processor({
    processorOptions: {
      chunkMs: 40,
      initialClockAnchor: { sample_cursor: 0, epoch_time_us: 1_800_000_000_000_000 },
    },
  });

  for (let index = 0; index < 7; index += 1) {
    renderSamples(processor, context, 1920);
  }
  assert.equal(processor.port.messages.length, 6);

  processor.port.onmessage({ data: { type: 'ack' } });
  renderSamples(processor, context, 1920);
  const resumed = processor.port.messages[6];
  assert.equal(resumed.sample_cursor, 7 * 1920);
  assert.equal(resumed.dropped_frames_before, 1);
  assert.equal(resumed.discontinuity, true);
});

test('worklet adopts a resumed clock anchor before acknowledging it', () => {
  const { context, Processor } = makeWorklet();
  const initialEpochUs = 1_800_000_000_000_000;
  const processor = new Processor({
    processorOptions: {
      chunkMs: 40,
      initialClockAnchor: { sample_cursor: 0, epoch_time_us: initialEpochUs },
    },
  });
  renderSamples(processor, context, 1920);

  const resumedEpochUs = initialEpochUs + 5_000_000;
  processor.port.onmessage({
    data: {
      type: 'clock_anchor',
      sample_cursor: 1920,
      epoch_time_us: resumedEpochUs,
      discontinuity: true,
      request_id: 7,
    },
  });
  renderSamples(processor, context, 1920);

  assert.equal(processor.port.messages[1].type, 'clock_anchor_ack');
  assert.equal(processor.port.messages[1].request_id, 7);
  assert.equal(processor.port.messages[2].capture_end_epoch_us, resumedEpochUs + 40000);
  assert.equal(processor.port.messages[2].discontinuity, true);
});

test('discontinuous resume drops partial old PCM and preserves outstanding ACK count', () => {
  const { context, Processor } = makeWorklet();
  const initialEpochUs = 1_800_000_000_000_000;
  const processor = new Processor({
    processorOptions: {
      chunkMs: 40,
      initialClockAnchor: { sample_cursor: 0, epoch_time_us: initialEpochUs },
    },
  });
  renderSamples(processor, context, 1920, 0.25);
  assert.equal(processor.pendingFrames, 1);

  renderSamples(processor, context, 896, 0.5);
  assert.equal(processor.offset, 896);
  const resumedCursor = context.currentFrame;
  const resumedEpochUs = initialEpochUs + 5_000_000;
  processor.port.onmessage({
    data: {
      type: 'clock_anchor',
      sample_cursor: resumedCursor,
      epoch_time_us: resumedEpochUs,
      discontinuity: true,
      request_id: 8,
    },
  });

  assert.equal(processor.offset, 0);
  assert.equal(processor.bufferCursor, null);
  assert.equal(processor.pendingFrames, 1);
  renderSamples(processor, context, 1920, -0.75);

  assert.equal(processor.port.messages[1].type, 'clock_anchor_ack');
  const resumedFrame = processor.port.messages[2];
  assert.equal(resumedFrame.sample_cursor, resumedCursor);
  assert.equal(resumedFrame.capture_end_epoch_us, resumedEpochUs + 40000);
  assert.equal(resumedFrame.discontinuity, true);
  assert.equal(resumedFrame.dropped_frames_before, 1);
  assert.ok(
    Array.from(new Float32Array(resumedFrame.samples))
      .every(sample => Math.abs(sample + 0.75) < 0.0001),
  );
  assert.equal(processor.pendingFrames, 2);

  processor.port.onmessage({ data: { type: 'ack' } });
  assert.equal(processor.pendingFrames, 1);
});

test('offscreen bounds bufferedAmount and marks the next frame after a drop', () => {
  const transport = makeOffscreen();
  const sent = [];
  const socket = {
    readyState: 1,
    bufferedAmount: 52000,
    send(frame) { sent.push(frame); },
  };
  transport.setSocket(socket);
  transport.setAudioContext({ sampleRate: 48000 });

  assert.equal(transport.sendPCM(transport.makeMessage(0, 1_800_000_000_000_040)), false);
  assert.equal(sent.length, 0);

  socket.bufferedAmount = 0;
  assert.equal(
    transport.sendPCM(transport.makeMessage(1920, 1_800_000_000_040_000)),
    true,
  );
  const header = new DataView(sent[0]);
  assert.equal(header.getUint8(0), 0x50);
  assert.equal(header.getUint8(3), 0x32);
  assert.equal(header.getBigUint64(4, true), 1920n);
  assert.equal(header.getUint32(12, true), 1920);
  assert.equal(header.getUint8(24), 1);
  assert.equal(header.getUint32(28, true), 1);
});

test('offscreen drops frames until a resumed clock anchor is acknowledged', () => {
  const transport = makeOffscreen();
  const sent = [];
  transport.setSocket({ readyState: 1, bufferedAmount: 0, send(frame) { sent.push(frame); } });
  transport.setAudioContext({ sampleRate: 48000 });
  transport.setAnchorPending(true);

  assert.equal(transport.sendPCM(transport.makeMessage(0, 1_800_000_000_000_040)), false);
  transport.setAnchorPending(false);
  assert.equal(
    transport.sendPCM(transport.makeMessage(1920, 1_800_000_000_040_000)),
    true,
  );

  const header = new DataView(sent[0]);
  assert.equal(header.getUint8(24), 1);
  assert.equal(header.getUint32(28, true), 1);
});

test('offscreen announces the v2 capture clock and sample anchor', () => {
  const transport = makeOffscreen();
  const sent = [];
  transport.setSocket({ readyState: 1, send(message) { sent.push(message); } });
  transport.setAudioContext({ sampleRate: 48000 });
  transport.setSession('session-123', {
    sample_cursor: 12345,
    epoch_time_us: 1_800_000_000_000_000,
  });

  transport.sendStreamMetadata();

  const metadata = JSON.parse(sent[0]);
  assert.equal(metadata.protocol_version, 2);
  assert.equal(metadata.clock, 'unix-epoch-us');
  assert.equal(metadata.session_id, 'session-123');
  assert.deepEqual(metadata.clock_anchor, {
    sample_cursor: 12345,
    epoch_time_us: 1_800_000_000_000_000,
  });
});

test('queued old worklet PCM cannot cross stop and restart into the new session', async () => {
  const transport = makeOffscreen();
  const sent = [];
  const makeNode = () => ({
    disconnected: false,
    port: {
      onmessage: null,
      messages: [],
      closed: false,
      postMessage(message) { this.messages.push(message); },
      close() { this.closed = true; },
    },
    disconnect() { this.disconnected = true; },
  });
  const oldNode = makeNode();
  transport.setSession('old-session', {
    sample_cursor: 0,
    epoch_time_us: 1_800_000_000_000_000,
  });
  transport.setWorkletNode(oldNode);
  transport.bindWorkletPort(oldNode, 'old-session');
  const queuedOldHandler = oldNode.port.onmessage;
  transport.setAudioContext({ close: async () => {} });
  transport.setSocket({ close() {} });

  await transport.stopCapture();

  const newNode = makeNode();
  transport.setSession('new-session', {
    sample_cursor: 1920,
    epoch_time_us: 1_800_000_000_040_000,
  });
  transport.setWorkletNode(newNode);
  transport.setAudioContext({ sampleRate: 48000 });
  transport.setSocket({
    readyState: 1,
    bufferedAmount: 0,
    send(frame) { sent.push(frame); },
  });

  queuedOldHandler({
    data: {
      type: 'pcm',
      sample_cursor: 0,
      capture_end_epoch_us: 1_800_000_000_040_000,
      discontinuity: false,
      dropped_frames_before: 0,
      samples: new Float32Array(1920).fill(0.75).buffer,
    },
  });

  assert.equal(oldNode.port.onmessage, null);
  assert.equal(oldNode.port.closed, true);
  assert.equal(oldNode.disconnected, true);
  assert.equal(sent.length, 0);
  assert.equal(oldNode.port.messages.length, 0);
  assert.equal(newNode.port.messages.length, 0);
});

test('late old socket close cannot clear the restarted capture socket', async () => {
  const transport = makeOffscreen();
  const fakeStream = { getTracks: () => [] };
  transport.setMediaStream(fakeStream);
  transport.setBrowserAudioPort(8766);
  const oldSocket = transport.sockets[0];
  const queuedOldClose = oldSocket.onclose;

  await transport.stopCapture();

  transport.setMediaStream(fakeStream);
  transport.setBrowserAudioPort(8766);
  const newSocket = transport.getSocket();
  assert.notEqual(newSocket, oldSocket);

  queuedOldClose({ code: 1000, reason: 'late close event' });

  assert.equal(transport.getSocket(), newSocket);
  await transport.stopCapture();
});
