const WEBUI_PORT_START = 7860;
const WEBUI_PORT_ATTEMPTS = 40;
const WEBUI_DISCOVERY_INTERVAL_MS = 2400;
const CAPTURE_TAKEN_OVER_CLOSE_CODE = 4001;
const PCM_FRAME_HEADER_BYTES = 32;
const MAX_SOCKET_BUFFERED_AUDIO_MS = 250;
const MAX_SOCKET_BUFFERED_BYTES = 64 * 1024;
const AUDIO_READY_TIMEOUT_MS = 5000;

let mediaStream = null;
let audioContext = null;
let workletNode = null;
let audioSocket = null;
let reconnectTimer = null;
let audioReadyTimer = null;
let reconnectDelayMs = 1000;
let captureTabId = null;
let captureSessionStartedAt = 0;
let captureSessionId = '';
let captureClockAnchor = null;
let socketDroppedFrames = 0;
let lastSocketBacklogWarningAt = 0;
let clockAnchorPending = false;
let clockAnchorRequestId = 0;
let audioContextWasSuspended = false;
let webuiPollTimer = null;
let webuiAvailable = false;
let backendConnected = false;
let runtimeState = 'unavailable';
let lastPublishedState = '';
let webuiFailureCount = 0;
let webuiPollCount = 0;
let webuiPort = null;
let webuiPollInFlight = false;
let webuiLastDiscoveryAt = 0;
let browserBridgePort = null;
let browserAudioPort = null;
let webuiGeneration = 0;

async function fetchWebuiStatus(port, timeoutMs = 500) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(
      `http://127.0.0.1:${port}/api/status?client=extension`,
      {
        cache: 'no-store',
        signal: controller.signal,
      },
    );
    if (!response.ok) {
      return null;
    }
    const payload = await response.json();
    return payload?.service === 'realtime-translator' ? payload : null;
  } catch (_) {
    return null;
  } finally {
    clearTimeout(timeout);
  }
}

async function discoverWebuiStatus(generation) {
  let cachedPayload = null;
  if (Number.isInteger(webuiPort)) {
    cachedPayload = await fetchWebuiStatus(webuiPort);
    if (generation !== webuiGeneration) return null;
    if (cachedPayload && webuiStatusPriority(cachedPayload) === 3) {
      return cachedPayload;
    }
    if (!cachedPayload && webuiFailureCount === 0
        && (runtimeState === 'running' || runtimeState === 'paused')) return null;
    if (!cachedPayload) webuiPort = null;
  }

  const now = Date.now();
  if (now - webuiLastDiscoveryAt < WEBUI_DISCOVERY_INTERVAL_MS) {
    return cachedPayload;
  }
  webuiLastDiscoveryAt = now;

  const candidates = Array.from(
    { length: WEBUI_PORT_ATTEMPTS },
    (_, index) => WEBUI_PORT_START + index,
  );
  const results = await Promise.all(
    candidates.map(port => fetchWebuiStatus(port)),
  );
  if (generation !== webuiGeneration) return null;
  let index = -1;
  let priority = cachedPayload ? webuiStatusPriority(cachedPayload) : -1;
  for (let i = 0; i < results.length; i += 1) {
    if (results[i] && webuiStatusPriority(results[i]) > priority) {
      index = i;
      priority = webuiStatusPriority(results[i]);
    }
  }
  if (index < 0) {
    return cachedPayload;
  }
  webuiPort = candidates[index];
  return results[index];
}

function webuiStatusPriority(payload) {
  const runtime = payload?.runtime;
  const state = runtime?.state;
  if (state === 'running' || state === 'paused') {
    const validPort = port => Number.isInteger(port) && port >= 1 && port <= 65535;
    if (validPort(runtime.browser_audio_port)
        || (state === 'running' && !Object.hasOwn(runtime, 'browser_audio_port'))) return 3;
    return 2;
  }
  if (state === 'starting' || state === 'downloading') return 2;
  return state === 'stopping' ? 0 : 1;
}

function publishServiceState(force = false) {
  if (!Number.isInteger(captureTabId)) {
    return;
  }
  const signature = JSON.stringify({
    tabId: captureTabId,
    webuiAvailable,
    backendConnected,
    runtimeState,
    browserBridgePort,
  });
  if (!force && signature === lastPublishedState) {
    return;
  }
  lastPublishedState = signature;
  chrome.runtime.sendMessage({
    type: 'SERVICE_STATE',
    tabId: captureTabId,
    webuiAvailable,
    backendConnected,
    runtimeState,
    browserBridgePort,
    heartbeat: force,
  }).catch(() => {});
}

async function pollWebuiStatus() {
  if (!mediaStream || webuiPollInFlight) {
    return;
  }
  webuiPollInFlight = true;
  const generation = webuiGeneration;
  try {
    const payload = await discoverWebuiStatus(generation);
    if (generation !== webuiGeneration) return;
    if (!payload) {
      throw new Error('Realtime Translator WebUI is unavailable');
    }
    webuiFailureCount = 0;
    webuiAvailable = true;
    runtimeState = String(payload?.runtime?.state || 'idle');
    const port = payload?.runtime?.browser_bridge_port;
    browserBridgePort = Number.isInteger(port) && port >= 1 && port <= 65535
      ? port
      : (payload?.runtime && !Object.hasOwn(payload.runtime, 'browser_bridge_port')
        && runtimeState === 'running' ? 8765 : null);
    const audioPort = payload?.runtime?.browser_audio_port;
    setBrowserAudioPort(Number.isInteger(audioPort) && audioPort >= 1 && audioPort <= 65535
      ? audioPort
      : (payload?.runtime && !Object.hasOwn(payload.runtime, 'browser_audio_port')
        && runtimeState === 'running' ? 8766 : null));
  } catch (_) {
    if (generation !== webuiGeneration) return;
    browserBridgePort = null;
    webuiFailureCount += 1;
    if (webuiFailureCount >= 2 || !backendConnected
        || !audioSocket || audioSocket.readyState !== WebSocket.OPEN) {
      setBrowserAudioPort(null);
    }
    if (!webuiAvailable || webuiFailureCount >= 2) {
      webuiAvailable = false;
      runtimeState = 'unavailable';
    }
  } finally {
    if (generation !== webuiGeneration) return;
    webuiPollInFlight = false;
    webuiPollCount += 1;
    publishServiceState(webuiPollCount % 4 === 0);
  }
}

function startWebuiPolling() {
  clearInterval(webuiPollTimer);
  pollWebuiStatus().catch(() => {});
  webuiPollTimer = setInterval(() => {
    pollWebuiStatus().catch(() => {});
  }, 1200);
}

function sendStreamMetadata() {
  if (!backendConnected || audioSocket?.readyState !== WebSocket.OPEN || !audioContext
      || !captureClockAnchor || !captureSessionId) {
    return;
  }
  audioSocket.send(JSON.stringify({
    type: 'stream_start',
    protocol_version: 2,
    format: 'f32le',
    sample_rate: audioContext.sampleRate,
    channels: 1,
    session_id: captureSessionId,
    clock: 'unix-epoch-us',
    clock_anchor: captureClockAnchor,
  }));
}

function setBrowserAudioPort(port) {
  if (port === browserAudioPort) return;
  browserAudioPort = port;
  clearTimeout(reconnectTimer);
  clearTimeout(audioReadyTimer);
  audioReadyTimer = null;
  reconnectTimer = null;
  const previousSocket = audioSocket;
  audioSocket = null;
  backendConnected = false;
  previousSocket?.close(1000, 'Audio port changed');
  if (port !== null) connectAudioSocket();
}

function connectAudioSocket() {
  if (!mediaStream || browserAudioPort === null || reconnectTimer
      || audioSocket?.readyState === WebSocket.OPEN
      || audioSocket?.readyState === WebSocket.CONNECTING) {
    return;
  }
  clearTimeout(reconnectTimer);
  const socketUrl = `ws://127.0.0.1:${browserAudioPort}/audio?session_started_at=${captureSessionStartedAt}`;
  const socket = new WebSocket(socketUrl);
  audioSocket = socket;
  socket.binaryType = 'arraybuffer';
  audioReadyTimer = setTimeout(() => {
    if (audioSocket === socket && !backendConnected) {
      socket.close(1000, 'Audio ready timeout');
    }
  }, AUDIO_READY_TIMEOUT_MS);
  socket.onmessage = event => {
    if (audioSocket !== socket || !mediaStream || backendConnected
        || socket.readyState !== WebSocket.OPEN) {
      return;
    }
    let message;
    try {
      message = JSON.parse(event.data);
    } catch (_) {
      return;
    }
    if (message?.type !== 'ready' || message.protocol_version !== 2
        || message.format !== 'f32le') return;
    clearTimeout(audioReadyTimer);
    audioReadyTimer = null;
    reconnectDelayMs = 1000;
    backendConnected = true;
    sendStreamMetadata();
    publishServiceState();
  };
  socket.onclose = event => {
    if (audioSocket !== socket) {
      return;
    }
    audioSocket = null;
    clearTimeout(audioReadyTimer);
    audioReadyTimer = null;
    backendConnected = false;
    publishServiceState();
    if (event.code === CAPTURE_TAKEN_OVER_CLOSE_CODE) {
      stopCapture(true).catch(() => {});
      return;
    }
    if (mediaStream && browserAudioPort !== null) {
      reconnectTimer = setTimeout(() => {
        reconnectTimer = null;
        connectAudioSocket();
      }, reconnectDelayMs);
      reconnectDelayMs = Math.min(10000, reconnectDelayMs * 2);
    }
  };
  socket.onerror = () => {
    if (audioSocket === socket) socket.close();
  };
}

function serializePCMFrame(message, droppedFramesBefore = 0) {
  const samplesBuffer = message?.samples;
  const sampleCursor = message?.sample_cursor;
  const captureEndUs = message?.capture_end_epoch_us;
  if (!(samplesBuffer instanceof ArrayBuffer)
      || samplesBuffer.byteLength === 0
      || samplesBuffer.byteLength % Float32Array.BYTES_PER_ELEMENT !== 0
      || !Number.isSafeInteger(sampleCursor)
      || sampleCursor < 0
      || !Number.isSafeInteger(captureEndUs)
      || captureEndUs <= 0) {
    throw new TypeError('Invalid worklet PCM metadata');
  }
  const sampleCount = samplesBuffer.byteLength / Float32Array.BYTES_PER_ELEMENT;
  const droppedFrames = Math.min(
    1_000_000,
    Math.max(0, Number(message.dropped_frames_before) || 0) + droppedFramesBefore,
  );
  const frame = new ArrayBuffer(PCM_FRAME_HEADER_BYTES + samplesBuffer.byteLength);
  const header = new DataView(frame);
  header.setUint8(0, 0x50);
  header.setUint8(1, 0x43);
  header.setUint8(2, 0x4d);
  header.setUint8(3, 0x32);
  header.setBigUint64(4, BigInt(sampleCursor), true);
  header.setUint32(12, sampleCount, true);
  header.setBigUint64(16, BigInt(captureEndUs), true);
  header.setUint8(
    24,
    (message.discontinuity || droppedFrames > 0) ? 1 : 0,
  );
  header.setUint32(28, droppedFrames, true);
  new Uint8Array(frame, PCM_FRAME_HEADER_BYTES).set(
    new Uint8Array(samplesBuffer),
  );
  return frame;
}

function sendPCM(message) {
  const workletDrops = Math.max(
    0,
    Number(message?.dropped_frames_before) || 0,
  );
  if (clockAnchorPending || !backendConnected || audioSocket?.readyState !== WebSocket.OPEN) {
    socketDroppedFrames += workletDrops + 1;
    return false;
  }
  let frame;
  try {
    frame = serializePCMFrame(message, socketDroppedFrames);
  } catch (error) {
    socketDroppedFrames += workletDrops + 1;
    console.warn('Dropping invalid worklet PCM frame:', error);
    return false;
  }
  const sampleRate = audioContext?.sampleRate || 48000;
  const maxBufferedBytes = Math.min(
    MAX_SOCKET_BUFFERED_BYTES,
    Math.ceil(
      sampleRate * Float32Array.BYTES_PER_ELEMENT
        * MAX_SOCKET_BUFFERED_AUDIO_MS / 1000,
    ) + 4096,
  );
  if ((audioSocket.bufferedAmount || 0) + frame.byteLength > maxBufferedBytes) {
    socketDroppedFrames += workletDrops + 1;
    const now = Date.now();
    if (now - lastSocketBacklogWarningAt > 2000) {
      console.warn(
        `Dropping PCM while WebSocket backlog is bounded at ${maxBufferedBytes} bytes`,
      );
      lastSocketBacklogWarningAt = now;
    }
    return false;
  }
  try {
    audioSocket.send(frame);
    socketDroppedFrames = 0;
    return true;
  } catch (error) {
    socketDroppedFrames += workletDrops + 1;
    console.warn('Dropping PCM after WebSocket send failure:', error);
    return false;
  }
}

async function stopCapture(notify = false) {
  webuiGeneration += 1;
  browserBridgePort = null;
  browserAudioPort = null;
  clearTimeout(reconnectTimer);
  clearTimeout(audioReadyTimer);
  audioReadyTimer = null;
  clearInterval(webuiPollTimer);
  reconnectTimer = null;
  webuiPollTimer = null;
  reconnectDelayMs = 1000;
  const stoppedTabId = captureTabId;
  const stoppedNode = workletNode;
  workletNode = null;
  captureSessionId = '';
  captureClockAnchor = null;
  clockAnchorPending = false;
  clockAnchorRequestId = 0;
  audioContextWasSuspended = false;
  const stoppedStream = mediaStream;
  mediaStream = null;
  const stoppedContext = audioContext;
  audioContext = null;
  const stoppedSocket = audioSocket;
  audioSocket = null;
  if (stoppedNode) {
    stoppedNode.port.onmessage = null;
    stoppedNode.port.close?.();
    stoppedNode.disconnect();
  }
  for (const track of stoppedStream?.getTracks() || []) {
    track.stop();
  }
  stoppedSocket?.close(1000, 'Capture stopped');
  if (stoppedContext) {
    await stoppedContext.close();
  }
  captureTabId = null;
  captureSessionStartedAt = 0;
  socketDroppedFrames = 0;
  webuiAvailable = false;
  webuiFailureCount = 0;
  webuiPollCount = 0;
  webuiPort = null;
  webuiPollInFlight = false;
  webuiLastDiscoveryAt = 0;
  backendConnected = false;
  runtimeState = 'unavailable';
  lastPublishedState = '';
  if (notify && stoppedTabId !== null) {
    chrome.runtime.sendMessage({
      type: 'CAPTURE_STOPPED',
      tabId: stoppedTabId,
    }).catch(() => {});
  }
}

function bindWorkletPort(node, sessionId) {
  node.port.onmessage = event => {
    if (workletNode !== node || captureSessionId !== sessionId) {
      return;
    }
    if (event.data?.type === 'clock_anchor_ack') {
      if (event.data.request_id === clockAnchorRequestId) {
        sendStreamMetadata();
        clockAnchorPending = false;
      }
    } else if (event.data?.type === 'pcm') {
      try {
        sendPCM(event.data);
      } finally {
        node.port.postMessage({ type: 'ack' });
      }
    }
  };
}

async function startCapture(streamId, tabId) {
  await stopCapture(false);
  captureTabId = tabId;
  captureSessionStartedAt = Date.now();
  captureSessionId = crypto.randomUUID();
  socketDroppedFrames = 0;
  clockAnchorPending = false;
  clockAnchorRequestId = 0;
  audioContextWasSuspended = false;
  publishServiceState(true);
  mediaStream = await navigator.mediaDevices.getUserMedia({
    audio: {
      mandatory: {
        chromeMediaSource: 'tab',
        chromeMediaSourceId: streamId,
      },
    },
    video: false,
  });
  mediaStream.getAudioTracks()[0]?.addEventListener('ended', () => {
    stopCapture(true).catch(() => {});
  }, { once: true });

  audioContext = new AudioContext({
    sampleRate: 48000,
    latencyHint: 'interactive',
  });
  await audioContext.audioWorklet.addModule('audio-worklet.js');
  const source = audioContext.createMediaStreamSource(mediaStream);

  // tabCapture suppresses normal tab playback, so route it back to speakers.
  source.connect(audioContext.destination);
  await audioContext.resume();
  captureClockAnchor = {
    sample_cursor: Math.round(audioContext.currentTime * audioContext.sampleRate),
    epoch_time_us: Math.round(
      (performance.timeOrigin + performance.now()) * 1000,
    ),
  };

  const node = new AudioWorkletNode(
    audioContext,
    'pcm-chunk-processor',
    {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [1],
      processorOptions: {
        chunkMs: 40,
        initialClockAnchor: captureClockAnchor,
      },
    },
  );
  workletNode = node;
  const activeSessionId = captureSessionId;
  const silentOutput = audioContext.createGain();
  silentOutput.gain.value = 0;
  bindWorkletPort(node, activeSessionId);
  source.connect(node);
  node.connect(silentOutput);
  silentOutput.connect(audioContext.destination);
  const activeContext = audioContext;
  audioContext.addEventListener('statechange', () => {
    if (audioContext !== activeContext || workletNode !== node
        || captureSessionId !== activeSessionId) {
      return;
    }
    if (activeContext.state === 'suspended') {
      audioContextWasSuspended = true;
      clockAnchorPending = true;
      return;
    }
    if (activeContext.state !== 'running' || !audioContextWasSuspended) {
      return;
    }
    audioContextWasSuspended = false;
    captureClockAnchor = {
      sample_cursor: Math.round(
        activeContext.currentTime * activeContext.sampleRate,
      ),
      epoch_time_us: Math.round(
        (performance.timeOrigin + performance.now()) * 1000,
      ),
    };
    node.port.postMessage({
      type: 'clock_anchor',
      ...captureClockAnchor,
      discontinuity: true,
      request_id: ++clockAnchorRequestId,
    });
  });
  startWebuiPolling();
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message?.target !== 'offscreen') {
    return false;
  }
  if (message.type === 'START_CAPTURE') {
    startCapture(message.streamId, message.tabId)
      .then(() => sendResponse({ ok: true }))
      .catch(error => {
        stopCapture(true).catch(() => {});
        sendResponse({
          ok: false,
          error: String(error?.message || error),
        });
      });
    return true;
  }
  if (message.type === 'STOP_CAPTURE') {
    stopCapture(false)
      .then(() => sendResponse({ ok: true }))
      .catch(error => sendResponse({
        ok: false,
        error: String(error?.message || error),
      }));
    return true;
  }
  return false;
});
