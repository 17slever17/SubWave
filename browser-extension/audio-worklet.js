const MAX_IN_FLIGHT_FRAMES = 6;

class PCMChunkProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const configuredMs = Number(options.processorOptions?.chunkMs || 40);
    this.chunkSamples = Math.max(
      128,
      Math.round(sampleRate * configuredMs / 1000),
    );
    this.buffer = new Float32Array(this.chunkSamples);
    this.offset = 0;
    this.bufferCursor = null;
    this.pendingFrames = 0;
    this.droppedFrames = 0;
    this.discontinuityPending = false;
    this.clockAnchor = this.validateClockAnchor(
      options.processorOptions?.initialClockAnchor,
    );
    this.port.onmessage = event => {
      const message = event.data;
      if (message?.type === 'ack') {
        this.pendingFrames = Math.max(0, this.pendingFrames - 1);
      } else if (message?.type === 'clock_anchor') {
        const anchor = this.validateClockAnchor(message);
        if (anchor) {
          this.clockAnchor = anchor;
          if (message.discontinuity) {
            if (this.offset > 0) {
              this.offset = 0;
              this.bufferCursor = null;
              this.droppedFrames += 1;
            }
            this.discontinuityPending = true;
          }
          if (Number.isSafeInteger(message.request_id)) {
            this.port.postMessage({
              type: 'clock_anchor_ack',
              request_id: message.request_id,
            });
          }
        }
      }
    };
  }

  validateClockAnchor(anchor) {
    if (!Number.isSafeInteger(anchor?.sample_cursor)
        || anchor.sample_cursor < 0
        || !Number.isSafeInteger(anchor?.epoch_time_us)
        || anchor.epoch_time_us <= 0) {
      return null;
    }
    return {
      sample_cursor: anchor.sample_cursor,
      epoch_time_us: anchor.epoch_time_us,
    };
  }

  process(inputs) {
    const channels = inputs[0];
    if (!channels?.length) {
      if (this.offset > 0) {
        this.droppedFrames += 1;
        this.discontinuityPending = true;
      }
      this.offset = 0;
      this.bufferCursor = null;
      return true;
    }

    const frames = channels[0].length;
    for (let index = 0; index < frames; index += 1) {
      if (this.offset === 0) {
        this.bufferCursor = currentFrame + index;
      }
      let mono = 0;
      for (const channel of channels) {
        mono += channel[index] || 0;
      }
      this.buffer[this.offset] = mono / channels.length;
      this.offset += 1;
      if (this.offset !== this.buffer.length) {
        continue;
      }

      const startCursor = this.bufferCursor;
      const endCursor = startCursor + this.buffer.length;
      const anchor = this.clockAnchor;
      const captureEndUs = anchor
        ? anchor.epoch_time_us + Math.round(
          (endCursor - anchor.sample_cursor) * 1_000_000 / sampleRate,
        )
        : 0;
      if (anchor && Number.isSafeInteger(captureEndUs)
          && captureEndUs > 0
          && this.pendingFrames < MAX_IN_FLIGHT_FRAMES) {
        const payload = this.buffer;
        this.port.postMessage(
          {
            type: 'pcm',
            sample_cursor: startCursor,
            capture_end_epoch_us: captureEndUs,
            discontinuity: this.discontinuityPending,
            dropped_frames_before: this.droppedFrames,
            samples: payload.buffer,
          },
          [payload.buffer],
        );
        this.pendingFrames += 1;
        this.droppedFrames = 0;
        this.discontinuityPending = false;
      } else {
        this.droppedFrames += 1;
        this.discontinuityPending = true;
      }
      this.buffer = new Float32Array(this.chunkSamples);
      this.offset = 0;
      this.bufferCursor = null;
    }
    return true;
  }
}

registerProcessor('pcm-chunk-processor', PCMChunkProcessor);
