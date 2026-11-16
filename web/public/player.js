// Plays the sentences of one request as they arrive.
// Each one starts on the sample where the one before it ends.
function livePlayer(context, changed = () => {}) {
  const LEAD = 0.05;
  const sources = new Set();
  let open = false;
  let muted = false;
  let refused = false;
  let queued = 0;
  let next = 0;

  function silence() {
    for (const source of sources) {
      source.onended = null;
      try { source.stop(); } catch (error) {}
    }
    sources.clear();
  }

  return {
    get playing() { return !muted && (open || sources.size > 0); },

    begin() {
      silence();
      open = true; muted = false; refused = false; queued = 0; next = 0;
      if (context.state !== "running") Promise.resolve(context.resume()).catch(() => { refused = true; });
      changed();
    },

    add(samples, rate) {
      if (muted || !samples.length) return;
      const buffer = context.createBuffer(1, samples.length, rate);
      buffer.getChannelData(0).set(samples);
      const source = context.createBufferSource();
      source.buffer = buffer;
      source.connect(context.destination);
      source.onended = () => { sources.delete(source); changed(); };
      const when = Math.max(next, context.currentTime + LEAD);
      source.start(when);
      next = when + samples.length / rate;
      sources.add(source);
      queued += 1;
    },

    end() {
      open = false;
      const played = muted || (queued > 0 && !(refused && context.state !== "running"));
      if (!played) silence();
      changed();
      return played;
    },

    stop() {
      muted = true; open = false;
      silence();
      changed();
    },
  };
}
