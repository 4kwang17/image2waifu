// The voice step's "Use a recording as the voice": the browser decodes the
// chosen file (whatever audio it plays) and sends it as plain samples at
// the voice model's rate, so the app needs to read no audio formats.
(() => {
  const form = document.querySelector("[data-own-voice]");
  if (!form || !window.AudioContext || !window.OfflineAudioContext) {
    return;
  }
  const RATE = 24000;
  const note = form.querySelector("[data-own-note]");
  const button = form.querySelector("button");

  const samples = async (file) => {
    const context = new AudioContext();
    let decoded;
    try {
      decoded = await context.decodeAudioData(await file.arrayBuffer());
    } finally {
      context.close();
    }
    // One channel at the model's rate: the browser mixes and resamples.
    const length = Math.max(1, Math.ceil(decoded.duration * RATE));
    const offline = new OfflineAudioContext(1, length, RATE);
    const source = offline.createBufferSource();
    source.buffer = decoded;
    source.connect(offline.destination);
    source.start();
    const rendered = (await offline.startRendering()).getChannelData(0);
    const pcm = new Int16Array(rendered.length);
    for (let i = 0; i < rendered.length; i += 1) {
      pcm[i] = Math.max(-32768, Math.min(32767, Math.round(rendered[i] * 32767)));
    }
    return pcm;
  };

  form.addEventListener("submit", async (event) => {
    const file = form.elements.clip.files[0];
    if (!file) {
      return;
    }
    event.preventDefault();
    button.disabled = true;
    note.textContent = "Reading the recording";
    let pcm;
    try {
      pcm = await samples(file);
    } catch {
      note.textContent = "The browser cannot read that file as audio. Use another recording.";
      button.disabled = false;
      return;
    }
    const fields = new FormData();
    fields.set("clip", new Blob([pcm.buffer], { type: "application/octet-stream" }), "clip.pcm");
    fields.set("pcm_rate", String(RATE));
    fields.set("text", form.elements.text.value);
    fields.set("language", form.elements.language.value);
    try {
      const answer = await fetch(form.action, { method: "POST", body: fields });
      location.assign(answer.url);
    } catch {
      note.textContent = "The app did not answer. Is it still running?";
      button.disabled = false;
    }
  });
})();
