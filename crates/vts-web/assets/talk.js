// Talking to a character. The server sends the voice 20 ms at a time with
// the mouth shape for each block; this page plays the blocks end to end
// and moves the puppet's mouth when each one sounds.
(() => {
  const root = document.querySelector("[data-talk]");
  if (!root) {
    return;
  }
  const base = root.dataset.talk;
  const name = root.dataset.name;
  const frame = root.querySelector("[data-player]");
  const log = root.querySelector("[data-log]");
  const stateLine = root.querySelector("[data-state]");
  const sayForm = root.querySelector("[data-say]");
  const input = sayForm.querySelector("input");
  const sendButton = sayForm.querySelector("button");
  const startButton = root.querySelector("[data-start]");
  const micButton = root.querySelector("[data-mic]");
  const stopButton = root.querySelector("[data-stop]");
  const language = root.querySelector("[data-language]");

  // How far ahead a block is scheduled when speech starts: room for the
  // blocks to arrive unevenly.
  const LEAD = 0.1;

  let audio = null;
  let events = null;
  let rate = 24000;
  let nextTime = 0;
  let expressions = [];
  let notes = [];
  const playing = new Set();
  const timers = new Set();
  const turns = new Map();

  const toPlayer = (message) => frame?.contentWindow?.postMessage(message, location.origin);

  window.addEventListener("message", (event) => {
    if (!frame || event.origin !== location.origin || event.source !== frame.contentWindow) {
      return;
    }
    if (event.data && event.data.vts === "ready") {
      expressions = event.data.expressions || [];
    }
  });

  const post = (path, body) =>
    fetch(base + path, { method: "POST", body }).then(async (answer) => {
      const data = await answer.json().catch(() => ({}));
      if (!answer.ok) {
        throw new Error(data.error || "The app did not answer.");
      }
      return data;
    });

  const say = (text) => {
    stateLine.textContent = text;
  };

  const at = (when, action) => {
    const wait = Math.max(0, (when - audio.currentTime) * 1000);
    const timer = setTimeout(() => {
      timers.delete(timer);
      action();
    }, wait);
    timers.add(timer);
  };

  // Drops what is scheduled but not heard yet.
  const hush = () => {
    for (const source of playing) {
      try {
        source.stop();
      } catch {
        // Already ended.
      }
    }
    playing.clear();
    for (const timer of timers) {
      clearTimeout(timer);
    }
    timers.clear();
    nextTime = 0;
    toPlayer({ vts: "mouth", open: null });
  };

  const onAudio = (event) => {
    const block = JSON.parse(event.data);
    let when = Math.max(audio.currentTime, nextTime);
    if (block.pcm) {
      const bytes = Uint8Array.from(atob(block.pcm), (c) => c.charCodeAt(0));
      const samples = new Int16Array(bytes.buffer);
      const buffer = audio.createBuffer(1, samples.length, rate);
      const channel = buffer.getChannelData(0);
      for (let i = 0; i < samples.length; i += 1) {
        channel[i] = samples[i] / 32768;
      }
      const source = audio.createBufferSource();
      source.buffer = buffer;
      source.connect(audio.destination);
      // End to end with the block before; after a silence, a fresh lead.
      when = nextTime > audio.currentTime ? nextTime : audio.currentTime + LEAD;
      source.start(when);
      nextTime = when + buffer.duration;
      playing.add(source);
      source.onended = () => playing.delete(source);
    }
    if ("mouth" in block) {
      const mouth = block.mouth;
      at(when, () =>
        toPlayer(mouth ? { vts: "mouth", open: mouth[0], form: mouth[1], width: mouth[2] } : { vts: "mouth", open: null }),
      );
    }
    if (block.expression) {
      const id = block.expression.find((candidate) => expressions.includes(candidate)) ?? null;
      at(when, () => toPlayer({ vts: "expression", id }));
    }
  };

  const row = (who, cls) => {
    const item = document.createElement("li");
    const speaker = document.createElement("span");
    speaker.className = "who";
    speaker.textContent = who;
    const line = document.createElement("p");
    line.className = `line ${cls}`;
    item.append(speaker, line);
    log.append(item);
    return line;
  };

  const describe = (state) => {
    if (state.error) {
      return state.error;
    }
    if (state.voice === "loading") {
      return `${name}'s voice is loading. You can already write.`;
    }
    if (state.phase === "thinking") {
      return `${name} is thinking.`;
    }
    if (state.phase === "speaking") {
      return `${name} is speaking.`;
    }
    if (state.voice === "failed") {
      return `The voice did not load (${state.voice_note}). Replies show as text.`;
    }
    return notes.length ? notes.join(" ") : `Write or speak to ${name}.`;
  };

  const onState = (event) => {
    const state = JSON.parse(event.data);
    if (state.turn != null && (state.user || state.subtitle || state.reply)) {
      let turn = turns.get(state.turn);
      if (!turn) {
        turn = { user: row("You", "me"), reply: row(name, "reply") };
        turns.set(state.turn, turn);
      }
      turn.user.textContent = state.user;
      // What has been heard so far; the whole reply once it is over.
      const heard = state.subtitle || "";
      turn.reply.textContent = heard || (state.phase === "thinking" ? "…" : "");
      turn.reply.classList.toggle("cut", Boolean(state.interrupted));
      log.scrollTop = log.scrollHeight;
    }
    say(describe(state));
    stopButton.disabled = state.phase === "listening";
    if (document.activeElement !== language && state.language) {
      language.value = state.language;
    }
  };

  const setRunning = (running) => {
    input.disabled = !running;
    sendButton.disabled = !running;
    micButton.disabled = !running;
    if (!running) {
      stopButton.disabled = true;
    }
    startButton.textContent = running ? "End the conversation" : "Start talking";
    startButton.classList.toggle("primary", !running);
  };

  const ended = (message) => {
    if (events) {
      events.close();
      events = null;
    }
    hush();
    setRunning(false);
    say(message);
  };

  const start = async () => {
    if (!audio) {
      try {
        audio = new AudioContext({ sampleRate: 24000 });
      } catch {
        audio = new AudioContext();
      }
    }
    await audio.resume();
    say("Starting.");
    events = new EventSource(base + "/events");
    events.addEventListener("hello", (event) => {
      const hello = JSON.parse(event.data);
      rate = hello.rate || 24000;
      notes = hello.notes || [];
      setRunning(true);
      input.focus();
    });
    events.addEventListener("audio", onAudio);
    events.addEventListener("state", onState);
    events.addEventListener("failed", (event) => ended(JSON.parse(event.data).message));
    events.addEventListener("bye", () => ended("The conversation ended. Press Start to talk again."));
    events.onerror = () => ended("The conversation was cut off. Press Start to talk again.");
  };

  startButton.addEventListener("click", () => {
    if (events) {
      post("/end").catch(() => {});
      ended("The conversation ended. Press Start to talk again.");
    } else {
      start().catch((error) => ended(String(error.message || error)));
    }
  });

  sayForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const text = input.value.trim();
    if (!text || !events) {
      return;
    }
    input.value = "";
    hush();
    post("/say", new URLSearchParams({ text })).catch((error) => say(error.message));
  });

  stopButton.addEventListener("click", () => {
    hush();
    post("/stop").catch((error) => say(error.message));
  });

  language.addEventListener("change", () => {
    if (events) {
      post("/language", new URLSearchParams({ language: language.value })).catch((error) => say(error.message));
    }
  });

  // Speaking: record while the button or the space bar is held.
  let mic = null;
  let recording = null;

  const openMic = async () => {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
    });
    const context = new AudioContext();
    await context.audioWorklet.addModule("/static/mic.js");
    const tap = new AudioWorkletNode(context, "mic-tap");
    context.createMediaStreamSource(stream).connect(tap);
    tap.port.onmessage = (event) => {
      if (recording) {
        recording.push(event.data);
      }
    };
    return { context, stream };
  };

  const hearStart = async () => {
    if (!events || recording || micButton.disabled) {
      return;
    }
    recording = [];
    micButton.classList.add("hearing");
    micButton.textContent = "Listening";
    hush();
    post("/stop").catch(() => {});
    try {
      if (!mic) {
        mic = await openMic();
      }
      await mic.context.resume();
    } catch (error) {
      recording = null;
      micButton.classList.remove("hearing");
      micButton.textContent = "Hold to speak";
      say(`The microphone could not be used: ${error.message || error}`);
    }
  };

  const hearEnd = async () => {
    if (!recording) {
      return;
    }
    const blocks = recording;
    recording = null;
    micButton.classList.remove("hearing");
    micButton.textContent = "Hold to speak";
    const length = blocks.reduce((sum, block) => sum + block.length, 0);
    if (!mic || length === 0) {
      return;
    }
    const pcm = new Int16Array(length);
    let offset = 0;
    for (const block of blocks) {
      for (let i = 0; i < block.length; i += 1) {
        pcm[offset + i] = Math.max(-1, Math.min(1, block[i])) * 32767;
      }
      offset += block.length;
    }
    say("Working out what you said.");
    try {
      const heard = await post(`/hear?rate=${Math.round(mic.context.sampleRate)}`, pcm.buffer);
      if (!heard.text) {
        say("Heard nothing. Hold the button while you speak.");
      }
    } catch (error) {
      say(error.message);
    }
  };

  micButton.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    hearStart();
  });
  for (const type of ["pointerup", "pointerleave", "pointercancel"]) {
    micButton.addEventListener(type, hearEnd);
  }
  const typing = () => ["INPUT", "TEXTAREA", "SELECT", "BUTTON"].includes(document.activeElement?.tagName || "");
  window.addEventListener("keydown", (event) => {
    if (event.code === "Space" && !event.repeat && !typing() && !micButton.hidden) {
      event.preventDefault();
      hearStart();
    }
  });
  window.addEventListener("keyup", (event) => {
    if (event.code === "Space" && recording) {
      event.preventDefault();
      hearEnd();
    }
  });

  window.addEventListener("pagehide", () => {
    if (events) {
      navigator.sendBeacon(base + "/end");
    }
  });
})();
