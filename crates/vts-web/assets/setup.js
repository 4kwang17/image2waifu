// Setup's language model form. The model fields complete from what there
// is to choose: for a model run here, GGUF models on Hugging Face whose
// names match what is typed; for a server, the models of the server whose
// address is typed, asked again when the address or the key changes.
(() => {
  const form = document.querySelector("[data-llm]");
  if (!form) {
    return;
  }
  const post = async (path, fields) => {
    try {
      const answer = await fetch(path, { method: "POST", body: new URLSearchParams(fields) });
      return await answer.json();
    } catch {
      // The app was stopped: the field stays a plain one.
      return {};
    }
  };
  const option = (value, label) => {
    const made = document.createElement("option");
    made.value = value;
    if (label) {
      made.label = label;
    }
    return made;
  };
  const pick = (name, note) => {
    const line = document.createElement("span");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "pick";
    button.textContent = name;
    line.append(button, note ? ` ${note}` : "");
    return line;
  };
  // Pressing a listed name takes it.
  form.addEventListener("click", (event) => {
    const pressed = event.target.closest("button.pick");
    const field = pressed && document.getElementById(pressed.closest(".picks").dataset.fills);
    if (field) {
      field.value = pressed.textContent;
      field.dispatchEvent(new Event("change", { bubbles: true }));
      field.focus();
    }
  });
  const later = (work, wait) => {
    let waiting = 0;
    return () => {
      clearTimeout(waiting);
      waiting = setTimeout(work, wait);
    };
  };

  // A model from Hugging Face.
  const repo = form.elements.local_model;
  const repos = form.querySelector("#hf-models");
  const found = form.querySelector("[data-hf]");
  const suggested = [...found.children];
  let search = 0;
  const lookUp = async () => {
    const typed = repo.value.trim();
    const turn = ++search;
    // A path, or a name taken whole from the list: nothing to look up.
    if (typed.length < 2 || typed.startsWith("/") || typed.startsWith("~") || /\.gguf$/i.test(typed)) {
      found.replaceChildren(...suggested);
      return;
    }
    const answer = await post("/setup/hf-models", { q: typed.split(":")[0] });
    if (turn !== search) {
      return;
    }
    const models = answer.models || [];
    if (!models.length) {
      found.replaceChildren(...suggested);
      return;
    }
    repos.replaceChildren(...models.map((model) => option(model.id, model.reads ? "reads pictures" : "")));
    found.replaceChildren(...models.map((model) => pick(model.id, model.reads ? "reads pictures" : "")));
  };
  repo.addEventListener("input", later(lookUp, 400));

  // A server's models.
  const address = form.elements.base_url;
  const model = form.elements.model;
  const key = form.elements.api_key;
  const options = form.querySelector("#llm-models");
  const picks = form.querySelector("[data-models]");
  let asked = address.value.trim();
  let latest = 0;
  // A model the app filled in, which another server's models may replace.
  let filled = model.value === "";
  const ask = async () => {
    const url = address.value.trim();
    asked = url;
    const turn = ++latest;
    if (!/^https?:\/\/./.test(url)) {
      options.replaceChildren();
      picks.replaceChildren();
      return;
    }
    const answer = await post("/setup/models", { base_url: url, api_key: key.value.trim() });
    if (turn !== latest) {
      return;
    }
    const models = answer.models || [];
    options.replaceChildren(...models.map((name) => option(name)));
    picks.replaceChildren(...models.map((name) => pick(name)));
    if (!models.length) {
      picks.textContent = answer.error
        ? `No models from this address: ${answer.error}.`
        : "No models from this address yet.";
    }
    if (models.length && (filled || model.value === "") && !models.includes(model.value)) {
      model.value = answer.suggested || models[0];
      filled = true;
    }
  };
  address.addEventListener("input", later(ask, 500));
  address.addEventListener("change", () => {
    if (address.value.trim() !== asked) {
      ask();
    }
  });
  key.addEventListener("change", ask);
  model.addEventListener("input", () => {
    filled = false;
  });
})();
