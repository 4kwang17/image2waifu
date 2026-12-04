// Setup's language model form: the model field completes from the models
// of the server whose address is typed, asked again when the address or
// the key changes.
(() => {
  const form = document.querySelector("[data-llm]");
  if (!form) {
    return;
  }
  const address = form.elements.base_url;
  const model = form.elements.model;
  const key = form.elements.api_key;
  const options = form.querySelector("#llm-models");
  const picks = form.querySelector("[data-models]");
  let asked = address.value.trim();
  let latest = 0;
  // A model the app filled in, which another server's models may replace.
  let filled = model.value === "";

  const show = (models, note) => {
    options.replaceChildren(
      ...models.map((name) => {
        const option = document.createElement("option");
        option.value = name;
        return option;
      }),
    );
    picks.replaceChildren(
      ...models.map((name) => {
        const pick = document.createElement("button");
        pick.type = "button";
        pick.className = "pick";
        pick.textContent = name;
        return pick;
      }),
    );
    if (note) {
      picks.textContent = note;
    }
  };

  const ask = async () => {
    const url = address.value.trim();
    asked = url;
    const turn = ++latest;
    if (!/^https?:\/\/./.test(url)) {
      show([], "");
      return;
    }
    const body = new URLSearchParams({ base_url: url, api_key: key.value.trim() });
    let found = { models: [] };
    try {
      const answer = await fetch("/setup/models", { method: "POST", body });
      found = await answer.json();
    } catch {
      // The app was stopped: the field stays a plain one.
    }
    if (turn !== latest) {
      return;
    }
    const models = found.models || [];
    const why = found.error ? `No models from this address: ${found.error}.` : "No models from this address yet.";
    show(models, models.length ? "" : why);
    if (models.length && (filled || model.value === "") && !models.includes(model.value)) {
      model.value = found.suggested || models[0];
      filled = true;
    }
  };

  let waiting = 0;
  const soon = () => {
    clearTimeout(waiting);
    waiting = setTimeout(ask, 500);
  };
  address.addEventListener("input", soon);
  address.addEventListener("change", () => {
    if (address.value.trim() !== asked) {
      clearTimeout(waiting);
      ask();
    }
  });
  key.addEventListener("change", ask);
  model.addEventListener("input", () => {
    filled = false;
  });
  picks.addEventListener("click", (event) => {
    const pick = event.target.closest("button.pick");
    if (pick) {
      model.value = pick.textContent;
      filled = false;
      model.focus();
    }
  });
})();
