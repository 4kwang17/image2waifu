// The rig step: play the check poses and try the expressions in the
// player, which is a page of this app in a frame.
(() => {
  const frame = document.querySelector("[data-player]");
  const tryout = document.querySelector("[data-tryout]");
  if (!frame || !tryout) {
    return;
  }
  const list = tryout.querySelector("[data-expressions]");
  const check = tryout.querySelector("[data-check]");
  const send = (message) => frame.contentWindow?.postMessage(message, location.origin);
  let ready = false;
  let shown = null;

  const show = (id) => {
    shown = shown === id ? null : id;
    send({ vts: "expression", id: shown });
    for (const button of list.querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(button.dataset.id === shown));
    }
  };

  window.addEventListener("message", (event) => {
    if (event.origin !== location.origin || event.source !== frame.contentWindow) {
      return;
    }
    const message = event.data;
    if (!message || message.vts !== "ready") {
      return;
    }
    ready = true;
    shown = null;
    const buttons = (message.expressions || []).map((id) => {
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.id = id;
      button.textContent = String(id).replaceAll("_", " ");
      button.setAttribute("aria-pressed", "false");
      button.addEventListener("click", () => show(id));
      return button;
    });
    list.replaceChildren(...buttons);
    tryout.hidden = false;
  });

  check.addEventListener("click", () => {
    const on = check.getAttribute("aria-pressed") !== "true";
    check.setAttribute("aria-pressed", String(on));
    check.textContent = on ? "Stop the check poses" : "Play the check poses";
    send({ vts: "check", on });
  });

  // The model may have loaded before this script listened: ask again.
  setTimeout(() => {
    if (!ready) {
      send({ vts: "model", url: new URL(frame.src).searchParams.get("model") });
    }
  }, 5000);
})();
