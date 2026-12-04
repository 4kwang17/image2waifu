// Shared by every page: a pressed button is not pressed twice, and a page
// that shows a job running follows it and shows the result when it ends.
(() => {
  document.addEventListener("submit", (event) => {
    const button = event.submitter;
    if (button) {
      // After the browser has read the button's own name and value, and
      // after the page's own handlers: a form the page sends itself stays
      // on the page, and its button is pressed again.
      setTimeout(() => {
        if (!event.defaultPrevented) {
          button.disabled = true;
        }
      }, 0);
    }
  });

  const bench = document.querySelector("[data-character]");
  if (!bench || bench.dataset.running !== "true") {
    return;
  }
  const seen = Number(bench.dataset.jobs);
  const line = document.querySelector("[data-job-line]");
  const time = document.querySelector("[data-job-time]");
  const clock = (seconds) => {
    const total = Math.max(0, Math.floor(seconds));
    return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, "0")}`;
  };
  const follow = async () => {
    try {
      const answer = await fetch("/job", { cache: "no-store" });
      const job = await answer.json();
      if (job.finished > seen || !job.running) {
        location.replace(location.pathname);
        return;
      }
      if (line && job.running.line && line.textContent !== job.running.line) {
        line.textContent = job.running.line;
      }
      if (time) {
        time.textContent = clock(job.running.seconds);
      }
    } catch {
      // The app was stopped, or is busy: ask again.
    }
    setTimeout(follow, 800);
  };
  setTimeout(follow, 500);
})();
