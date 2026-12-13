// Installed only in managed experiment bundles; standalone viewers stay unchanged.
(() => {
  const nav = document.getElementById("experiment-navigation");
  if (!nav) return;
  nav.hidden = false;
  const sync = () => {
    document.getElementById("experiments-tab").href = `../experiments.html${location.hash}`;
    document.getElementById("trajectory-tab").href = `index.html${location.hash}`;
  };
  sync();
  window.addEventListener("hashchange", sync);
  // The trajectory viewer uses replaceState, which does not dispatch hashchange.
  new MutationObserver(sync).observe(document.getElementById("case-id"), { childList: true });
})();
