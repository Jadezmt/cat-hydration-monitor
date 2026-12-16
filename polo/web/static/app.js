// Small behaviours shared by every page. No framework; HTMX does the fetching.
(function () {
  "use strict";

  // Close the account menu when clicking elsewhere or pressing Escape.
  document.addEventListener("click", function (event) {
    document.querySelectorAll("details.user-menu[open]").forEach(function (menu) {
      if (!menu.contains(event.target)) menu.removeAttribute("open");
    });
  });
  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape") {
      document.querySelectorAll("details.user-menu[open]").forEach(function (menu) {
        menu.removeAttribute("open");
      });
    }
  });

  // Keep the home page current: refresh its body once a minute, at once when
  // the page comes back into view, and at once when the server reports new
  // data (the event "polo:changed" on <body>). A tab left open in the
  // background asks for nothing, so it costs the Pi nothing.
  var REFRESH_MS = 60 * 1000;
  var lastRefresh = Date.now();
  function refresh() {
    var el = document.querySelector("[data-refresh]");
    if (!el || document.visibilityState !== "visible" || !window.htmx) return;
    lastRefresh = Date.now();
    window.htmx.ajax("GET", el.getAttribute("data-refresh"), { target: el, swap: "outerHTML" });
  }
  setInterval(function () { if (Date.now() - lastRefresh >= REFRESH_MS - 500) refresh(); }, REFRESH_MS);
  document.addEventListener("visibilitychange", function () {
    if (document.visibilityState === "visible" && (changedWhileHidden || Date.now() - lastRefresh >= REFRESH_MS)) {
      changedWhileHidden = false;
      refresh();
    }
  });
  // Several reports in a row (a drink is a few events) become one request:
  // the first refreshes at once, the rest wait until CHANGED_MIN_MS have passed.
  var CHANGED_MIN_MS = 2000;
  var changedTimer = null;
  var changedWhileHidden = false;
  document.body.addEventListener("polo:changed", function () {
    if (!document.querySelector("[data-refresh]")) return;
    if (document.visibilityState !== "visible") { changedWhileHidden = true; return; }
    var wait = CHANGED_MIN_MS - (Date.now() - lastRefresh);
    if (wait <= 0) refresh();
    else if (!changedTimer) changedTimer = setTimeout(function () { changedTimer = null; refresh(); }, wait);
  });

  // A failed HTMX request (403 after the session expired, a 400, the Pi
  // being restarted) would otherwise fail silently.
  document.addEventListener("htmx:responseError", function (event) {
    var xhr = event.detail.xhr;
    if (xhr.status === 401) return; // the server sent HX-Redirect to the sign-in page
    window.alert(xhr.responseText && xhr.responseText.length < 200
      ? xhr.responseText : "That did not work. Reload the page and try again.");
  });
  document.addEventListener("htmx:sendError", function (event) {
    // The once-a-minute refresh of the home page may fail quietly.
    var target = event.detail.target || event.detail.elt;
    if (target && target.id === "home-live") return;
    window.alert("Could not reach Polo Water. Check that you are on the home network.");
  });
})();

// Forms that should not go through on a stray tap ask first.
document.addEventListener("submit", function (event) {
  var message = event.target.getAttribute && event.target.getAttribute("data-confirm");
  if (message && !window.confirm(message)) event.preventDefault();
});
