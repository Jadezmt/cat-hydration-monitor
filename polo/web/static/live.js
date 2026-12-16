// Live updates on every page. Owned by the live feature.
//
// Opens one Server-Sent Events stream (/live/stream) and does two things with it:
//
//  - shows the banner at the top of the page while the camera is recording
//    something at the bowl ("Polo is drinking now · 12 s", with a small
//    picture that refreshes);
//  - fires a DOM event named "polo:changed" on document.body whenever the
//    server says that what the pages show has changed (a new verdict, label,
//    alert or event), so a page can refresh the part that matters instead of
//    polling. event.detail.what lists what changed. HTMX can listen with
//    hx-trigger="polo:changed from:body".
//    ("polo:shadow" is the same for the model trial page alone.)
//
// The stream is closed while the tab is hidden and reopened when it shows
// again, so background tabs cost the Pi nothing and do not use up the
// browser's few connections to it.
(function () {
  "use strict";

  var box = document.querySelector("[data-live]");
  if (!box || !window.EventSource) return;

  var url = box.getAttribute("data-stream");
  var textEl = box.querySelector("[data-live-text]");
  var timeEl = box.querySelector("[data-live-time]");
  var subEl = box.querySelector("[data-live-sub]");
  var picEl = box.querySelector("[data-live-pic]");

  var PICTURE_MS = 2000;      // how often the small picture is fetched again
  var RETRY_MIN_MS = 5000;    // first wait after the server refused the stream
  var RETRY_MAX_MS = 300000;
  var STALE_MS = 8000;        // a banner not confirmed for this long is taken down

  var source = null;
  var lastId = "";            // the newest mark the server sent, for reconnecting
  var retryMs = RETRY_MIN_MS;
  var retryTimer = null;
  var staleTimer = null;
  var clockTimer = null;
  var picTimer = null;
  var picLoading = false;
  var state = null;           // the last "live" message while something is at the bowl
  var skew = 0;               // the server's clock minus this device's, in seconds

  function fire(name, detail) {
    document.body.dispatchEvent(new CustomEvent(name, { bubbles: true, detail: detail || {} }));
  }

  // --- the banner -------------------------------------------------------------

  function seconds(total) {
    total = Math.max(0, Math.round(total));
    if (total < 60) return total + " s";
    var s = total % 60;
    return Math.floor(total / 60) + " min" + (s ? " " + s + " s" : "");
  }

  function drawClock() {
    if (!state) return;
    var isCat = state.label === "drinking" || state.label === "sniffing";
    var since = isCat && state.since_ts ? state.since_ts : state.started_ts;
    timeEl.textContent = since ? " · " + seconds(Date.now() / 1000 + skew - since) : "";
  }

  function loadPicture() {
    if (!state || !state.frame || picLoading || document.visibilityState !== "visible") return;
    var next = new Image();
    picLoading = true;
    next.onload = function () {
      picLoading = false;
      if (!state) return;
      next.alt = "The bowl right now";
      next.width = 640;
      next.height = 480;
      picEl.replaceChild(next, picEl.firstElementChild);
      picEl.hidden = false;
    };
    next.onerror = function () { picLoading = false; };  // the event has just closed
    next.src = state.frame + "?t=" + Date.now();
  }

  function hide() {
    state = null;
    box.hidden = true;
    picEl.hidden = true;
    clearInterval(clockTimer);
    clearInterval(picTimer);
    clockTimer = picTimer = null;
  }

  function show(message) {
    clearTimeout(staleTimer);
    // An empty scene (a light switched on) is recorded too; it is not news.
    if (message.state !== "active" || message.label === "no_cat") { hide(); return; }
    var fresh = !state;
    state = message;
    skew = message.now - Date.now() / 1000;
    // The name when there is one cat. With several, nobody knows which one it
    // is until the event has closed and been judged.
    var who = message.who || "A cat";
    var sub = message.camera || "";
    if (message.label === "drinking") {
      textEl.textContent = who + " is drinking now";
    } else if (message.label === "sniffing") {
      textEl.textContent = who + " is at the bowl";
    } else {
      textEl.textContent = "Something is moving at the bowl";
      if (message.label === null) sub += (sub ? " · " : "") + "the model has not said what yet";
    }
    subEl.textContent = sub;
    box.classList.toggle("is-drinking", message.label === "drinking");
    box.classList.toggle("is-cat", message.label === "sniffing");
    box.hidden = false;
    drawClock();
    if (!clockTimer) clockTimer = setInterval(drawClock, 1000);
    if (!picTimer) picTimer = setInterval(loadPicture, PICTURE_MS);
    if (fresh) loadPicture();
  }

  // --- the stream -------------------------------------------------------------

  function disconnect() {
    clearTimeout(retryTimer);
    if (source) { source.close(); source = null; }
  }

  function connect() {
    clearTimeout(retryTimer);
    if (source || document.visibilityState === "hidden") return;
    source = new EventSource(url + (lastId ? "?last=" + encodeURIComponent(lastId) : ""));
    // Whatever the banner says is unconfirmed until the stream speaks again.
    clearTimeout(staleTimer);
    staleTimer = setTimeout(hide, STALE_MS);

    source.addEventListener("live", function (event) {
      lastId = event.lastEventId || lastId;
      retryMs = RETRY_MIN_MS;
      show(JSON.parse(event.data));
    });
    source.addEventListener("changed", function (event) {
      lastId = event.lastEventId || lastId;
      fire("polo:changed", { what: JSON.parse(event.data).what || [] });
    });
    source.addEventListener("shadow", function () { fire("polo:shadow"); });
    source.onerror = function () {
      clearTimeout(staleTimer);
      staleTimer = setTimeout(hide, STALE_MS);
      // After a dropped connection the browser reconnects by itself. After an
      // error answer (signed out, too many streams) it gives up for good, so
      // try again here, less and less often.
      if (source && source.readyState === EventSource.CLOSED) {
        disconnect();
        retryTimer = setTimeout(connect, retryMs);
        retryMs = Math.min(retryMs * 2, RETRY_MAX_MS);
      }
    };
  }

  document.addEventListener("visibilitychange", function () {
    if (document.visibilityState === "hidden") disconnect(); else connect();
  });
  window.addEventListener("pagehide", disconnect);
  window.addEventListener("pageshow", connect);
  connect();
})();
