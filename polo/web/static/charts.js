// Charts on the Analytics page (Chart.js, vendored). The numbers arrive as
// JSON in <script type="application/json" id="chart-data">. Each chart also
// gets a plain table of the same numbers under it.
(function () {
  "use strict";
  var source = document.getElementById("chart-data");
  if (!source || !window.Chart) return;
  var data = JSON.parse(source.textContent);
  var charts = [];

  function css(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function table(id, columns, rows) {
    var host = document.querySelector('[data-table-for="' + id + '"]');
    if (!host || host.firstChild) return;
    var t = document.createElement("table");
    t.className = "data";
    var head = t.createTHead().insertRow();
    columns.forEach(function (c) { var th = document.createElement("th"); th.textContent = c; head.appendChild(th); });
    var body = t.createTBody();
    rows.forEach(function (r) {
      var tr = body.insertRow();
      r.forEach(function (v) { tr.insertCell().textContent = v === null || v === undefined ? "-" : v; });
    });
    host.appendChild(t);
  }

  // One bar chart. series: [{label, values, color}] ; opts: {stacked, unit, lastIsPartial, decimals}
  function bars(id, labels, series, opts) {
    var canvas = document.getElementById(id);
    if (!canvas) return;
    opts = opts || {};
    var surface = css("--surface");
    var datasets = series.map(function (s) {
      var colors = s.color;
      if (opts.lastIsPartial && series.length === 1) {
        // Today is unfinished: draw it lighter so it is not read as a drop.
        colors = labels.map(function (_, i) { return i === labels.length - 1 ? css("--accent-faint") : s.color; });
      }
      return {
        label: s.label, data: s.values, backgroundColor: colors,
        borderRadius: opts.stacked ? 2 : { topLeft: 4, topRight: 4 }, borderSkipped: opts.stacked ? false : "bottom",
        borderColor: surface, borderWidth: opts.stacked ? 1 : 0,
        maxBarThickness: 24, categoryPercentage: 0.82, barPercentage: 0.9
      };
    });
    var unit = opts.unit || "";
    charts.push(new Chart(canvas, {
      type: "bar",
      data: { labels: labels, datasets: datasets },
      options: {
        responsive: true, maintainAspectRatio: false, animation: false,
        interaction: { mode: "index", intersect: false },
        scales: {
          x: { stacked: !!opts.stacked, grid: { display: false }, border: { color: css("--line-strong") },
               ticks: { color: css("--ink-2"), maxRotation: 0, autoSkip: true, autoSkipPadding: 10 } },
          y: { stacked: !!opts.stacked, beginAtZero: true, border: { display: false },
               grid: { color: css("--line") },
               ticks: { color: css("--ink-2"), precision: opts.decimals ? undefined : 0, maxTicksLimit: 5 },
               title: opts.axis ? { display: true, text: opts.axis, color: css("--ink-2") } : undefined }
        },
        plugins: {
          legend: {
            display: series.length > 1, position: "bottom", align: "start",
            labels: { color: css("--ink"), boxWidth: 12, boxHeight: 12, useBorderRadius: true, borderRadius: 3 }
          },
          tooltip: {
            callbacks: {
              label: function (ctx) {
                var v = ctx.parsed.y;
                if (v === null || v === undefined) return ctx.dataset.label + ": no data";
                var text = opts.decimals ? v.toFixed(opts.decimals) : v;
                return ctx.dataset.label + ": " + text + unit;
              }
            }
          }
        }
      }
    }));
    table(id, [opts.first || ""].concat(series.map(function (s) { return s.label + (unit ? " (" + unit.trim() + ")" : ""); })),
      labels.map(function (label, i) {
        return [label].concat(series.map(function (s) {
          var v = s.values[i];
          return v === null || v === undefined ? null : (opts.decimals ? v.toFixed(opts.decimals) : v);
        }));
      }));
  }

  function render() {
    charts.forEach(function (c) { c.destroy(); });
    charts = [];
    Chart.defaults.font.family = css("--font") || "system-ui, sans-serif";
    Chart.defaults.font.size = 12;
    var blue = css("--accent"), orange = css("--series-2"), grey = css("--neutral-mark");
    var d = data.daily;
    if (d.by_cat) {
      // Several cats: the two per-day charts are split by cat, each cat in
      // its own colour (--cat-N, the same on every page; slot 0 is neutral).
      var split = function (key) {
        return d.by_cat.map(function (c) {
          return { label: c.name, values: c[key], color: c.slot ? css("--cat-" + c.slot) : grey };
        });
      };
      bars("chart-daily-count", d.labels, split("count"), { stacked: true, first: "Day" });
      bars("chart-daily-minutes", d.labels, split("minutes"),
        { stacked: true, unit: " min", decimals: 1, first: "Day" });
    } else {
      bars("chart-daily-count", d.labels, [{ label: "Drinks", values: d.count, color: blue }],
        { lastIsPartial: true, first: "Day" });
      bars("chart-daily-minutes", d.labels, [{ label: "Drinking time", values: d.minutes, color: blue }],
        { lastIsPartial: true, unit: " min", decimals: 1, first: "Day" });
    }
    bars("chart-hours", data.hours.labels, [{ label: "Drinks", values: data.hours.count, color: blue }],
      { first: "Hour starting" });
    bars("chart-durations", data.durations.labels, [{ label: "Drinks", values: data.durations.count, color: blue }],
      { first: "Length" });
    bars("chart-gaps", d.labels, [{ label: "Longest gap", values: d.gap_hours, color: blue }],
      { unit: " h", decimals: 1, first: "Day" });
    bars("chart-visits", d.labels, [
      { label: "Drank", values: d.drank, color: blue },
      { label: "Left without drinking", values: d.no_drink, color: orange }
    ], { stacked: true, first: "Day" });
    var c = data.confidence;
    bars("chart-confidence", c.labels, [
      { label: "You agreed", values: c.agreed, color: blue },
      { label: "You corrected it", values: c.corrected, color: orange },
      { label: "Not checked", values: c.unchecked, color: grey }
    ], { stacked: true, first: "Confidence" });
  }

  render();
  // Colours come from the stylesheet, so redraw when the system theme flips.
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", render);
})();
