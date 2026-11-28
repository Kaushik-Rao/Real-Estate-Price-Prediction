/* ==========================================================================
   Bengaluru Home Price Estimator — frontend
   Vanilla JavaScript, no build step, no dependencies. Talks to the FastAPI
   service served from the same origin.
   ========================================================================== */

(function () {
  "use strict";

  const API = {
    health: "/api/health",
    locations: "/api/locations",
    predict: "/api/predict",
    compare: "/api/compare",
    metrics: "/api/metrics",
  };

  const $ = (selector, scope) => (scope || document).querySelector(selector);
  const $$ = (selector, scope) =>
    Array.prototype.slice.call((scope || document).querySelectorAll(selector));

  const state = {
    bhk: 3,
    bath: 3,
    locations: [],
    lastConfig: null,
    metrics: null,
  };

  /* ------------------------------------------------------------------ */
  /* Formatting                                                         */
  /* ------------------------------------------------------------------ */

  const numberFormat = new Intl.NumberFormat("en-IN");

  function formatNumber(value) {
    if (value === null || value === undefined || Number.isNaN(value)) return "—";
    return numberFormat.format(Math.round(value));
  }

  function formatLakh(value) {
    if (value === null || value === undefined || Number.isNaN(value)) return "—";
    if (value >= 100) return "₹" + (value / 100).toFixed(2) + " Cr";
    return "₹" + value.toFixed(2) + " Lakh";
  }

  function formatRupees(value) {
    if (!Number.isFinite(value)) return "—";
    return "₹" + numberFormat.format(Math.round(value));
  }

  function formatScore(value) {
    if (!Number.isFinite(value)) return "—";
    return value.toFixed(3);
  }

  /* ------------------------------------------------------------------ */
  /* Networking                                                         */
  /* ------------------------------------------------------------------ */

  async function requestJSON(url, options) {
    const response = await fetch(url, options);
    let payload = null;
    try {
      payload = await response.json();
    } catch (err) {
      payload = null;
    }

    if (!response.ok) {
      const detail =
        (payload && (payload.detail || payload.message)) ||
        "The service returned an unexpected response.";
      const error = new Error(
        typeof detail === "string" ? detail : JSON.stringify(detail)
      );
      error.status = response.status;
      error.payload = payload;
      throw error;
    }
    return payload;
  }

  /* ------------------------------------------------------------------ */
  /* Chips (bedrooms / bathrooms)                                       */
  /* ------------------------------------------------------------------ */

  function buildChipSet(container, key, min, max) {
    container.innerHTML = "";
    for (let value = min; value <= max; value += 1) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "chip";
      chip.setAttribute("role", "radio");
      chip.setAttribute("aria-checked", String(state[key] === value));
      chip.dataset.value = String(value);
      chip.textContent = String(value);
      chip.addEventListener("click", function () {
        state[key] = value;
        $$(".chip", container).forEach(function (other) {
          other.setAttribute("aria-checked", String(other === chip));
        });
      });
      container.appendChild(chip);
    }
  }

  /* ------------------------------------------------------------------ */
  /* Charts (inline SVG, hand drawn)                                    */
  /* ------------------------------------------------------------------ */

  const SVG_NS = "http://www.w3.org/2000/svg";

  function svgEl(name, attrs) {
    const node = document.createElementNS(SVG_NS, name);
    Object.keys(attrs || {}).forEach(function (key) {
      node.setAttribute(key, String(attrs[key]));
    });
    return node;
  }

  function clearSvg(svg) {
    // Keep the <title>/<desc> nodes for screen readers.
    Array.prototype.slice.call(svg.childNodes).forEach(function (child) {
      if (child.nodeName !== "title" && child.nodeName !== "desc") {
        svg.removeChild(child);
      }
    });
  }

  function renderCompareChart(items) {
    const svg = $("#compare-chart");
    if (!svg) return;

    clearSvg(svg);
    if (!items || !items.length) {
      svg.setAttribute("hidden", "");
      return;
    }
    svg.removeAttribute("hidden");

    const rowHeight = 34;
    const labelWidth = 190;
    const valueWidth = 92;
    const padding = 8;
    const width = 760;
    const height = items.length * rowHeight + padding * 2;
    const plotWidth = width - labelWidth - valueWidth - padding * 2;

    const maxValue = Math.max.apply(
      null,
      items.map(function (item) {
        return item.estimated_price_lakh;
      })
    );

    svg.setAttribute("viewBox", "0 0 " + width + " " + height);
    svg.setAttribute("preserveAspectRatio", "xMinYMin meet");

    items.forEach(function (item, index) {
      const y = padding + index * rowHeight;
      const barHeight = 18;
      const barY = y + (rowHeight - barHeight) / 2 - 4;
      const barWidth = Math.max(
        2,
        (item.estimated_price_lakh / (maxValue || 1)) * plotWidth
      );

      const label = svgEl("text", {
        class: "bar-label",
        x: labelWidth - 12,
        y: barY + barHeight - 4,
        "text-anchor": "end",
      });
      label.textContent = item.location;
      svg.appendChild(label);

      const track = svgEl("rect", {
        class: "bar-track",
        x: labelWidth,
        y: barY,
        width: plotWidth,
        height: barHeight,
        rx: 4,
      });
      svg.appendChild(track);

      const bar = svgEl("rect", {
        class: "bar-rect" + (item.is_selected ? " is-selected" : ""),
        x: labelWidth,
        y: barY,
        width: barWidth,
        height: barHeight,
        rx: 4,
      });
      const title = svgEl("title", {});
      title.textContent =
        item.location +
        ": " +
        item.formatted_price +
        " (" +
        formatNumber(item.training_samples) +
        " listings in the training set)";
      bar.appendChild(title);
      svg.appendChild(bar);

      const value = svgEl("text", {
        class: "bar-value",
        x: labelWidth + plotWidth + 10,
        y: barY + barHeight - 4,
      });
      value.textContent = item.formatted_price;
      svg.appendChild(value);
    });
  }

  function renderImportanceChart(groups) {
    const svg = $("#importance-chart");
    if (!svg) return;

    clearSvg(svg);
    if (!groups || !groups.length) return;

    const rowHeight = 34;
    const labelWidth = 168;
    const padding = 8;
    const width = 520;
    const height = groups.length * rowHeight + padding * 2;
    const plotWidth = width - labelWidth - padding * 2;

    svg.setAttribute("viewBox", "0 0 " + width + " " + height);
    svg.setAttribute("preserveAspectRatio", "xMinYMin meet");

    groups.forEach(function (group, index) {
      const y = padding + index * rowHeight;
      const barHeight = 18;
      const barY = y + (rowHeight - barHeight) / 2 - 4;
      const barWidth = Math.max(2, group.importance * plotWidth);

      const label = svgEl("text", {
        class: "bar-label",
        x: labelWidth - 12,
        y: barY + barHeight - 4,
        "text-anchor": "end",
      });
      label.textContent = group.feature;
      svg.appendChild(label);

      const track = svgEl("rect", {
        class: "bar-track",
        x: labelWidth,
        y: barY,
        width: plotWidth,
        height: barHeight,
        rx: 4,
      });
      svg.appendChild(track);

      const bar = svgEl("rect", {
        class: "bar-rect",
        x: labelWidth,
        y: barY,
        width: barWidth,
        height: barHeight,
        rx: 4,
      });
      const title = svgEl("title", {});
      title.textContent =
        group.feature + " — relative weight " + group.importance.toFixed(3);
      bar.appendChild(title);
      svg.appendChild(bar);
    });
  }

  function renderBenchmarkTable(benchmark, winner) {
    const body = $("#bench-table tbody");
    if (!body || !benchmark) return;
    body.innerHTML = "";

    const rows = benchmark
      .filter(function (row) {
        return row.status === "ok";
      })
      .slice()
      .sort(function (a, b) {
        return b.cv_r2_mean - a.cv_r2_mean;
      });

    rows.forEach(function (row) {
      const tr = document.createElement("tr");
      if (row.model === winner) tr.className = "is-winner";
      else if (row.model === "baseline_linear") tr.className = "is-baseline";

      const name = document.createElement("td");
      name.appendChild(document.createTextNode(row.model.replace(/_/g, " ")));
      if (row.model === winner) {
        const tag = document.createElement("span");
        tag.className = "row-tag";
        tag.textContent = "winner";
        name.appendChild(tag);
      } else if (row.model === "baseline_linear") {
        const tag = document.createElement("span");
        tag.className = "row-tag baseline";
        tag.textContent = "original";
        name.appendChild(tag);
      }
      tr.appendChild(name);

      [
        formatScore(row.cv_r2_mean),
        formatScore(row.holdout_r2),
        formatNumber(row.holdout_rmse) + " L",
      ].forEach(function (value, index) {
        const cell = document.createElement("td");
        if (index > 0) cell.className = "num";
        cell.textContent = value;
        tr.appendChild(cell);
      });

      body.appendChild(tr);
    });
  }

  /* ------------------------------------------------------------------ */
  /* Bootstrapping the page                                              */
  /* ------------------------------------------------------------------ */

  /* The locality count is written by two different requests that race each
     other, so it lives in one place and both callers use it. */
  function renderLocationStat() {
    const total = state.locations.length;
    const node = $('[data-stat="locations"]');
    if (node) node.textContent = formatNumber(total);

    const count = $("#location-count");
    if (!count) return;
    const rows = state.metrics && state.metrics.dataset
      ? state.metrics.dataset.rows_used
      : 0;
    count.textContent = rows
      ? formatNumber(rows) + " listings · " + formatNumber(total) + " localities"
      : formatNumber(total) + " known";
  }

  async function loadLocations() {
    try {
      const payload = await requestJSON(API.locations);
      state.locations = payload.locations || [];
      const list = $("#location-list");
      if (list) {
        list.innerHTML = "";
        state.locations.forEach(function (name) {
          const option = document.createElement("option");
          option.value = name;
          list.appendChild(option);
        });
      }
    } catch (err) {
      const count = $("#location-count");
      if (count) count.textContent = "unavailable";
      return;
    }
    renderLocationStat();
  }

  async function loadMetrics() {
    try {
      const payload = await requestJSON(API.metrics);
      state.metrics = payload;

      const stats = payload.metrics || {};
      const setStat = function (selector, value) {
        const node = $(selector);
        if (node) node.textContent = value;
      };
      setStat('[data-stat="r2"]', formatScore(stats.r2));
      setStat('[data-stat="mae"]', formatNumber(stats.mae) + " L");

      const groups =
        payload.grouped_importances && payload.grouped_importances.length
          ? payload.grouped_importances
          : payload.feature_importances;
      renderImportanceChart(groups);
      renderBenchmarkTable(payload.benchmark, payload.model);
    } catch (err) {
      /* The page still works without the charts. */
    }
    renderLocationStat();
  }

  async function loadHealth() {
    try {
      const payload = await requestJSON(API.health);
      const node = $('[data-stat="r2"]');
      if (node && Number.isFinite(payload.r2)) {
        node.textContent = formatScore(payload.r2);
      }
    } catch (err) {
      /* ignore */
    }
  }

  /* ------------------------------------------------------------------ */
  /* Prediction                                                         */
  /* ------------------------------------------------------------------ */

  function setError(message) {
    const panel = $("#result-error");
    const text = $("#result-error-text");
    const title = $("#result-error-title");
    if (!panel) return;
    if (message) {
      if (title) {
        title.textContent = /unknown location/i.test(message)
          ? "Unknown locality"
          : "Something went wrong";
      }
      if (text) text.textContent = message;
      panel.hidden = false;
      $("#result-empty").hidden = true;
      $("#result").hidden = true;
    } else {
      panel.hidden = true;
    }
  }

  function showResult(data) {
    $("#result-empty").hidden = true;
    $("#result-error").hidden = true;

    const result = $("#result");
    result.hidden = false;

    $("#result-location").textContent =
      data.location + " · " + formatNumber(data.total_sqft) + " sq ft · " +
      data.bhk + " BHK · " + data.bath + " bath";

    const badge = $("#result-confidence");
    badge.textContent = data.confidence + " confidence";
    badge.className = "badge " + data.confidence;

    $("#result-price").textContent = data.formatted_price;
    $("#result-range").textContent =
      "Estimated range " + data.formatted_range + " · " +
      formatRupees(data.price_per_sqft) + " per sq ft";
    $("#result-ppsf").textContent = formatRupees(data.price_per_sqft);
    $("#result-samples").textContent = formatNumber(data.training_samples);
    $("#result-model").textContent = data.model.replace(/_/g, " ");

    $("#result-explainer").textContent =
      "The range comes from the 5th and 95th percentile of the errors this " +
      "model made on the " + formatNumber(1404) + " listings it never saw " +
      "during training. A typical miss is around " +
      formatNumber(state.metrics && state.metrics.metrics ? state.metrics.metrics.mae : 15) +
      " lakh.";

    // Keep the hero card in sync with the latest estimate.
    syncHeroCard(data);
  }

  /* The hero card shows a real estimate for the form's default
     configuration -- not a hardcoded number that could drift away from
     what the model actually predicts. */
  function syncHeroCard(data) {
    const heroPrice = $("[data-live-price]");
    const heroRange = $("[data-live-range]");
    const heroMeter = $("[data-live-meter]");
    if (heroPrice) heroPrice.textContent = data.formatted_price;
    if (heroRange) {
      heroRange.textContent = "Estimated range " + data.formatted_range;
    }
    if (heroMeter) {
      const low = data.price_range_lakh[0];
      const high = data.price_range_lakh[1];
      const share = high > low ? (data.estimated_price_lakh - low) / (high - low) : 0.5;
      heroMeter.style.width = Math.round(Math.min(100, Math.max(8, share * 100))) + "%";
    }
  }

  async function loadHeroEstimate() {
    const config = {
      location: "Whitefield",
      total_sqft: 1500,
      bhk: 3,
      bath: 3,
    };
    try {
      const payload = await requestJSON(API.predict, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(config),
      });
      syncHeroCard(payload);
    } catch (err) {
      /* The placeholder stays; the form still works. */
    }
  }

  async function loadComparison(config) {
    const empty = $("#compare-empty");
    try {
      const payload = await requestJSON(API.compare, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(config),
      });
      renderCompareChart(payload.items || []);
      if (empty) empty.hidden = true;
    } catch (err) {
      if (empty) {
        empty.hidden = false;
        empty.textContent = "The comparison is unavailable right now.";
      }
    }
  }

  function readConfig() {
    const location = $("#location").value.trim();
    const totalSqft = Number($("#total-sqft").value);
    return {
      location: location,
      total_sqft: totalSqft,
      bhk: state.bhk,
      bath: state.bath,
      balcony: null,
      ready_to_move: $("#ready-to-move").checked,
    };
  }

  function validate(config) {
    const errors = [];
    const locationError = $("#location-error");
    const sqftError = $("#sqft-error");
    locationError.textContent = "";
    sqftError.textContent = "";

    if (!config.location) {
      errors.push("Choose a locality.");
      locationError.textContent = "Choose a locality.";
      $("#location").setAttribute("aria-invalid", "true");
    } else {
      $("#location").removeAttribute("aria-invalid");
    }

    if (!Number.isFinite(config.total_sqft) || config.total_sqft < 100) {
      errors.push("The area must be at least 100 sq ft.");
      sqftError.textContent = "The area must be at least 100 sq ft.";
      $("#total-sqft").setAttribute("aria-invalid", "true");
    } else if (config.total_sqft > 20000) {
      errors.push("The area must be at most 20,000 sq ft.");
      sqftError.textContent = "The area must be at most 20,000 sq ft.";
      $("#total-sqft").setAttribute("aria-invalid", "true");
    } else {
      $("#total-sqft").removeAttribute("aria-invalid");
    }

    return errors;
  }

  async function handleSubmit(event) {
    event.preventDefault();

    const config = readConfig();
    const errors = validate(config);
    if (errors.length) {
      setError(errors[0]);
      return;
    }

    const button = $("#submit-btn");
    button.classList.add("is-loading");
    button.disabled = true;
    setError(null);

    try {
      const data = await requestJSON(API.predict, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(config),
      });
      state.lastConfig = config;
      showResult(data);
      loadComparison(config);
    } catch (err) {
      setError(err.message);
    } finally {
      button.classList.remove("is-loading");
      button.disabled = false;
    }
  }

  /* ------------------------------------------------------------------ */
  /* Wiring                                                             */
  /* ------------------------------------------------------------------ */

  function syncSqft(value) {
    const sqft = Number(value);
    if (!Number.isFinite(sqft)) return;
    $("#sqft-output").textContent = formatNumber(sqft) + " sq ft";
  }

  function init() {
    buildChipSet($("#bhk-group .chip-set"), "bhk", 1, 6);
    buildChipSet($("#bath-group .chip-set"), "bath", 1, 6);

    const range = $("#sqft-range");
    const numberInput = $("#total-sqft");

    range.addEventListener("input", function () {
      numberInput.value = range.value;
      syncSqft(range.value);
    });

    numberInput.addEventListener("input", function () {
      const value = Number(numberInput.value);
      if (Number.isFinite(value) && value >= 300 && value <= 5000) {
        range.value = String(value);
      }
      syncSqft(numberInput.value);
    });

    syncSqft(numberInput.value);

    $("#predict-form").addEventListener("submit", handleSubmit);

    // Enter in the locality field should submit the form.
    $("#location").addEventListener("keydown", function (event) {
      if (event.key === "Enter") {
        event.preventDefault();
        $("#predict-form").requestSubmit();
      }
    });

    loadLocations();
    loadMetrics();
    loadHealth();
    loadHeroEstimate();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
