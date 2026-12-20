/* ColdWave AI front end. The user picks a city; weather and model status come from the Flask API. */
// Single source of truth for the front end: keep in sync with CITY_COORDS in weather.py (a test checks this).
const CITY_POS = {
  Agra: [27.1767, 78.0081], Ahmedabad: [23.0225, 72.5714], Amritsar: [31.6340, 74.8723], Bhopal: [23.2599, 77.4126],
  Chandigarh: [30.7333, 76.7794], Dehradun: [30.3165, 78.0322], Delhi: [28.6139, 77.2090], Gwalior: [26.2183, 78.1828],
  Indore: [22.7196, 75.8577], Jaipur: [26.9124, 75.7873], Jammu: [32.7266, 74.8570], Jodhpur: [26.2389, 73.0243],
  Kanpur: [26.4499, 80.3319], Lucknow: [26.8467, 80.9462], Ludhiana: [30.9010, 75.8573], Manali: [32.2432, 77.1892],
  Nainital: [29.3919, 79.4542], Patna: [25.5941, 85.1376], Shimla: [31.1048, 77.1734], Srinagar: [34.0837, 74.7973],
  Varanasi: [25.3176, 82.9739]
};
const CITIES = Object.keys(CITY_POS).sort();
const $ = id => document.getElementById(id);
const CIRC = 326.73;                      // 2*pi*52 (SVG ring)
const COLD = 5;                           // project-defined cold threshold, degC
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const fmt = (v, d = 1) => (v === null || v === undefined || isNaN(v)) ? "n/a" : Number(v).toFixed(d);
const opts = (first) => (first ? `<option value="">${first}</option>` : "") + CITIES.map(c => `<option>${c}</option>`).join("");
let locNote = null, charts = {}, loadId = 0, riskMap, markerLayer, lastMonitor = [], lastWeather = null;
const store = {                                           // localStorage can throw (private mode): never let it break the page
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch {} }
};
// Project-defined bands from the forecast minimum (weather-based, not an IMD classification)
const band = m => m <= 2 ? {k: "severe", t: "Severe cold"} : m <= COLD ? {k: "cold", t: "Cold day"} : m <= 10 ? {k: "chilly", t: "Chilly"} : {k: "mild", t: "Mild"};
// Wind chill (JTWC/Environment Canada formula), valid for T <= 10 C and wind > 4.8 km/h
const feelsLike = (t, v) => (t <= 10 && v > 4.8) ? 13.12 + 0.6215 * t - 11.37 * Math.pow(v, 0.16) + 0.3965 * t * Math.pow(v, 0.16) : t;

["city", "quick-city", "advisor-city"].forEach(id => $(id).innerHTML = opts("Select city"));
$("history-city").innerHTML = opts();

// ---- API status + model configuration ---------------------------------------
(async function health() {
  const s = $("status");
  try {
    const h = await (await fetch("/api/health")).json();
    if (!h.model_loaded) throw new Error();
    s.className = "status on"; s.lastElementChild.textContent = "API online";
    $("m-n").textContent = h.model.n_estimators; $("m-d").textContent = h.model.max_depth; $("m-w").textContent = h.model.class_weight;
  } catch { s.className = "status off"; s.lastElementChild.textContent = "Backend offline"; }
})();

// ---- Dashboard rendering -------------------------------------------------------
function showError(msg) { $("err").textContent = msg; $("err").hidden = !msg; }

function renderCurrent(w) {
  const c = w.current || {}, u = w.current_units || {};
  const t = (label, k, d = 1) => `<div class="tile">${label}<b>${fmt(c[k], d)} ${esc(u[k] || "")}</b></div>`;
  $("tiles").innerHTML = t("Temperature", "temperature_2m") + t("Humidity", "relative_humidity_2m", 0) +
    t("Wind speed", "wind_speed_10m") + t("Precipitation", "precipitation") + t("Pressure (sea level)", "pressure_msl", 0) +
    (c.temperature_2m != null && c.wind_speed_10m != null ?
      `<div class="tile">Feels like<b>${fmt(feelsLike(c.temperature_2m, c.wind_speed_10m))} °C</b><small>wind chill estimate</small></div>` : "");
  $("cur-time").textContent = c.time ? "as of " + c.time.replace("T", " ") + " IST" : "";
}

function renderForecast(w) {
  const head = ["Date","Max °C","Mean °C","Min °C","Humidity %","Wind mean km/h","Wind max km/h","Rain mm","Pressure hPa"];
  const rows = w.daily.map(d => `<tr><td>${esc(d.date)}</td><td>${fmt(d.temperature_2m_max)}</td><td>${fmt(d.temperature_2m_mean)}</td>
    <td class="${d.temperature_2m_min <= COLD ? "cold" : ""}">${fmt(d.temperature_2m_min)}</td><td>${fmt(d.relative_humidity_2m_mean, 0)}</td>
    <td>${fmt(d.wind_speed_10m_mean)}</td><td>${fmt(d.wind_speed_10m_max)}</td><td>${fmt(d.precipitation_sum)}</td><td>${fmt(d.pressure_msl_mean, 0)}</td></tr>`);
  $("fc").innerHTML = `<thead><tr>${head.map(h => `<th scope="col">${h}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody>`;
}

function renderPrediction(w) {
  const p = w.prediction, arc = $("arc"), badge = $("badge");
  arc.classList.remove("risk", "na"); badge.className = "badge";
  if (p.status !== "ok") {                              // honest default: unavailable
    arc.classList.add("na"); arc.style.strokeDashoffset = 0;
    $("pct").textContent = "N/A"; badge.classList.add("na"); badge.textContent = "Prediction unavailable";
    $("explain").textContent = p.reason;
  } else {
    const risk = p.risk === "Cold Risk";
    arc.classList.toggle("risk", risk); arc.style.strokeDashoffset = CIRC * (1 - p.probability / 100);
    $("pct").textContent = p.probability.toFixed(1) + "%";
    badge.classList.add(risk ? "risk" : "safe"); badge.textContent = p.risk;
    $("explain").textContent = `Chance that the next day's minimum in ${p.city} is 5 °C or below, against a ${p.threshold}% alert threshold. ` +
      "Historical forecast inputs passed compatibility testing; this is not an official warning." +
      (p.caveat ? " " + p.caveat : "");
  }
  const prep = w.prepared_input;
  $("prep").hidden = false;
  $("prep-json").textContent = JSON.stringify(prep.features || {errors: prep.errors}, null, 2) +
    `\n\n(input day ${prep.input_day}, target day ${prep.target_day})`;
}

function renderCharts(w) {
  Object.values(charts).forEach(c => c.destroy());
  if (!window.Chart) return;
  Chart.defaults.color = "#52667A"; Chart.defaults.borderColor = "#E3EBF2"; Chart.defaults.font.family = "Inter, system-ui, sans-serif";
  const labels = w.daily.map(d => d.date.slice(5)), col = k => w.daily.map(d => d[k]);
  const ds = (label, data, color, extra = {}) => ({label, data, backgroundColor: color, borderColor: color, borderRadius: 5, tension: .3, ...extra});
  const base = {responsive: true, maintainAspectRatio: false, plugins: {legend: {position: "bottom", labels: {boxWidth: 12}}}};
  charts.t = new Chart($("cTemp"), {type: "line", data: {labels, datasets: [
    ds("Max °C", col("temperature_2m_max"), "#D97706"), ds("Mean °C", col("temperature_2m_mean"), "#0A6EA8"), ds("Min °C", col("temperature_2m_min"), "#0B1F33"),
    ds("5 °C threshold", labels.map(() => COLD), "#8896A5", {borderDash: [6, 5], pointRadius: 0})]}, options: base});
  charts.w = new Chart($("cWind"), {type: "bar", data: {labels, datasets: [ds("Mean km/h", col("wind_speed_10m_mean"), "#0A6EA8"), ds("Max km/h", col("wind_speed_10m_max"), "#6FB7DC")]}, options: base});
  charts.h = new Chart($("cHum"), {type: "bar", data: {labels, datasets: [ds("Mean humidity %", col("relative_humidity_2m_mean"), "#0A6EA8")]},
    options: {...base, scales: {y: {beginAtZero: true, max: 100}}}});
}

async function load() {
  const city = $("city").value, id = ++loadId;
  showError("");
  if (!city) return;
  $("wstatus").textContent = `Fetching weather for ${city}...`;
  $("refresh").disabled = true;
  try {
    const res = await fetch("/api/weather?city=" + encodeURIComponent(city));
    const w = await res.json().catch(() => ({}));
    if (id !== loadId) return;                          // a newer selection superseded this one
    if (!res.ok) throw new Error([w.error, ...(w.details || [])].filter(Boolean).join(": ") || `Request failed (${res.status})`);
    renderCurrent(w); renderForecast(w); renderPrediction(w); renderCharts(w);
    lastWeather = w; $("share").disabled = false; store.set("cw-city", city);
    $("wstatus").textContent = `Open-Meteo data for ${city} (${w.latitude}, ${w.longitude}), retrieved ${new Date(w.fetched_at).toLocaleTimeString()}.` +
      (locNote && locNote.city === city ? " " + locNote.text : "");
  } catch (err) {
    if (id !== loadId) return;
    showError(err instanceof TypeError ? "Could not reach the ColdWave AI backend. Make sure app.py is running." : err.message);
    $("wstatus").textContent = "Weather could not be loaded.";
    $("tiles").innerHTML = '<p class="hint">No data.</p>'; $("fc").innerHTML = "<tbody><tr><td class='hint'>No data.</td></tr></tbody>";
    $("arc").setAttribute("class", "arc"); $("arc").style.strokeDashoffset = CIRC; $("pct").textContent = "--";
    $("badge").className = "badge"; $("badge").textContent = "No data"; $("prep").hidden = true;
    $("explain").textContent = "No prediction is shown because the weather request failed.";
  } finally { if (id === loadId) $("refresh").disabled = false; }
}
$("city").addEventListener("change", load);
$("refresh").addEventListener("click", load);
$("quick-city").addEventListener("change", e => {          // hero shortcut: jump to the dashboard for that city
  if (!e.target.value) return;
  $("city").value = e.target.value; load();
  $("dashboard").scrollIntoView({behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth"});
});

// ---- Multi-city monitoring ---------------------------------------------------------
const markerColor = m => m <= COLD ? "#B45309" : m <= 10 ? "#0A6EA8" : "#0F7B5A";

async function loadMonitor() {
  $("monitor-refresh").disabled = true;
  try {
    const res = await fetch("/api/monitor");
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Could not load city monitoring");
    lastMonitor = data.cities;
    if (!window.L) {
      $("risk-map").innerHTML = '<div class="map-fallback">The map library could not load (check your connection). The city cards below show the same forecast data.</div>';
    } else {
      if (!riskMap) {
        riskMap = L.map("risk-map", {scrollWheelZoom: false}).setView([27.5, 78], 5);
        L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {maxZoom: 18, attribution: "&copy; OpenStreetMap contributors"}).addTo(riskMap);
        markerLayer = L.layerGroup().addTo(riskMap);
        riskMap.on("popupopen", e => {                  // popup button opens that city in the dashboard
          const btn = e.popup.getElement().querySelector("[data-city]");
          if (btn) btn.addEventListener("click", () => openCity(btn.dataset.city));
        });
        addEventListener("resize", () => riskMap.invalidateSize());
      }
      markerLayer.clearLayers();                         // clears only our markers
      const pts = [];
      data.cities.forEach(c => {
        const col = markerColor(c.minimum), bd = band(c.minimum);
        const icon = L.divIcon({className: "", iconSize: [40, 26], iconAnchor: [20, 13],
          html: `<div class="mk" style="background:${c.minimum <= 2 ? "#7C2D12" : col}">${fmt(c.minimum, 0)}°</div>`});
        L.marker([c.latitude, c.longitude], {icon, title: `${c.city}: ${fmt(c.minimum)} °C`, keyboard: true})
          .bindPopup(`<b>${esc(c.city)}</b><br>Forecast minimum: ${fmt(c.minimum)} °C<br>${bd.t}<br><button type="button" class="pop-btn" data-city="${esc(c.city)}">Open dashboard</button>`)
          .addTo(markerLayer);
        pts.push([c.latitude, c.longitude]);
      });
      if (pts.length) riskMap.fitBounds(pts, {padding: [40, 40], maxZoom: 8});
      setTimeout(() => riskMap.invalidateSize(), 200);
    }
    const sorted = [...data.cities].sort((a, b) => a.minimum - b.minimum);
    $("city-grid").innerHTML = sorted.map(c => `
      <article class="city-risk ${esc(c.status)}">
        <div><b>${esc(c.city)}</b><small>Coldest ahead: ${fmt(c.coldest_minimum)} °C on ${esc(c.coldest_date)}</small>
        <span class="band ${band(c.minimum).k}">${band(c.minimum).t}</span></div>
        <strong>${fmt(c.minimum)}°</strong>
      </article>`).join("");
    $("coldest-list").innerHTML = sorted.slice(0, 4).map(c => `
      <li><div><b>${esc(c.city)}</b><small>Forecast minimum</small></div><span class="t ${c.minimum <= COLD ? "cold" : ""}">${fmt(c.minimum)}°C</span></li>`).join("");
    $("monitor-updated").textContent = "Updated " + new Date().toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"});
    if (data.errors && data.errors.length) $("city-grid").insertAdjacentHTML("beforeend",
      `<p class="hint">Could not load: ${data.errors.map(e => esc(e.city)).join(", ")}.</p>`);
  } catch (err) {
    $("city-grid").innerHTML = `<p class="err">${esc(err.message)}</p>`;
    $("coldest-list").innerHTML = '<li class="muted-d">Forecast unavailable right now.</li>';
  } finally { $("monitor-refresh").disabled = false; }
}

// ---- Advisor, alerts, history ------------------------------------------------------
async function loadAdvisor(city) {
  if (!city) {
    $("advisor-output").innerHTML = '<p class="hint">Select a city for safety guidance.</p>';
    $("population-output").innerHTML = '<p class="hint">Select a city to see guidance.</p>';
    return;
  }
  $("advisor-output").innerHTML = '<p class="hint">Building safety guidance...</p>';
  try {
    const res = await fetch("/api/advisor?city=" + encodeURIComponent(city));
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Could not load advisor");
    $("advisor-output").innerHTML = `
      <div class="advisor-summary"><b>${fmt(data.minimum)} °C</b><span>forecast minimum on ${esc(data.date)}</span></div>
      <ul>${data.advice.map(a => `<li>${esc(a)}</li>`).join("")}</ul>
      <p class="hint">${esc(data.disclaimer)}</p>`;
    $("population-output").innerHTML = data.vulnerable_groups.map(v =>
      `<div class="population"><b>${esc(v.group)}</b><p>${esc(v.guidance)}</p></div>`).join("");
  } catch (err) { $("advisor-output").innerHTML = `<p class="err">${esc(err.message)}</p>`; }
}

async function loadAlerts() {
  try {
    const res = await fetch("/api/alerts");
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Could not load alerts");
    $("alerts-output").innerHTML = data.alerts.length ?
      data.alerts.map(a => `<div class="alert-row"><span class="dot" aria-hidden="true"></span><div><b>${esc(a.title)}</b><p>${esc(a.message)}</p></div></div>`).join("") :
      '<p class="hint">No forecast minimum of 5 °C or below is listed for the available forecast days.</p>';
  } catch (err) { $("alerts-output").innerHTML = `<p class="err">${esc(err.message)}</p>`; }
}

async function enableNotifications() {
  if (!("Notification" in window)) { showError("Browser notifications are not supported in this browser."); return; }
  if (await Notification.requestPermission() !== "granted") return;
  const data = await (await fetch("/api/alerts")).json();
  if (data.alerts && data.alerts.length) new Notification(data.alerts[0].title, {body: data.alerts[0].message});
  else new Notification("ColdWave AI", {body: "No cold minimum is listed in the current forecast."});
}

async function loadHistory(city) {
  $("history-status").textContent = `Loading historical observations for ${city}...`;
  $("history-metrics").innerHTML = "";
  try {
    const res = await fetch("/api/history?city=" + encodeURIComponent(city) + "&days=30");
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Could not load historical weather");
    const s = data.summary;
    $("history-status").textContent = `${data.source}: ${data.start} to ${data.end}.`;
    $("history-metrics").innerHTML = `
      <div><b>${s.days}</b>Observed days</div>
      <div><b>${s.cold_days}</b>Days at or below 5 °C</div>
      <div><b>${s.cold_day_percentage}%</b>Cold-day share</div>
      <div><b>${fmt(s.mean_minimum)}</b>Mean minimum °C</div>`;
  } catch (err) { $("history-status").textContent = err.message; }
}

$("advisor-city").addEventListener("change", e => loadAdvisor(e.target.value));
$("history-city").addEventListener("change", e => loadHistory(e.target.value));
$("monitor-refresh").addEventListener("click", loadMonitor);
$("alert-notify").addEventListener("click", enableNotifications);
loadMonitor(); loadAlerts(); loadHistory($("history-city").value);

// ---- Extra features ------------------------------------------------------------------
const smooth = () => matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth";
function openCity(city) {                                 // used by the map popup, the hero picker and "my location"
  $("city").value = city; $("quick-city").value = city; load();
  $("dashboard").scrollIntoView({behavior: smooth()});
}

// "Use my location": open the city you are in, or the nearest monitored city if you are far from all of them.
// The browser asks for permission and the position is only used in this page (nothing is sent to any server).
const IN_CITY_KM = 40;                                    // within this distance you count as being in that city
const km = (a, b) => {
  const r = Math.PI / 180, dLa = (b[0] - a[0]) * r, dLo = (b[1] - a[1]) * r;
  const h = Math.sin(dLa / 2) ** 2 + Math.cos(a[0] * r) * Math.cos(b[0] * r) * Math.sin(dLo / 2) ** 2;
  return 12742 * Math.asin(Math.sqrt(h));
};
$("geo-btn").addEventListener("click", () => {
  const msg = $("geo-msg"), btn = $("geo-btn");
  if (!navigator.geolocation) { msg.textContent = "Location is not supported in this browser. Choose a city instead."; return; }
  msg.textContent = "Finding your location..."; btn.disabled = true;
  navigator.geolocation.getCurrentPosition(pos => {
    btn.disabled = false;
    const me = [pos.coords.latitude, pos.coords.longitude];
    const [city, d] = CITIES.map(c => [c, km(me, CITY_POS[c])]).sort((x, y) => x[1] - y[1])[0];
    const dist = Math.max(1, Math.round(d));
    const text = d <= IN_CITY_KM
      ? `You are in or near ${city} (about ${dist} km from the city centre), so this is ${city}'s data.`
      : `You are about ${dist} km from the nearest monitored city, ${city}. Showing ${city}; conditions at your exact location may differ.`;
    msg.textContent = text; locNote = {city, text};
    openCity(city);                                       // always opens the matching or nearest city, however far
  }, err => {
    btn.disabled = false;
    msg.textContent = err.code === 1 ? "Location permission was denied. Choose a city instead."
      : err.code === 3 ? "Finding your location took too long. Try again or choose a city."
      : "Your location is unavailable right now. Choose a city instead.";
  }, {timeout: 10000, maximumAge: 300000});
});

// Share a plain-text summary (native share sheet on phones, clipboard elsewhere)
$("share").addEventListener("click", async () => {
  if (!lastWeather) return;
  const d = lastWeather.daily[0], c = lastWeather.current || {};
  const feels = c.temperature_2m != null && c.wind_speed_10m != null ? `, feels like ${fmt(feelsLike(c.temperature_2m, c.wind_speed_10m))} °C` : "";
  const text = `ColdWave AI - ${lastWeather.city}: forecast minimum ${fmt(d.temperature_2m_min)} °C on ${d.date} (${band(d.temperature_2m_min).t})${feels}. ` +
    "Weather data from Open-Meteo. Not an official IMD alert.";
  try {
    if (navigator.share) await navigator.share({title: "ColdWave AI", text, url: location.href});
    else { await navigator.clipboard.writeText(text + " " + location.href); $("wstatus").textContent = "Summary copied to clipboard."; }
  } catch { /* user cancelled sharing */ }
});

// Preparedness checklist, saved on this device
const checks = [...document.querySelectorAll("#checklist input")];
const saved = (() => { try { return JSON.parse(store.get("cw-checks") || "{}"); } catch { return {}; } })();
checks.forEach(i => { i.checked = !!saved[i.dataset.k]; i.addEventListener("change", () => {
  store.set("cw-checks", JSON.stringify(Object.fromEntries(checks.map(x => [x.dataset.k, x.checked])))); }); });
$("check-reset").addEventListener("click", () => { checks.forEach(i => i.checked = false); store.set("cw-checks", "{}"); });

// Remember the last city; refresh live data every 10 minutes while the tab is visible
const savedCity = store.get("cw-city");
if (savedCity && CITIES.includes(savedCity)) { $("city").value = savedCity; $("quick-city").value = savedCity; load(); }
setInterval(() => { if (document.hidden) return; loadMonitor(); loadAlerts(); if ($("city").value) load(); }, 600000);
