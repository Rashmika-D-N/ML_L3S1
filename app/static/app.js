let metadata = null;
let trendChartInstance = null;
let lastEligResults = [];

// Tab switching
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

async function initApp() {
  const [metaRes, statsRes] = await Promise.all([
    fetch("/api/metadata"),
    fetch("/api/model-stats"),
  ]);
  metadata = await metaRes.json();
  const stats = await statsRes.json();
  initDegreeFinder(metadata);

  document.getElementById("targetYearBadge").textContent = metadata.target_academic_year;

  // Populate districts
  const predDist = document.getElementById("predDistrict");
  const eligDist = document.getElementById("eligDistrict");
  metadata.districts.forEach((d) => {
    predDist.add(new Option(d, d));
    eligDist.add(new Option(d, d));
  });
  predDist.value = "COLOMBO";
  eligDist.value = "COLOMBO";

  // Populate streams
  const predStream = document.getElementById("predStreamFilter");
  const eligStream = document.getElementById("eligStream");
  metadata.streams.forEach((s) => {
    predStream.add(new Option(s, s));
    eligStream.add(new Option(s, s));
  });

  // Populate universities
  const eligUni = document.getElementById("eligUniversity");
  metadata.universities.forEach((u) => {
    eligUni.add(new Option(u, u));
  });

  populateCourseDropdown("ALL");
  predStream.addEventListener("change", () => populateCourseDropdown(predStream.value));

  renderBenchmark(stats);

  // Trigger initial demo prediction for Computer Science (UCSC) or Medicine (Colombo)
  const csOpt = Array.from(document.getElementById("predCourse").options).find((o) =>
    o.value.includes("COMPUTER SCIENCE|||University of Colombo School of Computing")
  );
  if (csOpt) {
    document.getElementById("predCourse").value = csOpt.value;
  }
  await runCutoffPrediction();
}

function initDegreeFinder(meta) {
  const options = meta.recommendation_options;
  const form = document.getElementById("degreeForm");
  const stream = document.getElementById("degreeStream");
  const district = document.getElementById("degreeDistrict");
  const subjects = document.getElementById("degreeSubjects");
  const interests = document.getElementById("degreeInterests");
  const button = document.getElementById("degreeBtn");

  meta.districts.forEach((name) => district.add(new Option(name, name)));
  district.value = "COLOMBO";
  stream.add(new Option("Choose your stream", ""));
  Object.keys(options.presets).forEach((name) => stream.add(new Option(name, name)));
  const subjectOptions = document.getElementById("degreeSubjectOptions");
  options.subjects.forEach((name) => subjectOptions.append(new Option(name, name)));

  for (let number = 1; number <= 3; number++) {
    const row = document.createElement("div");
    row.className = "degree-subject";
    row.innerHTML = `<div class="field">
      <label for="degreeSubject${number}">A/L subject ${number}</label>
      <input id="degreeSubject${number}" name="subject" class="search-input" list="degreeSubjectOptions" maxlength="100" required />
    </div><div class="field">
      <label for="degreeGrade${number}">Grade ${number}</label>
      <select id="degreeGrade${number}" name="grade" required></select>
    </div>`;
    const grade = row.querySelector("select");
    grade.add(new Option("Grade", ""));
    options.grades.forEach((value) => grade.add(new Option(value, value)));
    subjects.append(row);
  }

  options.interests.forEach((name) => {
    const label = document.createElement("label");
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.name = "interest";
    checkbox.value = name;
    label.append(checkbox, document.createTextNode(name));
    interests.append(label);
  });

  stream.addEventListener("change", () => {
    const preset = options.presets[stream.value] || [];
    subjects.querySelectorAll("input").forEach((input, index) => { input.value = preset[index] || ""; });
    subjects.querySelectorAll("select").forEach((select) => { select.value = ""; });
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const data = new FormData(form);
    const selected = data.getAll("interest");
    const summary = document.getElementById("degreeSummary");
    document.getElementById("degreeTableWrap").classList.add("hidden");
    if (!selected.length) {
      summary.textContent = "Select at least one field of interest.";
      return;
    }

    button.disabled = true;
    summary.textContent = "Finding degree options…";
    try {
      const grades = data.getAll("grade");
      const response = await fetch("/api/recommendations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          district: district.value,
          al_stream: stream.value,
          student_zscore: document.getElementById("degreeZ").valueAsNumber,
          interests: selected,
          subjects: data.getAll("subject").map((subject, index) => ({ subject, grade: grades[index] })),
        }),
      });
      const result = await response.json();
      if (!response.ok) {
        const message = Array.isArray(result.detail) ? result.detail[0]?.msg : result.detail;
        throw new Error(message || "The degree finder could not finish this request.");
      }
      renderDegreeResults(result);
    } catch (error) {
      summary.textContent = error.message;
    } finally {
      button.disabled = false;
    }
  });
  button.disabled = false;
}

function renderDegreeResults(result) {
  const body = document.getElementById("degreeTableBody");
  body.replaceChildren();
  document.getElementById("degreeSummary").textContent = result.message ||
    `${result.results.length} course options for ${result.target_academic_year}. ${result.excluded_by_al} did not match the verified A/L rules.`;

  result.results.forEach((course, index) => {
    const checks = [course.al_requirements, ...course.additional_checks].join(". ");
    const row = body.insertRow();
    [
      index + 1,
      `${course.course_name} — ${course.university}`,
      (course.interest_match ? "Matches " : "Other field: ") + course.academic_field,
      checks,
      course.predicted_z_score.toFixed(4),
      `${course.confidence_80_low.toFixed(4)} to ${course.confidence_80_high.toFixed(4)}`,
      (course.margin >= 0 ? "+" : "") + course.margin.toFixed(4),
      course.forecast_outlook,
    ].forEach((value) => { row.insertCell().textContent = value; });
    if (course.handbook_url) {
      const link = document.createElement("a");
      link.href = course.handbook_url;
      link.target = "_blank";
      link.rel = "noopener";
      link.textContent = `Handbook p. ${course.handbook_page}`;
      row.cells[3].append(document.createElement("br"), link);
    }
  });
  document.getElementById("degreeTableWrap").classList.toggle("hidden", result.results.length === 0);
}

function populateCourseDropdown(streamFilter) {
  const sel = document.getElementById("predCourse");
  sel.innerHTML = "";
  const filtered = metadata.courses
    .filter((c) => streamFilter === "ALL" || c.al_stream === streamFilter)
    .sort((a, b) => a.course_name.localeCompare(b.course_name) || a.university.localeCompare(b.university));

  filtered.forEach((c) => {
    const label = `${c.course_name} — ${c.university}`;
    sel.add(new Option(label, `${c.course_name}|||${c.university}`));
  });
}

document.getElementById("predictForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  await runCutoffPrediction();
});

async function runCutoffPrediction() {
  const district = document.getElementById("predDistrict").value;
  const val = document.getElementById("predCourse").value;
  if (!val) return;
  const [course_name, university] = val.split("|||");

  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ district, course_name, university }),
  });
  const data = await res.json();
  if (!res.ok) {
    alert(data.detail || "Prediction failed");
    return;
  }

  document.getElementById("predictEmpty").classList.add("hidden");
  document.getElementById("predictResult").classList.remove("hidden");

  document.getElementById("resCourseName").textContent = data.course_name;
  document.getElementById("resUniversity").textContent = `${data.university} • ${data.district} (${data.province} Province)`;
  document.getElementById("resTargetYr").textContent = data.target_academic_year;
  document.getElementById("resPredZ").textContent = data.predicted_z_score.toFixed(4);
  document.getElementById("resRange").textContent = `${data.confidence_80_low.toFixed(4)} – ${data.confidence_80_high.toFixed(4)}`;
  document.getElementById("resLastZ").textContent =
    data.last_observed_z_score !== null ? data.last_observed_z_score.toFixed(4) : "NQC / New";

  document.getElementById("resLgb").textContent = data.model_breakdown.lightgbm.toFixed(4);
  document.getElementById("resXgb").textContent = data.model_breakdown.xgboost.toFixed(4);
  document.getElementById("resCb").textContent = data.model_breakdown.catboost.toFixed(4);
  document.getElementById("resNqc").textContent = `${data.nqc_rate_past_pct}%`;

  const badges = document.getElementById("resBadges");
  badges.innerHTML = "";
  badges.innerHTML += `<span class="badge badge-info">${data.al_stream}</span>`;
  badges.innerHTML += `<span class="badge ${data.maturity_status === "Established" ? "" : "badge-warn"}">${data.maturity_status} (${data.years_offered} yrs)</span>`;
  if (data.is_all_island_merit) {
    badges.innerHTML += `<span class="badge badge-info">All-Island Merit (*)</span>`;
  }
  if (data.has_aptitude_test) {
    badges.innerHTML += `<span class="badge badge-warn">Aptitude Test (#)</span>`;
  }

  renderTrendChart(data);
}

function renderTrendChart(data) {
  const labels = data.history.map((h) => h.academic_year);
  const actuals = data.history.map((h) => h.z_score);
  labels.push(`${data.target_academic_year} (Pred)`);

  const predLine = new Array(actuals.length).fill(null);
  if (actuals.length > 0 && actuals[actuals.length - 1] !== null) {
    predLine[actuals.length - 1] = actuals[actuals.length - 1];
  }
  predLine.push(data.predicted_z_score);

  const upperLine = new Array(actuals.length).fill(null);
  upperLine.push(data.confidence_80_high);
  const lowerLine = new Array(actuals.length).fill(null);
  lowerLine.push(data.confidence_80_low);

  if (trendChartInstance) trendChartInstance.destroy();
  const ctx = document.getElementById("trendChart").getContext("2d");
  trendChartInstance = new Chart(ctx, {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "Historical UGC Cutoff",
          data: [...actuals, null],
          borderColor: "#38bdf8",
          backgroundColor: "rgba(56,189,248,0.18)",
          tension: 0.2,
          pointRadius: 4,
          spanGaps: true,
        },
        {
          label: "Predicted 2025/2026 Cutoff",
          data: predLine,
          borderColor: "#f59e0b",
          borderDash: [6, 4],
          pointRadius: 6,
          pointBackgroundColor: "#f59e0b",
        },
        {
          label: "80% Upper Bound",
          data: upperLine,
          borderColor: "rgba(245,158,11,0.5)",
          pointRadius: 4,
          pointStyle: "triangle",
          showLine: false,
        },
        {
          label: "80% Lower Bound",
          data: lowerLine,
          borderColor: "rgba(34,197,94,0.65)",
          pointRadius: 4,
          pointStyle: "triangle",
          showLine: false,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: "#cbd5e1", font: { size: 11 } } },
      },
      scales: {
        x: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.12)" } },
        y: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.12)" } },
      },
    },
  });
}

// Eligibility finder
document.getElementById("eligForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const payload = {
    district: document.getElementById("eligDistrict").value,
    al_stream: document.getElementById("eligStream").value,
    university: document.getElementById("eligUniversity").value,
    student_zscore: parseFloat(document.getElementById("eligZ").value),
    include_aptitude: document.getElementById("eligAptitude").checked,
  };

  const res = await fetch("/api/eligible", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) {
    alert(data.detail || "Search failed");
    return;
  }

  lastEligResults = data.results;
  document.getElementById("cntSafe").textContent = data.counts.safe;
  document.getElementById("cntBorder").textContent = data.counts.borderline;
  document.getElementById("cntComp").textContent = data.counts.competitive;
  document.getElementById("eligSummary").classList.remove("hidden");
  document.getElementById("eligTableWrap").classList.remove("hidden");
  renderEligTable(lastEligResults);
});

document.getElementById("eligSearch").addEventListener("input", (e) => {
  const q = e.target.value.trim().toLowerCase();
  const filtered = lastEligResults.filter(
    (r) => r.course_name.toLowerCase().includes(q) || r.university.toLowerCase().includes(q)
  );
  renderEligTable(filtered);
});

function renderEligTable(rows) {
  const tbody = document.getElementById("eligTableBody");
  tbody.innerHTML = "";
  rows.forEach((r) => {
    const pillClass =
      r.eligibility === "Safe"
        ? "pill-safe"
        : r.eligibility === "Borderline"
        ? "pill-borderline"
        : "pill-competitive";
    const sign = r.margin >= 0 ? "+" : "";
    const flags = [];
    if (r.is_all_island_merit) flags.push("All-Island (*)");
    if (r.has_aptitude_test) flags.push("Aptitude (#)");
    if (r.maturity_status !== "Established") flags.push(r.maturity_status);

    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><span class="pill ${pillClass}">${r.eligibility}</span></td>
      <td><span class="clickable-course" data-course="${r.course_name}" data-uni="${r.university}">${r.course_name}</span></td>
      <td>${r.university}</td>
      <td><strong>${r.predicted_z_score.toFixed(4)}</strong></td>
      <td>${r.confidence_80_low.toFixed(3)} – ${r.confidence_80_high.toFixed(3)}</td>
      <td>${sign}${r.margin.toFixed(4)}</td>
      <td>${flags.join(", ") || "District Quota"}</td>
    `;
    tbody.appendChild(tr);
  });

  tbody.querySelectorAll(".clickable-course").forEach((el) => {
    el.addEventListener("click", async () => {
      document.getElementById("predDistrict").value = document.getElementById("eligDistrict").value;
      document.getElementById("predStreamFilter").value = "ALL";
      populateCourseDropdown("ALL");
      document.getElementById("predCourse").value = `${el.dataset.course}|||${el.dataset.uni}`;
      document.querySelector('.tab-btn[data-tab="predictor"]').click();
      await runCutoffPrediction();
    });
  });
}

function renderBenchmark(stats) {
  const metrics = stats.metrics;
  const ens = metrics.Stacking_Ensemble.test;
  const lin = metrics.LinearRegression.test;
  const maeGain = (((lin.mae - ens.mae) / lin.mae) * 100).toFixed(1);

  document.getElementById("insightsKpis").innerHTML = `
    <div class="kpi-box kpi-primary">
      <span class="kpi-label">Stacking Ensemble Test MAE</span>
      <span class="kpi-value">${ens.mae.toFixed(4)}</span>
    </div>
    <div class="kpi-box">
      <span class="kpi-label">Test R² (Unseen 2024/2025)</span>
      <span class="kpi-value">${ens.r2.toFixed(4)}</span>
    </div>
    <div class="kpi-box">
      <span class="kpi-label">MAE Reduction vs. Linear Baseline</span>
      <span class="kpi-value">${maeGain}%</span>
    </div>
    <div class="kpi-box">
      <span class="kpi-label">80% Interval Empirical Coverage</span>
      <span class="kpi-value">${stats.uncertainty_80pct.test_2024_empirical_coverage_pct}%</span>
    </div>
  `;

  const sorted = Object.entries(metrics).sort((a, b) => a[1].test.mae - b[1].test.mae);
  const tbody = document.getElementById("benchmarkBody");
  tbody.innerHTML = "";
  sorted.forEach(([name, m]) => {
    const tr = document.createElement("tr");
    if (name === "Stacking_Ensemble") tr.className = "row-highlight";
    tr.innerHTML = `
      <td>${name}</td>
      <td>${m.val.mae.toFixed(5)}</td>
      <td><strong>${m.test.mae.toFixed(5)}</strong></td>
      <td>${m.test.rmse.toFixed(5)}</td>
      <td>${m.test.r2.toFixed(5)}</td>
      <td>${m.test.within_0_05_pct}%</td>
      <td>${m.test.within_0_10_pct}%</td>
      <td>${m.test.cold_start_mae !== undefined ? m.test.cold_start_mae.toFixed(5) : "—"}</td>
    `;
    tbody.appendChild(tr);
  });
}

initApp();
