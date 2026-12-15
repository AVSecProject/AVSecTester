// Leaderboard tables: clicking a metric column ranks by it, always best first.
// A metric header carries ↑ (higher is better) or ↓ (lower is better); the sort uses that
// direction, so the order never flips to worst-first. Non-metric columns are not sortable.
document$.subscribe(function () {
  document.querySelectorAll(".leaderboard table").forEach(initLeaderboard);
});

function initLeaderboard(table) {
  if (!table.tHead || !table.tBodies.length) return;
  const headers = Array.from(table.tHead.rows[0].cells);
  let sortable = false;
  headers.forEach(function (th, col) {
    const label = th.textContent;
    const higherIsBetter = label.includes("↑"); // ↑
    const lowerIsBetter = label.includes("↓");  // ↓
    if (!higherIsBetter && !lowerIsBetter) return;
    sortable = true;
    th.style.cursor = "pointer";
    th.title = "Rank by this metric (best first)";
    th.addEventListener("click", function () {
      rankBestFirst(table, col, higherIsBetter);
    });
  });
  if (sortable) rankBestFirst(table, firstMetricColumn(headers), firstIsHigherBetter(headers));
}

function firstMetricColumn(headers) {
  return headers.findIndex(function (th) {
    return th.textContent.includes("↑") || th.textContent.includes("↓");
  });
}

function firstIsHigherBetter(headers) {
  const th = headers[firstMetricColumn(headers)];
  return th ? th.textContent.includes("↑") : true;
}

function cellValue(row, col) {
  const cell = row.cells[col];
  const raw = cell.querySelector("[data-sort-value]")?.dataset.sortValue;
  const value = parseFloat(raw ?? cell.textContent);
  return isNaN(value) ? null : value;
}

function rankBestFirst(table, col, higherIsBetter) {
  if (col < 0) return;
  const body = table.tBodies[0];
  const rows = Array.from(body.rows);
  rows.sort(function (a, b) {
    const va = cellValue(a, col);
    const vb = cellValue(b, col);
    if (va === null && vb === null) return 0;
    if (va === null) return 1; // missing values sort last
    if (vb === null) return -1;
    return higherIsBetter ? vb - va : va - vb; // best first
  });
  rows.forEach(function (row) { body.appendChild(row); });
  const direction = higherIsBetter ? "descending" : "ascending";
  Array.from(table.tHead.rows[0].cells).forEach(function (th, i) {
    if (th.textContent.includes("↑") || th.textContent.includes("↓")) {
      th.setAttribute("aria-sort", i === col ? direction : "none");
    }
  });
}
