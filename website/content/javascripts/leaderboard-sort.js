// Leaderboard tables: selecting a metric heading ranks the rows by it, always best first.
// A metric heading carries ↑ (higher is better) or ↓ (lower is better), and the sort follows
// that direction, so the order never flips to worst-first. Tables start in ranking-metric
// order, the first metric column. The # column keeps each entry's official rank.
document$.subscribe(function () {
  document.querySelectorAll(".leaderboard table").forEach(initLeaderboard);
});

function metricDirection(th) {
  const label = th.textContent;
  if (label.includes("↑")) return "higher";
  if (label.includes("↓")) return "lower";
  return null;
}

function initLeaderboard(table) {
  if (!table.tHead || !table.tBodies.length || table.dataset.leaderboardReady) return;
  table.dataset.leaderboardReady = "true";
  const headers = Array.from(table.tHead.rows[0].cells);
  let first = -1;
  headers.forEach(function (th, col) {
    const direction = metricDirection(th);
    if (direction === null) return;
    if (first < 0) first = col;
    th.classList.add("lb-sortable");
    th.tabIndex = 0;
    th.title = "Rank by this metric, best first";
    const sort = function () { rankBestFirst(table, col, direction === "higher"); };
    th.addEventListener("click", sort);
    th.addEventListener("keydown", function (event) {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        sort();
      }
    });
  });
  if (first >= 0) rankBestFirst(table, first, metricDirection(headers[first]) === "higher");
}

function cellValue(row, col) {
  const cell = row.cells[col];
  if (!cell) return null; // The empty-table row spans all columns.
  const raw = cell.querySelector("[data-sort-value]")?.dataset.sortValue;
  const value = parseFloat(raw);
  return isNaN(value) ? null : value;
}

function rankBestFirst(table, col, higherIsBetter) {
  const body = table.tBodies[0];
  const rows = Array.from(body.rows);
  rows.sort(function (a, b) {
    const va = cellValue(a, col);
    const vb = cellValue(b, col);
    if (va === null && vb === null) return 0;
    if (va === null) return 1; // Missing values sort last.
    if (vb === null) return -1;
    return higherIsBetter ? vb - va : va - vb;
  });
  rows.forEach(function (row) { body.appendChild(row); });
  const direction = higherIsBetter ? "descending" : "ascending";
  Array.from(table.tHead.rows[0].cells).forEach(function (th, i) {
    if (th.classList.contains("lb-sortable")) {
      th.setAttribute("aria-sort", i === col ? direction : "none");
    }
  });
}
