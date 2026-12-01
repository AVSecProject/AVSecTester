// Make plain Markdown tables (the leaderboard) sortable on header click.
// Material re-runs this on every page navigation via the document$ observable.
document$.subscribe(function () {
  document.querySelectorAll("article table:not([class])").forEach(function (table) {
    new Tablesort(table);
  });
});
