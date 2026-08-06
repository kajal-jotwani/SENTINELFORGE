// Formats textstats output for the nightly corpus report.

const DEFAULT_COLUMN_WIDTH = 24;

function padRight(value, width) {
  const text = String(value);
  return text.length >= width ? text : text + " ".repeat(width - text.length);
}

function formatFrequencyTable(frequencies, limit = 10) {
  if (!frequencies || Object.keys(frequencies).length === 0) {
    throw new Error("frequencies must not be empty");
  }

  const rows = Object.entries(frequencies)
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .slice(0, limit);

  const header = padRight("word", DEFAULT_COLUMN_WIDTH) + "count";
  const body = rows.map(([word, count]) => padRight(word, DEFAULT_COLUMN_WIDTH) + count);

  return [header, "-".repeat(DEFAULT_COLUMN_WIDTH + 5), ...body].join("\n");
}

function summarise(frequencies) {
  const total = Object.values(frequencies).reduce((sum, count) => sum + count, 0);
  const distinct = Object.keys(frequencies).length;
  return { total, distinct };
}

module.exports = { formatFrequencyTable, summarise };
