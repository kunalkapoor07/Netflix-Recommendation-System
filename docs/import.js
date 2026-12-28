/* Read a viewing history from Netflix, or ratings from Letterboxd or IMDb. The file never leaves the browser. */
"use strict";

const plain = (text) => text.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
const key = (text) => plain(text).replace(/&/g, "and").replace(/[^\p{L}\p{N}]+/gu, " ").trim();

function readCsv(text) {
  const rows = [[""]];
  let quoted = false;
  for (let i = 0; i < text.length; i += 1) {
    const c = text[i], row = rows.at(-1);
    if (quoted) {
      if (c !== '"') row[row.length - 1] += c;
      else if (text[i + 1] === '"') { row[row.length - 1] += c; i += 1; } else quoted = false;
    } else if (c === '"') quoted = true;
    else if (c === ",") row.push("");
    else if (c === "\n") rows.push([""]);
    else if (c !== "\r") row[row.length - 1] += c;
  }
  return rows.filter((row) => row.some(Boolean));
}

const TITLES = new Map();
FILMS.forEach((film) => [film.title, ...film.other.split("; ")].filter(Boolean).forEach((name) => {
  if (!TITLES.has(key(name))) TITLES.set(key(name), new Set());
  TITLES.get(key(name)).add(film);
}));

/* Returns { source, read, films: [{ film, liked }] }. liked is null when the file has no ratings. */
function readHistory(text) {
  const [head = [], ...rows] = readCsv(text.replace(/^\ufeff/, ""));
  const column = (...names) => head.findIndex((h) => names.includes(h.trim().toLowerCase()));
  const title = column("title", "name"), year = column("year"), stars = column("rating"), points = column("your rating");
  if (title < 0) throw new Error("This file has no Title or Name column. Choose the CSV file from Netflix, Letterboxd or IMDb.");
  const found = new Map();
  for (const row of rows) {
    const choices = [...(TITLES.get(key(row[title] || "")) || [])];
    const near = year >= 0 && row[year] ? choices.filter((f) => Math.abs(f.year - Number(row[year])) <= 1) : choices;
    if (!near.length) continue;
    const film = near.reduce((a, b) => (b.likes > a.likes ? b : a));
    const rated = points >= 0 ? Number(row[points]) / 2 : stars >= 0 ? Number(row[stars]) : 0;
    found.set(film, rated ? rated >= 4 : found.get(film) ?? null);
  }
  const source = points >= 0 ? "IMDb" : stars >= 0 || column("letterboxd uri") >= 0 ? "Letterboxd" : "Netflix";
  return { source, read: rows.length, films: [...found].map(([film, liked]) => ({ film, liked })) };
}
