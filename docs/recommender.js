/* The same four methods as film_model.py. tests/test_site.py compares the two. */
"use strict";

const FILMS = DATA.films.map(([id, title, other, year, genres, likes, imdb], index) => ({ id, title, other, year, genres, likes, imdb, index }));

function unpack([to, weight]) {
  const numbers = (text, kind) => new kind(Uint8Array.from(atob(text), (c) => c.charCodeAt(0)).buffer);
  const targets = numbers(to, Uint16Array), weights = numbers(weight, Int16Array), each = targets.length / FILMS.length;
  /* What liking a film adds to every film it links to. */
  return (film, visit) => {
    for (let k = film.index * each; k < (film.index + 1) * each; k += 1) if (weights[k]) visit(targets[k], weights[k] * DATA.step);
  };
}
const TASTE = unpack(DATA.taste), NEIGHBOURS = unpack(DATA.neighbours);

const fame = FILMS.map((f) => Math.log(f.likes));
const deviation = (values) => {
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  return Math.sqrt(values.reduce((a, v) => a + (v - mean) ** 2, 0) / values.length);
};
const FAME_SPREAD = deviation(fame);

function genreMatch(a, b) {
  if (a === b || !a.genres.length || !b.genres.length) return 0;
  return a.genres.filter((g) => b.genres.includes(g)).length / Math.sqrt(a.genres.length * b.genres.length);
}

/* What one liked film adds to each film. The taste model leans on plain neighbours while the list is short. */
function addParts(film, method, known, scores) {
  if (method === "genres") FILMS.forEach((f) => { scores[f.index] += genreMatch(film, f); });
  if (method === "taste") TASTE(film, (i, weight) => { scores[i] += weight; });
  const share = method === "neighbours" ? 1 : method === "taste" ? DATA.blend / known ** 2 : 0;
  if (share) NEIGHBOURS(film, (i, weight) => { scores[i] += share * weight; });
  return scores;
}

function scoreAll(liked, method, lesserKnown = 0) {
  const scores = liked.length && method !== "popular"
    ? liked.reduce((sum, film) => addParts(film, method, liked.length, sum), new Array(FILMS.length).fill(0)) : fame;
  const spread = deviation(scores) || 1;
  return scores.map((s, i) => s / spread - (lesserKnown * fame[i]) / FAME_SPREAD);
}

function recommend(liked, method, { count = 10, lesserKnown = 0, genre, since = 0, hidden = [] } = {}) {
  const scores = scoreAll(liked, method, lesserKnown), skip = new Set([...liked, ...hidden]);
  return FILMS.filter((f) => !skip.has(f) && f.year >= since && (genre === undefined || f.genres.includes(genre)))
    .sort((a, b) => scores[b.index] - scores[a.index] || b.likes - a.likes || a.id - b.id)
    .slice(0, count);
}

/* A score is a sum with one part per liked film, so the largest part is the real reason. */
function reasons(liked, picks) {
  const parts = liked.map((film) => addParts(film, "taste", liked.length, new Array(FILMS.length).fill(0)));
  return picks.map((pick) => {
    let best = -1;
    parts.forEach((part, i) => { if (part[pick.index] > (best < 0 ? 0 : parts[best][pick.index])) best = i; });
    return best < 0 ? null : liked[best];
  });
}

function similarTo(film, count = 6) {
  const found = [];
  NEIGHBOURS(film, (i, weight) => found.push([FILMS[i], weight]));
  return found.sort((a, b) => b[1] - a[1]).slice(0, count).map(([f]) => f);
}
