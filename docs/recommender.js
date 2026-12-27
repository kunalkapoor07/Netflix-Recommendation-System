/* The same four methods as film_model.py. tests/test_site.py compares the two. */
"use strict";

const FILMS = DATA.films.map(([id, title, other, year, genres, likes, factors, near], index) => ({
  id, title, other, year, genres, likes, index,
  factors: factors.map((v) => v / 1000),
  near: new Map(Array.from({ length: near.length / 2 }, (_, i) => [near[i * 2], near[i * 2 + 1] / 1000])),
}));
const SIZE = FILMS[0].factors.length;
const dot = (a, b) => a.reduce((sum, v, i) => sum + v * b[i], 0);
const fame = FILMS.map((f) => Math.log(f.likes));
const deviation = (values) => {
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  return Math.sqrt(values.reduce((a, v) => a + (v - mean) ** 2, 0) / values.length);
};
const FAME_SPREAD = deviation(fame);
const GRAM = Array.from({ length: SIZE }, (_, a) => Array.from({ length: SIZE }, (_, b) =>
  FILMS.reduce((sum, f) => sum + f.factors[a] * f.factors[b], 0)));

/* Gaussian elimination with row swaps. The matrix is small (24 by 24). */
function solve(matrix, right) {
  const rows = matrix.map((row, i) => [...row, right[i]]);
  for (let c = 0; c < rows.length; c += 1) {
    let best = c;
    for (let r = c + 1; r < rows.length; r += 1) if (Math.abs(rows[r][c]) > Math.abs(rows[best][c])) best = r;
    [rows[c], rows[best]] = [rows[best], rows[c]];
    for (let r = c + 1; r < rows.length; r += 1) {
      const share = rows[r][c] / rows[c][c];
      for (let k = c; k <= rows.length; k += 1) rows[r][k] -= share * rows[c][k];
    }
  }
  const answer = new Array(rows.length).fill(0);
  for (let r = rows.length - 1; r >= 0; r -= 1) {
    let left = rows[r][rows.length];
    for (let k = r + 1; k < rows.length; k += 1) left -= rows[r][k] * answer[k];
    answer[r] = left / rows[r][r];
  }
  return answer;
}

function visitorMatrix(liked) {
  return GRAM.map((row, a) => row.map((value, b) => value + (a === b ? DATA.penalty : 0)
    + DATA.weight * liked.reduce((sum, f) => sum + f.factors[a] * f.factors[b], 0)));
}

function genreMatch(a, b) {
  if (!a.genres.length || !b.genres.length) return 0;
  return a.genres.filter((g) => b.genres.includes(g)).length / Math.sqrt(a.genres.length * b.genres.length);
}

function scoreAll(liked, method, lesserKnown = 0) {
  let scores = fame;
  if (liked.length && method === "neighbours") {
    scores = FILMS.map((f) => liked.reduce((sum, l) => sum + (f.near.get(l.index) || 0), 0));
  } else if (liked.length && method === "genres") {
    scores = FILMS.map((f) => liked.reduce((sum, l) => sum + genreMatch(f, l), 0));
  } else if (liked.length && method === "factors") {
    const total = Array.from({ length: SIZE }, (_, k) => (1 + DATA.weight) * liked.reduce((sum, f) => sum + f.factors[k], 0));
    const taste = solve(visitorMatrix(liked), total);
    scores = FILMS.map((f) => dot(f.factors, taste));
  }
  const spread = deviation(scores) || 1;
  return scores.map((s, i) => s / spread - (lesserKnown * fame[i]) / FAME_SPREAD);
}

function recommend(liked, method, { count = 10, lesserKnown = 0, genre, hidden = [] } = {}) {
  const scores = scoreAll(liked, method, lesserKnown);
  return FILMS.filter((f) => !liked.includes(f) && !hidden.includes(f) && (genre === undefined || f.genres.includes(genre)))
    .sort((a, b) => scores[b.index] - scores[a.index] || b.likes - a.likes || a.id - b.id)
    .slice(0, count);
}

/* The taste score is a sum with one part per liked film, so the largest part is the real reason. */
function reasons(liked, picks) {
  if (!liked.length) return picks.map(() => null);
  const matrix = visitorMatrix(liked);
  return picks.map((pick) => {
    const direction = solve(matrix, pick.factors);
    const parts = liked.map((film) => ({ film, part: dot(direction, film.factors) }));
    const best = parts.reduce((a, b) => (b.part > a.part ? b : a));
    return best.part > 0 ? best.film : null;
  });
}

function similarTo(film, count = 6) {
  return [...film.near].sort((a, b) => b[1] - a[1]).slice(0, count).map(([index]) => FILMS[index]);
}
