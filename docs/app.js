"use strict";

const $ = (id) => document.getElementById(id);
const byId = new Map(FILMS.map((f) => [f.id, f]));
const EXAMPLE = [1, 4886, 4306]; // Toy Story, Monsters, Inc. and Shrek
const METHOD_NAMES = { factors: "Taste model", neighbours: "Liked by the same people", genres: "Same genres", popular: "Most popular" };
const genreName = (g) => (DATA.genres[g] === "Children" ? "Children's" : DATA.genres[g]);
const facts = (f) => [f.year, f.genres.slice(0, 3).map(genreName).join(", ")].filter(Boolean).join(" · ");

function el(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    if (name === "class") node.className = value;
    else if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else node.setAttribute(name, value);
  }
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}

/* ---------- State, kept in the address ---------- */
let liked = [], hidden = [], example = false;
function readAddress() {
  const match = /^#likes=([\d,]*)$/.exec(location.hash);
  example = !match;
  liked = (match ? match[1].split(",").map(Number) : EXAMPLE).map((id) => byId.get(id)).filter(Boolean);
}
function changed() {
  example = false;
  history.replaceState(null, "", `#likes=${liked.map((f) => f.id).join(",")}`);
  draw();
}
function add(film) {
  if (example) liked = [];
  if (!liked.includes(film)) liked.push(film);
  hidden = hidden.filter((f) => f !== film);
  changed();
}

/* ---------- Drawing ---------- */
const titleButton = (film) => el("button", { type: "button", class: "title", onclick: () => openFilm(film) }, film.title);

function draw() {
  $("liked").replaceChildren(...liked.map((film) => el("li", {},
    el("span", {}, el("strong", {}, film.title), ` ${film.year}`),
    el("button", { type: "button", "aria-label": `Remove ${film.title}`, onclick: () => { liked = liked.filter((f) => f !== film); changed(); $("search").focus(); } }, "×"))));
  $("liked-note").textContent = example ? "This is an example. Add a film to start your own list."
    : liked.length ? liked.length < 3 ? "Three or more films give better results." : "" : "Add a film you like. Until then you see the most popular films.";
  $("clear").hidden = !liked.length;

  const options = { lesserKnown: Number($("lesser").value), genre: $("genre").value === "" ? undefined : Number($("genre").value), hidden };
  const picks = recommend(liked, "factors", options);
  const why = reasons(liked, picks);
  $("picks-title").textContent = liked.length ? "Recommended for you" : "Most popular films";
  $("results").replaceChildren(...picks.map((film, i) => el("li", {},
    el("div", {}, titleButton(film), el("p", {}, facts(film)),
      why[i] ? el("p", { class: "why" }, "Because you like ", el("strong", {}, why[i].title)) : null),
    el("div", { class: "act" },
      el("button", { type: "button", "aria-label": `Add ${film.title} to films you like`, onclick: () => add(film) }, "I like this"),
      el("button", { type: "button", class: "quiet", "aria-label": `Hide ${film.title}`, onclick: () => { hidden.push(film); draw(); } }, "Hide")))));
  if (!picks.length) $("results").append(el("li", {}, "No films match. Choose another genre."));
  $("hidden-note").hidden = !hidden.length;
  $("hidden-note").firstElementChild.textContent = `${hidden.length} hidden.`;
  $("status").textContent = picks.length ? `First suggestion: ${picks[0].title}` : "No films match";

  $("columns").replaceChildren(...Object.entries(METHOD_NAMES).map(([method, name]) => el("section", {},
    el("h3", {}, name), el("ol", {}, ...recommend(liked, method, { ...options, count: 8, lesserKnown: method === "factors" ? options.lesserKnown : 0 })
      .map((film) => el("li", {}, titleButton(film), el("small", {}, String(film.year))))))));
}

/* ---------- Search ---------- */
const plain = (text) => text.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
const INDEX = FILMS.map((film) => ({ film, title: plain(film.title), all: plain(`${film.title} ${film.other} ${film.year}`) }));
let matches = [], active = -1;
function showMatches() {
  const words = plain($("search").value).split(/\s+/).filter(Boolean);
  const first = words.join(" ");
  matches = !words.length ? [] : INDEX.filter((x) => words.every((w) => x.all.includes(w)) && !(liked.includes(x.film) && !example))
    .sort((a, b) => b.title.startsWith(first) - a.title.startsWith(first) || b.film.likes - a.film.likes).slice(0, 7).map((x) => x.film);
  active = matches.length ? 0 : -1;
  $("matches").replaceChildren(...matches.map((film, i) => el("li", { role: "option", id: `match-${i}`, "aria-selected": String(i === active),
    onpointerdown: (event) => { event.preventDefault(); choose(film); } }, film.title, el("small", {}, ` ${film.year}`))));
  if (words.length && !matches.length) $("matches").append(el("li", { class: "none" }, "No match. The list has about 2,000 films up to 2018."));
  $("matches").hidden = !words.length;
  $("search").setAttribute("aria-expanded", String(Boolean(words.length)));
  mark();
}
function mark() {
  [...$("matches").children].forEach((li, i) => li.setAttribute("aria-selected", String(i === active)));
  if (active >= 0) $("search").setAttribute("aria-activedescendant", `match-${active}`);
  else $("search").removeAttribute("aria-activedescendant");
}
function choose(film) {
  $("search").value = "";
  add(film);
  showMatches();
}
$("search").addEventListener("input", showMatches);
$("search").addEventListener("blur", () => { $("matches").hidden = true; $("search").setAttribute("aria-expanded", "false"); });
$("search").addEventListener("focus", showMatches);
$("search").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && matches[active]) { event.preventDefault(); choose(matches[active]); }
  else if (event.key === "Escape") { $("search").value = ""; showMatches(); }
  else if ((event.key === "ArrowDown" || event.key === "ArrowUp") && matches.length) {
    event.preventDefault();
    active = (active + (event.key === "ArrowDown" ? 1 : -1) + matches.length) % matches.length;
    mark();
  }
});

/* ---------- Film details ---------- */
let opened;
function openFilm(film) {
  opened = film;
  $("film-title").textContent = film.title;
  $("film-facts").textContent = `${film.other ? `${film.other}. ` : ""}${film.year}. ${film.genres.map(genreName).join(", ")}. Liked by ${film.likes} of ${DATA.people} people.`;
  $("film-similar").replaceChildren(...similarTo(film).map((f) => el("li", {}, titleButton(f), ` ${f.year}`)));
  $("film-add").textContent = liked.includes(film) ? "Remove from films I like" : "I like this";
  if (!$("film").open) $("film").showModal();
}
$("film-add").addEventListener("click", () => {
  if (liked.includes(opened)) { liked = liked.filter((f) => f !== opened); changed(); } else add(opened);
  $("film").close();
});

/* ---------- Page ---------- */
DATA.genres.map((_, i) => i).filter((i) => DATA.genres[i] !== "IMAX").forEach((i) => $("genre").append(el("option", { value: i }, genreName(i))));
["genre", "lesser"].forEach((id) => $(id).addEventListener("input", draw));
$("clear").addEventListener("click", () => { liked = []; changed(); $("search").focus(); });
$("unhide").addEventListener("click", () => { hidden = []; draw(); });
const tabs = [$("tab-picks"), $("tab-compare")];
tabs.forEach((tab, i) => {
  const open = (target) => tabs.forEach((t) => {
    t.setAttribute("aria-selected", String(t === target));
    t.tabIndex = t === target ? 0 : -1;
    $(t.getAttribute("aria-controls")).hidden = t !== target;
  });
  tab.addEventListener("click", () => open(tab));
  tab.addEventListener("keydown", (event) => {
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") { open(tabs[1 - i]); tabs[1 - i].focus(); }
  });
});

const R = DATA.results;
const share = (v) => `${Math.round(v * 100)}%`;
$("proof-lead").textContent = `For ${R.test_people} people the models had never seen, the taste model found ${R.methods.factors.hits_in_10} later likes in every 10 suggestions. Suggesting the most popular films found ${R.methods.popular.hits_in_10}.`;
$("proof-table").replaceChildren(
  el("thead", {}, el("tr", {}, ...["Method", "Later likes found in 10", "Ranking score (NDCG@10)", "Suggestions from the 100 best-known films"].map((h) => el("th", { scope: "col" }, h)))),
  el("tbody", {}, ...Object.entries(METHOD_NAMES).map(([key, name]) => {
    const m = R.methods[key];
    const bar = el("i"); bar.style.width = `${(m.hits_in_10 / 2) * 100}%`;
    return el("tr", {}, el("th", { scope: "row" }, name), el("td", { class: "bar" }, el("b", {}, m.hits_in_10.toFixed(2)), el("span", {}, bar)),
      el("td", {}, m.ndcg.toFixed(3)), el("td", {}, share(m.from_top_100)));
  })));
const slide = R.lesser_known, high = slide.find((s) => s.lesser_known === 0.75);
$("proof-slider").textContent = `Moving the less-known setting to three quarters cut suggestions from the 100 best-known films from ${share(slide[0].from_top_100)} to ${share(high.from_top_100)}, and still found ${high.hits_in_10} later likes in 10.`;

window.addEventListener("hashchange", () => { readAddress(); draw(); });
readAddress();
draw();
