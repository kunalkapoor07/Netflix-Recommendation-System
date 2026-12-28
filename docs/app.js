"use strict";

const $ = (id) => document.getElementById(id);
const byId = new Map(FILMS.map((f) => [f.id, f]));
const LAST_YEAR = Math.max(...FILMS.map((f) => f.year));
const EXAMPLE = [1, 4886, 4306]; // Toy Story, Monsters, Inc. and Shrek
const METHOD_NAMES = { taste: "Taste model", neighbours: "Liked by the same people", genres: "Same genres", popular: "Most popular" };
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
const STORE = "hidden-films";
let liked = [], hidden = [], example = false;
try { hidden = JSON.parse(localStorage.getItem(STORE) || "[]").map((id) => byId.get(id)).filter(Boolean); } catch { /* storage is off, so hidden films last until the page closes */ }
function hide(films) {
  hidden = films;
  try { localStorage.setItem(STORE, JSON.stringify(films.map((f) => f.id))); } catch { /* as above */ }
}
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
  hide(hidden.filter((f) => f !== film));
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

  const options = { lesserKnown: Number($("lesser").value), genre: $("genre").value === "" ? undefined : Number($("genre").value),
    since: Number($("since").value), hidden };
  const picks = recommend(liked, "taste", options);
  const why = reasons(liked, picks);
  $("picks-title").textContent = liked.length ? "Recommended for you" : "Most popular films";
  $("results").replaceChildren(...picks.map((film, i) => el("li", {},
    el("div", {}, titleButton(film), el("p", {}, facts(film)),
      why[i] ? el("p", { class: "why" }, "Because you like ", el("strong", {}, why[i].title)) : null),
    el("div", { class: "act" },
      el("button", { type: "button", "aria-label": `Add ${film.title} to films you like`, onclick: () => add(film) }, "I like this"),
      el("button", { type: "button", class: "quiet", "aria-label": `Hide ${film.title}`, onclick: () => { hide([...hidden, film]); draw(); } }, "Hide")))));
  if (!picks.length) $("results").append(el("li", {}, "No films match. Choose another genre or an earlier year."));
  $("hidden-note").hidden = !hidden.length;
  $("hidden-note").firstElementChild.textContent = `${hidden.length} ${hidden.length === 1 ? "film is" : "films are"} hidden.`;
  $("status").textContent = picks.length ? `First suggestion: ${picks[0].title}` : "No films match";

  $("columns").replaceChildren(...Object.entries(METHOD_NAMES).map(([method, name]) => el("section", {},
    el("h3", {}, name), el("ol", {}, ...recommend(liked, method, { ...options, count: 8, lesserKnown: method === "taste" ? options.lesserKnown : 0 })
      .map((film) => el("li", {}, titleButton(film), el("small", {}, String(film.year))))))));
}

/* ---------- Search ---------- */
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
  if (words.length && !matches.length) $("matches").append(el("li", { class: "none" }, `No match. The list has ${FILMS.length.toLocaleString("en")} films, up to ${LAST_YEAR}.`));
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
  $("film-facts").textContent = `${film.other ? `${film.other}. ` : ""}${film.year}. ${film.genres.map(genreName).join(", ")}. Liked by ${film.likes.toLocaleString("en")} people.`;
  $("film-imdb").href = `https://www.imdb.com/title/tt${String(film.imdb).padStart(7, "0")}/`;
  $("film-similar").replaceChildren(...similarTo(film).map((f) => el("li", {}, titleButton(f), ` ${f.year}`)));
  $("film-add").textContent = liked.includes(film) ? "Remove from films I like" : "I like this";
  if (!$("film").open) $("film").showModal();
}
$("film-add").addEventListener("click", () => {
  if (liked.includes(opened)) { liked = liked.filter((f) => f !== opened); changed(); } else add(opened);
  $("film").close();
});

/* ---------- Bring your own history ---------- */
let found = [];
$("import").addEventListener("click", () => { $("file").value = ""; $("file").click(); });
$("file").addEventListener("change", async () => {
  const file = $("file").files[0];
  if (!file) return;
  found = [];
  try {
    const { source, read, films } = readHistory(await file.text());
    found = films.sort((a, b) => Boolean(b.liked) - Boolean(a.liked) || b.film.likes - a.film.likes);
    const rated = found.some((f) => f.liked !== null);
    $("import-note").textContent = !found.length ? `None of the ${read} rows in this file match a film in the list.`
      : `${found.length} of ${read} rows from ${source} match a film here. ${rated ? "Films you gave 4 or 5 stars are ticked." : "This file has no ratings, so tick the ones you liked."} The rest will be hidden, because you have seen them.`;
  } catch (error) {
    $("import-note").textContent = error.message;
  }
  $("import-list").replaceChildren(...found.map(({ film, liked: yes }, i) => {
    const box = el("input", { type: "checkbox", id: `found-${i}` });
    box.checked = Boolean(yes);
    return el("li", {}, box, el("label", { for: `found-${i}` }, `${film.title} `, el("small", {}, String(film.year))));
  }));
  $("import-use").hidden = !found.length;
  $("history").showModal();
});
$("import-use").addEventListener("click", () => {
  const ticked = found.filter((_, i) => $(`found-${i}`).checked).map((f) => f.film);
  const seen = found.map((f) => f.film).filter((film) => !ticked.includes(film));
  liked = [...new Set([...(example ? [] : liked), ...ticked])];
  hide([...new Set([...hidden, ...seen])].filter((film) => !liked.includes(film)));
  $("history").close();
  changed();
});

/* ---------- Page ---------- */
DATA.genres.map((_, i) => i).filter((i) => DATA.genres[i] !== "IMAX").forEach((i) => $("genre").append(el("option", { value: i }, genreName(i))));
["genre", "since", "lesser"].forEach((id) => $(id).addEventListener("input", draw));
$("clear").addEventListener("click", () => { liked = []; changed(); $("search").focus(); });
$("unhide").addEventListener("click", () => { hide([]); draw(); });
[2020, 2015, 2010, 2000, 1990, 1980].forEach((year) => $("since").append(el("option", { value: year }, `${year} or later`)));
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
$("proof-lead").textContent = `For ${R.test_people.toLocaleString("en")} people the models had never seen, the taste model found ${R.methods.taste.hits_in_10} later likes in every 10 suggestions. Suggesting the most popular films found ${R.methods.popular.hits_in_10}.`;
$("proof-table").replaceChildren(
  el("thead", {}, el("tr", {}, ...["Method", "Later likes found in 10", "Ranking score (NDCG@10)", "Suggestions from the 100 best-known films"].map((h) => el("th", { scope: "col" }, h)))),
  el("tbody", {}, ...Object.entries(METHOD_NAMES).map(([key, name]) => {
    const m = R.methods[key];
    const bar = el("i"); bar.style.width = `${(m.hits_in_10 / 2.5) * 100}%`;
    return el("tr", {}, el("th", { scope: "row" }, name), el("td", { class: "bar" }, el("b", {}, m.hits_in_10.toFixed(2)), el("span", {}, bar)),
      el("td", {}, m.ndcg.toFixed(3)), el("td", {}, share(m.from_top_100)));
  })));
const slide = R.lesser_known, high = slide.find((s) => s.lesser_known === 0.75);
$("proof-slider").textContent = `Moving the less-known setting to three quarters cut suggestions from the 100 best-known films from ${share(slide[0].from_top_100)} to ${share(high.from_top_100)}, and still found ${high.hits_in_10} later likes in 10.`;

const small = R.learning[0], one = R.few_films[0], five = R.few_films[2];
$("proof-size").textContent = `More people helped. The same method found ${small.hits_in_10} later likes in 10 after learning from ${small.people} people, and ${R.methods.taste.hits_in_10} after learning from ${R.train_people.toLocaleString("en")}.`;
$("proof-few").textContent = `Naming more films helps too: ${one.taste.hits_in_10} later likes in 10 from one film, ${five.taste.hits_in_10} from five. With one film it does no better than the neighbours method.`;

window.addEventListener("hashchange", () => { readAddress(); draw(); });
readAddress();
draw();
