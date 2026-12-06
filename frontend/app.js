const main = document.querySelector("main");
const names = {popular: "Most rated", bayesian: "Bayesian rating", historical_activity: "Historical activity",
  content: "Content similarity", user_knn: "User neighbors", item_knn: "Item neighbors", svd: "Latent factors",
  hybrid: "Hybrid", legacy_genres: "Coursework genres", legacy_pearson: "Coursework Pearson",
  hybrid_mmr: "Hybrid + diversity", hybrid_without_collaborative: "Hybrid without CF",
  hybrid_without_content: "Hybrid without content", hybrid_popularity_heavy: "Popularity-heavy hybrid",
  novelty: "Novelty"};
const colors = ["#34464b", "#583938", "#354832", "#49405e", "#624d31", "#375053"];
let options;
let generation = 0;

function h(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attributes)) {
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (value !== undefined) node.setAttribute(key, value);
  }
  for (const child of children.flat(Infinity)) {
    if (child != null) node.append(child);
  }
  return node;
}

async function api(path, {method = "GET", data, signal} = {}) {
  const response = await fetch("/api" + path, {method, signal,
    headers: data === undefined ? undefined : {"Content-Type": "application/json"},
    body: data === undefined ? undefined : JSON.stringify(data)});
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error ?? "The request could not be completed.");
  return payload;
}

const query = values => new URLSearchParams(Object.entries(values)
  .filter(([, value]) => value !== "" && value !== undefined)).toString();
const list = (values = {}) => api("/movies?" + query(values));
const recommend = (data = {}) => api("/recommendations", {method: "POST", data});
const link = (film, label = film.title) => h("a", {href: "#movie/" + film.id}, label);
const format = (value, digits = 3) => value == null ? "Unavailable" : Number(value).toFixed(digits);
const labeled = (title, control) => h("label", {}, h("span", {}, title), control);
const button = (label, action, attrs = {}) => h("button", {type: "button", onclick: action, ...attrs}, label);
const empty = text => h("p", {class: "notice muted"}, text);
const message = (target, error) => target.replaceChildren(h("p", {class: "notice", role: "alert"}, error.message));
const select = (items, selected) => h("select", {}, items.map(([value, name]) =>
  h("option", {value, selected: value === selected ? "" : undefined}, name)));
const heading = (overline, title, caption) => h("div", {class: "page-title"},
  h("p", {class: "eyebrow"}, overline), h("h1", {}, title), h("p", {class: "muted"}, caption));
const section = (title, ...content) => h("section", {class: "section"}, h("h2", {}, title), content);

function artwork(movie) {
  const node = h("div", {class: "art", style: "--swatch:" + colors[movie.id % colors.length]},
    h("span", {"aria-hidden": "true"}, movie.title));
  if (movie.poster) {
    node.append(h("img", {src: movie.poster, alt: "", loading: "lazy", onerror: event => event.target.remove()}));
  }
  return node;
}

function card(movie, subtitle) {
  return h("article", {class: "card"}, link(movie, [
    artwork(movie), h("strong", {}, movie.title),
    h("span", {class: "summary"}, subtitle ?? [movie.year, movie.genres[0]].filter(Boolean).join(" / "))
  ]));
}

function gallery(rows, layout = "rail") {
  return rows.length ? h("div", {class: layout}, rows.map(item => card(item.movie ?? item))) :
    empty("No movies match this selection.");
}

function signals(entry) {
  const contributions = Object.entries(entry.signals ?? {}).sort((a,b) => b[1]-a[1]);
  return h("details", {}, h("summary", {}, "Score contributions"),
    h("ul", {}, contributions.map(([method,value]) => h("li", {},
      (names[method] ?? method) + " " + format(value)))));
}

async function discover() {
  const [popular, picks, profile] = await Promise.all([list({sort: "popular", limit: 16}), recommend(), api("/profile")]);
  const featured = popular.items[0];
  const art = h("div", {class: "hero-art", "aria-hidden": "true"});
  if (options.metadata_enabled && featured.tmdb) {
    api("/movies/" + featured.id).then(movie => {
      if (movie.backdrop) art.append(h("img", {src: movie.backdrop, alt: "", onerror: e => e.target.remove()}));
    }).catch(() => {});
  }
  const personal = Object.keys(profile.ratings).length || profile.genres.length || profile.favorites.length;
  const genreResult = h("div", {"aria-live": "polite"});
  let selection = 0;
  let active;
  const chips = h("div", {class: "chips"}, options.genres.map(genre => button(genre, async event => {
    const current = ++selection;
    if (active) active.setAttribute("aria-pressed", "false");
    active = event.currentTarget;
    active.setAttribute("aria-pressed", "true");
    genreResult.replaceChildren(h("div", {class: "skeleton", role: "status", "aria-label": "Loading films"}));
    try {
      const result = await list({genre, sort: "rating", limit: 12});
      if (current === selection) genreResult.replaceChildren(gallery(result.items));
    } catch (error) {
      if (current === selection) message(genreResult,error);
    }
  }, {"aria-pressed": "false"})));
  const page = h("div", {},
    h("section", {class: "hero"}, art, h("div", {class: "hero-copy"},
      h("p", {class: "eyebrow"}, "Featured from MovieLens"),
      h("h1", {}, featured.title),
      h("p", {class: "muted"}, [featured.year, ...featured.genres].filter(Boolean).join(" / ")),
      h("div", {class: "actions"}, h("a", {class: "primary", href: "#movie/" + featured.id}, "Explore film"),
        h("a", {href: "#library"}, personal ? "Edit your taste profile" : "Set up your taste profile")))),
    section(personal ? "Recommended for you" : "Start with audience favorites", gallery(picks.items)),
    section("Most rated", gallery(popular.items)),
    section("Explore by genre", chips, genreResult));
  chips.querySelector("button")?.click();
  return page;
}

function search() {
  const input = h("input", {type: "search", placeholder: "Try a film title", autocomplete: "off"});
  const suggestions = h("div", {class: "suggestions", "aria-label": "Matching titles"});
  const genre = select([["", "All genres"], ...options.genres.map(g => [g,g])], "");
  const from = h("input", {type: "number", min: 0, max: 9999, placeholder: "Any"});
  const until = h("input", {type: "number", min: 0, max: 9999, placeholder: "Any"});
  const rating = select([["", "Any"],["3","3+ stars"],["4","4+ stars"]], "");
  const sort = select([["relevance","Relevance"],["popular","Most rated"],["rating","Bayesian rating"],
    ["year","Newest"],["historical_activity","Historical activity"]], "relevance");
  const results = h("div", {});
  let timer, controller;
  async function load(page = 1, suggest = false) {
    controller?.abort();
    const current = new AbortController();
    controller = current;
    results.replaceChildren(h("div", {class:"skeleton", role:"status", "aria-label":"Searching"}));
    try {
      const data = await api("/movies?" + query({q: input.value, genre: genre.value, year_min: from.value,
        year_max: until.value, min_rating: rating.value, sort: sort.value, page}), {signal: current.signal});
      if (current.signal.aborted) return;
      suggestions.replaceChildren(...(suggest && input.value.trim() ? data.items.slice(0, 5).map(film =>
        link(film, [film.title, film.year].filter(Boolean).join(" / "))) : []));
      results.replaceChildren(h("p", {class:"muted"}, data.total + " films"), gallery(data.items, "grid"),
        h("div", {class:"pagination"}, button("Previous", () => load(page-1), {disabled:page===1?"":undefined}),
          h("span", {}, "Page " + page),
          button("Next", () => load(page+1), {disabled:page*data.limit>=data.total?"":undefined})));
    } catch (error) {
      if (error.name !== "AbortError") message(results,error);
    }
  }
  input.addEventListener("input", () => {
    clearTimeout(timer);
    controller?.abort();
    suggestions.replaceChildren();
    timer = setTimeout(() => load(1, true), 250);
  });
  input.addEventListener("keydown", event => {
    if (event.key === "Escape") suggestions.replaceChildren();
    if (event.key === "Enter") {clearTimeout(timer); load();}
  });
  for (const field of [genre,from,until,rating,sort]) field.addEventListener("change", () => {
    clearTimeout(timer);
    load();
  });
  load();
  return h("div", {}, heading("Catalog", "Find a film", options.tag_search ?
    "Search titles and MovieLens tags, or filter by genre and release year." : "Search titles, or filter by genre and release year."),
    h("div", {class:"filters"}, h("div", {class:"searchbox"}, labeled("Title search",input),suggestions),
      labeled("Genre",genre),labeled("From year",from),labeled("To year",until),
      labeled("Minimum rating",rating),labeled("Sort by",sort)), results);
}

async function details(id) {
  const [movie, matches, saved] = await Promise.all([api("/movies/"+id),api("/movies/"+id+"/similar"),api("/profile")]);
  let profile = saved;
  const notice = h("div", {role:"status"});
  const personal = h("div", {});
  const controls = h("div", {class:"actions"});
  async function update(data) {
    for (const control of controls.querySelectorAll("button,select")) control.disabled = true;
    try {
      profile = await api("/profile/movies/"+id, {method:"PATCH",data});
      notice.textContent = "Saved to your profile.";
      renderControls();
      personal.replaceChildren(gallery((await recommend({k:12})).items.filter(entry => entry.id !== Number(id))));
    } catch (error) {
      message(notice,error);
      renderControls();
    }
  }
  function renderControls() {
    const rating = select([["","Unrated"], ...Array.from({length:10}, (_,i) => [String((i+1)/2),
      String((i+1)/2)+" stars"])], String(profile.ratings[id] ?? ""));
    rating.addEventListener("change", () => update({rating:rating.value ? Number(rating.value) : null}));
    const favorite = profile.favorites.includes(Number(id));
    const watch = profile.watchlist.includes(Number(id));
    controls.replaceChildren(labeled("Your rating", rating),
      button(favorite ? "Remove favorite" : "Favorite", () => update({favorite:!favorite}), {"aria-pressed":String(favorite)}),
      button(watch ? "Remove from watchlist" : "Add to watchlist", () => update({watchlist:!watch}), {"aria-pressed":String(watch)}));
  }
  renderControls();
  recommend({k:12}).then(data => personal.replaceChildren(gallery(data.items.filter(entry => entry.id !== Number(id)))))
      .catch(error => message(personal,error));
  return h("div", {}, movie.backdrop ? h("img", {class:"backdrop", src:movie.backdrop, alt:"", onerror:e=>e.target.remove()}) : null,
    h("section", {class:"details"}, artwork(movie), h("div",{class:"section"},
      h("p",{class:"eyebrow"}, [movie.release_date || movie.year, ...movie.genres].filter(Boolean).join(" / ")),
      h("h1",{},movie.title), h("p",{class:"muted"}, movie.rating == null ? "Unrated on MovieLens" :
        format(movie.rating,2)+" / 5 from "+movie.rating_count+" MovieLens ratings"),
      movie.synopsis ? h("p",{},movie.synopsis) : null,
      movie.directors?.length ? h("p",{},"Directed by "+movie.directors.join(", ")) : null,
      movie.cast?.length ? h("p",{class:"muted"},"Cast: "+movie.cast.join(", ")) : null,
      movie.imdb ? h("a",{href:"https://www.imdb.com/title/"+movie.imdb+"/"},"IMDb details") : null,
      controls, notice)),
    section("Similar films", matches.items.length ? h("div",{class:"rail"}, matches.items.map(entry =>
      card(entry.movie, "Content cosine "+format(entry.score,2)))) : empty("There are no comparable metadata features.")),
    section("Your recommendations",personal));
}

async function library() {
  const profile = await api("/profile");
  const selected = new Set(profile.genres);
  const notice = h("div",{role:"status"});
  const chips = h("div",{class:"chips"},options.genres.map(genre => button(genre,event=>{
    if (selected.has(genre)) selected.delete(genre);
    else selected.add(genre);
    event.currentTarget.setAttribute("aria-pressed",String(selected.has(genre)));
  },{"aria-pressed":String(selected.has(genre))})));
  const groups = [
    ["Watchlist",profile.watchlist],["Favorites",profile.favorites],
    ["Rated films",Object.keys(profile.ratings).map(Number)]];
  const ids = [...new Set(groups.flatMap(group => group[1]))].slice(0, 150);
  const movies = new Map((await Promise.all(ids.map(id => api("/movies/"+id).catch(() => null))))
    .filter(Boolean).map(movie => [movie.id,movie]));
  return h("div",{},heading("Your library","Shape your recommendations","Choose genres and favorite or rate films to give the models a starting point."),
    h("section",{class:"panel section"},h("h2",{},"Favorite genres"),chips,
      h("div",{class:"actions"},button("Save preferences",async event=>{
        const target = event.currentTarget;
        target.disabled = true;
        try {
          await api("/profile/preferences",{method:"PUT",data:{genres:[...selected]}});
          notice.textContent = "Preferences saved.";
        } catch(error){message(notice,error);}
        finally {target.disabled = false;}
      },{class:"primary"}),h("a",{href:"#search"},"Find films to rate or favorite")),notice),
    groups.map(([title,items])=>section(title,items.length ?
      gallery(items.map(id=>movies.get(id)).filter(Boolean)) : empty("No films saved here yet."))));
}

function benchmark(report) {
  const data = Object.entries(report.test).sort((a,b) => b[1].ndcg-a[1].ndcg);
  const fields = [["precision","Precision"],["recall","Recall"],["ndcg","NDCG"],["map","MAP"],
    ["coverage","Coverage"],["diversity","Diversity"],["mean_train_count","Mean train count"],
    ["ranking_p95_ms","P95 ranking ms"]];
  const chart = h("div",{class:"section"},data.slice(0,6).map(([name,result])=>h("div",{class:"metric-bar"},
    names[name],h("meter",{min:0,max:Math.max(...data.map(x=>x[1].ndcg)),value:result.ndcg,
      "aria-label":names[name]+" NDCG"}),format(result.ndcg))));
  return section("Offline benchmark",
    h("p",{class:"muted"},"Observed results at K="+report.k+" on a global chronological test split. Ranking latency excludes model scoring and HTTP. Cohort metrics appear in the benchmark JSON."),
    chart,h("div",{class:"table-wrap"},h("table",{},h("thead",{},h("tr",{},h("th",{},"Algorithm"),
      fields.map(([,label])=>h("th",{},label)))),
    h("tbody",{},data.map(([name,result])=>h("tr",{},h("th",{scope:"row"},names[name]),
      fields.map(([field])=>h("td",{},format(result[field])))))))),
    h("a",{href:"/api/evaluation"},"View experiment JSON"));
}

function lab() {
  const methods = options.algorithms.map(method=>[method,names[method]]);
  const a = select(methods,"hybrid"), b = select(methods,"bayesian");
  const k = h("input",{type:"number",min:1,max:50,value:10});
  const diversity = h("input",{type:"range",min:0,max:1,step:.05,value:0});
  const novelty = h("input",{type:"range",min:0,max:1,step:.05,value:0});
  const cold = h("input",{type:"checkbox"});
  const weights = Object.entries(options.weights).map(([method,value])=>[method,
    h("input",{type:"number",min:0,max:100,step:.05,value})]);
  const results = h("div",{class:"lab-columns"});
  const evaluation = h("div",{});
  const form = h("form",{class:"panel section"});
  const submit = h("button",{class:"primary",type:"submit"},"Compare algorithms");
  async function compare() {
    submit.disabled = true;
    results.replaceChildren(h("div",{class:"skeleton",role:"status","aria-label":"Ranking films"}));
    const data = {k:Number(k.value),diversity:Number(diversity.value),novelty:Number(novelty.value),cold:cold.checked,
      weights:Object.fromEntries(weights.map(([name,control])=>[name,Number(control.value)]))};
    try {
      const response = await Promise.all([a.value,b.value].map(algorithm=>recommend({...data,algorithm})));
      results.replaceChildren(...response.map(result=>h("section",{class:"panel lab-side"},
        h("h2",{},names[result.algorithm]),h("p",{class:"muted"},
          result.rated_movies+" rated films / "+result.latency_ms+" ms server ranking"),
        result.items.map((entry,i)=>h("div",{class:"rank-row"},
          String(i+1),link(entry.movie),format(entry.score),signals(entry))),
        result.items.length ? null : empty("No eligible films."))));
    } catch(error){message(results,error);}
    finally{submit.disabled=false;}
  }
  form.addEventListener("submit",event=>{event.preventDefault(); compare();});
  form.append(h("div",{class:"filters"},labeled("Algorithm A",a),labeled("Algorithm B",b),labeled("Top K",k),
    labeled("Simulate new user",cold)),h("div",{class:"weight-controls"},labeled("Diversity",diversity),
    labeled("Novelty",novelty),weights.map(([method,control])=>labeled(names[method]+" weight",control))),
    h("div",{class:"actions"},submit,h("a",{href:"#search"},"Rate more films")));
  api("/evaluation").then(report=>evaluation.replaceChildren(benchmark(report)))
    .catch(error=>message(evaluation,error));
  compare();
  return h("div",{},heading("Model comparison","Recommendation Lab",
    "Compare real rankings for your profile. Scores describe this request; the offline benchmark measures held-out recommendations."),
    form,section("Live rankings",results),evaluation);
}


async function explorer() {
  const {routes} = await api("/schema");
  const picker = select(routes.map((entry,i) => [String(i), entry.method+" "+entry.path]), "0");
  const path = h("input",{value:routes[0].path});
  const payload = h("textarea",{rows:5,spellcheck:"false"},"{}");
  const schema = h("pre",{});
  const result = h("pre",{role:"status"});
  function update() {
    const endpoint = routes[Number(picker.value)];
    path.value = endpoint.path;
    schema.textContent = JSON.stringify(endpoint.input,null,2);
    payload.disabled = endpoint.method === "GET";
  }
  picker.addEventListener("change",update);
  update();
  const run = button("Send request",async event => {
    const target = event.currentTarget;
    const endpoint = routes[Number(picker.value)];
    if (!path.value.startsWith("/api/")) {
      result.textContent = "Enter a local API path beginning with /api/.";
      return;
    }
    target.disabled = true;
    try {
      const data = endpoint.method === "GET" ? undefined : JSON.parse(payload.value);
      result.textContent = JSON.stringify(await api(path.value.slice(4),{method:endpoint.method,data}),null,2);
    } catch (error) {
      result.textContent = error.message;
    } finally {target.disabled = false;}
  },{class:"primary"});
  return h("div",{},heading("Developer tools","API explorer","Inspect request schemas and send requests to this installation. Write methods update your local profile."),
    h("section",{class:"panel section"},labeled("Endpoint",picker),labeled("Request path / query",path),
      labeled("JSON body",payload),run,h("details",{},h("summary",{},"Request schema"),schema),
      h("h2",{},"Response"),result));
}

async function route() {
  const current = ++generation;
  const [page,id] = (location.hash.slice(1) || "discover").split("/");
  for (const anchor of document.querySelectorAll("nav a")) {
    if (anchor.getAttribute("href") === "#"+page) anchor.setAttribute("aria-current","page");
    else anchor.removeAttribute("aria-current");
  }
  main.replaceChildren(h("div",{class:"skeleton",role:"status","aria-label":"Loading page"}));
  try {
    options ??= await api("/options");
    const render = {discover,search,library,lab,api:explorer,movie:()=>details(id)}[page] ?? discover;
    const node = await render();
    if (current === generation) {
      main.replaceChildren(node);
      window.scrollTo(0,0);
    }
  } catch(error) {
    if (current === generation) message(main,error);
  }
}
window.addEventListener("hashchange", route);
route();
