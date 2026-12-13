// Crystal scores the report. Only the optional live trial calls the local server.
const $ = id => document.getElementById(id);
const {deals, releases} = report;
const saved = new Set();
const money = value => "$" + value.toLocaleString("en-US");
const sum = rows => rows.reduce((total, d) => total + d.arr, 0);
const nameOf = label => releases[label]?.name ?? "Other";
const countOf = n => n === 1 ? "1 deal" : n + " deals";
let release = Object.keys(releases)[0];
let view = "Matches";
let selected;

function element(tag, text, className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = className;
  return node;
}

function icon(id) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  use.setAttribute("href", "#" + id);
  svg.setAttribute("aria-hidden", "true");
  svg.append(use);
  return svg;
}

function phrase(d) {
  return d.note.toLowerCase().includes(nameOf(release).toLowerCase());
}

function comparison(matches, literal) {
  const total = sum(matches);
  const baseline = sum(literal);
  const max = Math.max(total, baseline, 1);
  $("total").textContent = $("model").textContent = money(total);
  $("summary").textContent = countOf(matches.length) + " to review · " + deals.length + " eligible";
  $("baseline").textContent = money(baseline);
  $("modelBar").style.width = (100 * total / max) + "%";
  $("baselineBar").style.width = (100 * baseline / max) + "%";
  const extra = matches.filter(d => !phrase(d));
  $("lift").replaceChildren(element("strong", money(sum(extra))),
    " across " + countOf(extra.length) + " without the exact phrase");
}

function drawList(rows) {
  const list = $("list");
  list.replaceChildren();
  if (!rows.length) {
    list.append(element("p", view === "Shortlist" ? "Add a match to build your shortlist." :
      "No deals in this view. Try another release or review all notes.", "placeholder"));
  }
  for (const d of rows) {
    const button = element("button", "", "row");
    button.setAttribute("aria-pressed", d === selected);
    const identity = element("span", "", "identity");
    const initials = d.account.split(/\s+/).filter(s => s !== "&").slice(0, 2).map(s => Array.from(s)[0]).join("");
    const avatar = element("span", initials.toUpperCase(), "avatar");
    avatar.setAttribute("aria-hidden", "true");
    const info = element("span", "");
    const name = element("b", d.account);
    if (saved.has(d)) {
      name.append(icon("check"));
      button.setAttribute("aria-description", "Shortlisted");
    }
    info.append(name, element("small", d.owner));
    identity.append(avatar, info);
    const why = d.reason || (view === "Shortlist" || view === "All notes" ? nameOf(d.label) :
      d.label !== release ? "Other release" : phrase(d) ? "Exact phrase" : "Model only");
    const match = element("span", why, d.reason ? "held" : why === "Model only" ? "additional" : "");
    button.append(identity, match, element("b", money(d.arr)), icon("chevron"));
    button.onclick = () => {
      for (const row of list.children) row.setAttribute("aria-pressed", row === button);
      selected = d;
      showDeal();
      if (window.matchMedia("(max-width: 850px)").matches) {
        $("detail").focus({preventScroll: true});
        $("detail").scrollIntoView({block: "start"});
      }
    };
    list.append(button);
  }
}

function evidence(d) {
  return "Top labels in order · " + nameOf(d.label) + ", " + nameOf(d.runnerUp) +
    ". Margin " + d.margin + " · Novelty " + d.novelty + " · Cosine similarity " + d.cosine + ".";
}

function showDeal() {
  const d = selected;
  $("empty").hidden = !!d;
  $("selected").hidden = !d;
  if (!d) return;
  $("metadata").textContent = [d.id, d.owner, money(d.arr) + " ARR"].join("  ·  ");
  $("account").textContent = d.account;
  $("note").textContent = "“" + d.note + "”";
  $("tag").textContent = nameOf(d.exampleLabel);
  $("example").textContent = d.example;
  $("scores").textContent = evidence(d);
  $("impact").textContent = "Remove the closest example and the leading label " +
    (d.withoutExample === d.label ? "stays " : "changes to ") + nameOf(d.withoutExample) +
    ". This check compares rankings before the review rules.";
  const different = view !== "Shortlist" && d.label !== release;
  $("hold").textContent = d.reason ? "Held back · " + d.reason + ". Excluded from the shortlist." :
    different ? "Switch to " + nameOf(d.label) + " to review this match." : "";
  $("actions").hidden = !!d.reason || different;
  $("save").replaceChildren(saved.has(d) ? icon("check") : icon("plus"),
    saved.has(d) ? "Remove from shortlist" : "Add to shortlist");
}

function render(reset = false) {
  const matches = deals.filter(d => !d.reason && d.label === release);
  const literal = deals.filter(phrase);
  const groups = {"Matches": matches, "Exact phrase": literal, "All notes": deals,
    "Shortlist": deals.filter(d => saved.has(d))};
  comparison(matches, literal);
  for (const button of $("releases").children) {
    button.setAttribute("aria-pressed", button.value === release);
  }
  for (const [key, rows] of Object.entries(groups)) {
    let button = $("view-" + key.replace(" ", "-"));
    if (!button) {
      button = element("button", key);
      button.id = "view-" + key.replace(" ", "-");
      button.append(element("span", ""));
      button.onclick = () => { view = key; render(true); };
      $("views").append(button);
    }
    button.setAttribute("aria-pressed", view === key);
    button.lastChild.textContent = rows.length;
  }
  $("count").textContent = saved.size;
  $("export").disabled = !saved.size;
  if (reset || !groups[view].includes(selected)) {
    selected = groups[view][0];
    $("list").scrollTop = 0;
  }
  drawList(groups[view]);
  showDeal();
}

function draft(d) {
  return "Subject: " + nameOf(d.label) + " is now available\n\nHi " + d.account +
    " team,\n\n" + releases[d.label].update +
    " Would it be useful to revisit your requirements in a short walkthrough?\n\n" + d.owner;
}

function csvCell(value) {
  // Quote CSV metacharacters and neutralize spreadsheet formula prefixes.
  const text = String(value).replace(/^(?=\s*[=+@-])/, "'").replaceAll('"', '""');
  return '"' + text + '"';
}

function exportList() {
  const rows = [["id", "account", "owner", "arr_usd", "release", "draft"]];
  for (const d of deals) {
    if (saved.has(d)) rows.push([d.id, d.account, d.owner, d.arr, nameOf(d.label), draft(d)]);
  }
  const csv = rows.map(row => row.map(csvCell).join(",")).join("\r\n");
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([csv], {type: "text/csv;charset=utf-8"}));
  link.download = "deal-recall-shortlist.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

if (report.live) {
  $("tryNote").hidden = false;
  $("tryNote").onclick = () => $("trial").showModal();
  $("trialNote").oninput = () => $("result").replaceChildren();
  $("score").onclick = async () => {
    const note = $("trialNote").value.trim();
    const result = $("result");
    if (!note) {
      result.textContent = "Enter a note to score.";
      return;
    }
    $("score").disabled = $("trialNote").readOnly = true;
    try {
      const response = await fetch("/score", {method: "POST", body: note});
      if (!response.ok) throw new Error("Scoring failed");
      const d = await response.json();
      result.replaceChildren(
        element("h3", d.reason ? "Held back · " + d.reason : "Suggested release · " + nameOf(d.label)),
        element("p", "Closest example · " + nameOf(d.exampleLabel)),
        element("blockquote", d.example),
        element("p", evidence(d))
      );
    } catch {
      result.textContent = "Could not score this note. Check that the local demo is running.";
    } finally {
      $("score").disabled = $("trialNote").readOnly = false;
    }
  };
}

$("save").onclick = () => {
  if (saved.has(selected)) saved.delete(selected);
  else saved.add(selected);
  render();
};
$("export").onclick = exportList;
$("pilotBtn").hidden = !report.synthetic;
$("pilotBtn").onclick = () => $("pilot").showModal();
$("helpBtn").onclick = () => $("guide").showModal();
$("preview").onclick = () => {
  $("message").value = draft(selected);
  $("copy").textContent = "Copy draft";
  $("draft").showModal();
};
$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("message").value);
    $("copy").textContent = "Copied";
  } catch {
    $("message").focus();
    $("message").select();
    $("copy").textContent = "Use Ctrl/Cmd + C";
  }
};
$("dataset").textContent = report.synthetic ? "Synthetic demo" : "Local report";
$("coverage").textContent = deals.length + " notes scored locally · " + report.excluded + " excluded before scoring";
$("training").textContent = "Semrember scored each eligible deal locally using " + report.examples +
  " labeled examples. This report is an offline snapshot.";
$("gates").textContent = "We hold back notes with a top-two margin below " + report.minMargin +
  ", novelty above " + report.maxNovelty + ", another blocker or disagreement with the nearest example. " +
  "These are demo thresholds. Scores are not probabilities.";
for (const [id, item] of Object.entries(releases)) {
  const button = element("button", item.name);
  button.value = id;
  button.prepend(icon(({eu: "globe", scim: "users", exports: "calendar"})[id] || "globe"));
  button.onclick = () => { release = id; view = "Matches"; render(true); };
  $("releases").append(button);
}
// Decorative contour lines, separate from the comparison bars.
for (let i = 0; i < 32; i++) {
  const line = document.createElementNS("http://www.w3.org/2000/svg", "path");
  line.setAttribute("d", "M0 " + (214 + i * 4) + " C200 160 180 " + (-66 + i * 6) + " 420 " + (8 + i * 5));
  $("contours").append(line);
}
render();
