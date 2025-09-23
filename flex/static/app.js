const base = "http://127.0.0.1:8000";

const el = {
  label: document.getElementById("label"),
  btn: document.getElementById("generate"),
  clearBtn: document.getElementById("clear"),
  resultsArea: document.getElementById("results-area")
};

// helper: get message for label
function getMsg(label){
  if(window.GESTURE_MAP && window.GESTURE_MAP[String(label)]){
    return window.GESTURE_MAP[String(label)];
  }
  return "";
}

// helper: create DOM for one result card
function buildResultCard(json, requestedLabel){
  const card = document.createElement("div");
  card.className = "card result-card";

  // left column: summary
  const left = document.createElement("div");
  const predMsg = getMsg(json.pred_label);
  const title = document.createElement("div");
  title.innerHTML = `<span class="badge">GT ${requestedLabel}</span> &nbsp; Pred: <strong>${json.pred_label}</strong> ${predMsg ? "— "+predMsg : ""}`;
  left.appendChild(title);

  const top3 = document.createElement("div");
  top3.innerHTML = `<strong>Top-3</strong>`;
  const ul = document.createElement("ul");
  ul.className = "top3";
  (json.topk || []).forEach(t => {
    const msg = getMsg(t.label);
    const li = document.createElement("li");
    li.textContent = `${t.label} ${msg? "— "+msg:""} — ${(t.prob*100).toFixed(2)}%`;
    ul.appendChild(li);
  });
  top3.appendChild(ul);
  left.appendChild(top3);

  // right column: sample + raw
  const right = document.createElement("div");
  right.innerHTML = `<div><strong>Sample row (first):</strong></div>`;
  const pre = document.createElement("pre");
  pre.className = "mono small";
  pre.textContent = JSON.stringify(json.sample_row || json.sample || [], null, 2);
  right.appendChild(pre);

  const rawTitle = document.createElement("div");
  rawTitle.innerHTML = `<strong>Raw response</strong>`;
  const pre2 = document.createElement("pre");
  pre2.className = "mono small";
  pre2.textContent = JSON.stringify(json, null, 2);
  right.appendChild(rawTitle);
  right.appendChild(pre2);

  card.appendChild(left);
  card.appendChild(right);
  return card;
}

async function callGen(label){
  let requested = label;
  if (label === "random") requested = Math.floor(Math.random()*10)+1;
  const url = `${base}/gen_and_predict/${requested}`;
  try {
    const r = await fetch(url);
    if (!r.ok){
      const text = await r.text();
      throw new Error(`HTTP ${r.status}: ${text.slice(0,300)}`);
    }
    const j = await r.json();
    const card = buildResultCard(j, requested);
    el.resultsArea.prepend(card);
  } catch (err) {
    const card = document.createElement("div");
    card.className = "card result-card";
    card.innerHTML = `<div><strong>Error</strong></div><div><pre class="mono small">${String(err)}</pre></div>`;
    el.resultsArea.prepend(card);
    console.error("callGen error", err);
  }
}

el.btn.addEventListener("click", ()=> callGen(el.label.value));
el.clearBtn.addEventListener("click", ()=> { el.resultsArea.innerHTML = ""; });
