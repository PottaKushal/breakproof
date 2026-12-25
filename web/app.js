"use strict";
// Everything from the server is put on the page with textContent, never as HTML.
const $ = (id) => document.getElementById(id);

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

const money = (cents) => (cents / 100).toLocaleString("en-US", { style: "currency", currency: "USD" });

async function api(path, body) {
  const options = body
    ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
    : {};
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}

function table(rows) {
  const out = el("table");
  const head = el("tr");
  ["", "Date", "Account", "Amount"].forEach((h) => head.append(el("th", h)));
  out.append(head);
  rows.forEach(([label, line]) => {
    const row = el("tr");
    [label, line.date, line.account, money(line.amount)].forEach((v) => row.append(el("td", v)));
    out.append(row);
  });
  return out;
}

const TITLES = { fix: "Proposed fix", accept: "The report is right", escalate: "Needs a person" };

function show(item, proposal) {
  const work = $("work");
  work.replaceChildren();
  const facts = el("div", undefined, "card");
  const rows = [["Expected", item.expected], ...item.report.map((l) => ["Report", l])];
  if (!item.report.length) facts.append(el("p", "The report has no line for this transaction.", "soft"));
  facts.append(table(rows), el("p", `Memo: ${item.txn.memo}`, "soft"));

  const verdict = el("div", undefined, "card");
  const res = proposal.resolution;
  verdict.append(el("p", TITLES[res.action], "verdict"));
  if (res.action === "fix") verdict.append(table(res.lines.map((l) => ["New line", l])));
  if (res.action === "accept") verdict.append(el("p", `${res.evidence}: ${proposal.evidence_text}`));
  if (res.reason) verdict.append(el("p", `Why: ${res.reason}`, "soft"));

  const trace = el("div", undefined, "card");
  trace.append(el("p", "What the agent did", "soft"));
  proposal.steps.forEach((step) => {
    const box = el("details");
    box.append(el("summary", step.role === "tool" ? "Result" : "Call"), el("pre", step.content));
    trace.append(box);
  });
  // The documents are what a reviewer checks, so their search result starts open.
  const last = [...trace.querySelectorAll("details")].filter((d) => d.textContent.includes('"text"')).pop();
  if (last) last.open = true;

  const actions = el("div", undefined, "actions");
  const buttons = ["approve", "reject"].map((decision) => {
    const button = el("button", decision === "approve" ? "Approve" : "Reject");
    button.disabled = decision === "approve" && !proposal.can_approve;
    button.addEventListener("click", async () => {
      buttons.forEach((b) => (b.disabled = true));
      try {
        await api("/api/decide", { proposal_id: proposal.id, decision });
        $("status").textContent = `Recorded: ${decision}d. The ledgers themselves are unchanged.`;
      } catch (error) {
        $("status").textContent = error.message;
      }
    });
    actions.append(button);
    return button;
  });
  verdict.append(actions);
  work.append(facts, verdict, trace);
}

async function load(event) {
  if (event) event.preventDefault();
  const seed = Number($("seed").value);
  $("work").replaceChildren();
  try {
    const data = await api(`/api/case?seed=${seed}`);
    $("solver").textContent = data.solver === "rules"
      ? "Solver: rules policy (does not read documents)" : "Solver: language model in the C++ engine";
    $("status").textContent = `${data.breaks.length} of ${data.transactions} transactions do not match.`;
    $("breaks").replaceChildren(...data.breaks.map((item) => {
      const li = el("li");
      const button = el("button", `${item.txn.id}  ${money(item.expected.amount)}`);
      button.addEventListener("click", async () => {
        document.querySelectorAll("#breaks button").forEach((b) => b.removeAttribute("aria-pressed"));
        button.setAttribute("aria-pressed", "true");
        $("work").replaceChildren();
        $("status").textContent = "Investigating...";
        try {
          const proposal = await api("/api/resolve", { seed, txn_id: item.txn.id });
          $("status").textContent = `${item.txn.id}: check the answer before deciding.`;
          show(item, proposal);
        } catch (error) {
          $("status").textContent = error.message;
        }
      });
      li.append(button);
      return li;
    }));
  } catch (error) {
    $("status").textContent = error.message;
  }
}

$("pick").addEventListener("submit", load);
load();
