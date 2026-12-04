"use strict";
const val = (el, cls) => el.querySelector("." + cls).value.trim();
const msg = document.getElementById("message");
document.getElementById("download").addEventListener("click", () => {
  try {
    const require = (b, m) => { if (!b) throw new Error(m); };
    const reviewer = document.getElementById("reviewer").value.trim();
    const competence = document.getElementById("competence").value.trim();
    require(reviewer && competence, "Enter reviewer pseudonym and language competence.");
    const attestations = {};
    document.querySelectorAll(".attest").forEach(el => { attestations[el.dataset.key] = el.checked; });
    require(Object.values(attestations).every(Boolean), "All independence attestations are required.");
    const rows = [];
    document.querySelectorAll("article").forEach(el => {
      if (!el.querySelector(".done").checked) return;
      const source_status = val(el, "source"), t1_status = val(el, "t1"), source_note = val(el, "source-note");
      require(source_status && t1_status, "Completed record has missing source assessment.");
      require(t1_status !== "material_difference" || source_status === "unassessable", "Material T2 cleanup difference requires unassessable source.");
      let candidates = null;
      if (source_status === "assessable") {
        candidates = {};
        el.querySelectorAll(".candidate").forEach(card => {
          const status = val(card, "status"), error = val(card, "error") || null, note = val(card, "note");
          require(status, "Complete each alternative on an assessable record.");
          if (status === "adequate") require(!error, "Adequate alternative must not carry an error.");
          else require(error && note.length >= 8 &&
            ((status === "uncertain") === (error === "translation_uncertain")), "Provide matching error and private rationale.");
          candidates[card.dataset.label] = {status, error, note};
        });
      } else {
        require(source_note.length >= 8, "Unresolved source requires a private rationale.");
        require([...el.querySelectorAll(".status")].every(x => !x.value), "Leave candidate ratings blank for unresolved source.");
      }
      rows.push({id: el.dataset.id, source_status, t1_status, source_note, candidates});
    });
    require(rows.length, "Tick at least one completed record.");
    const doc = {schema:"nemovox-c9-human-review/v1", batch:document.body.dataset.batch,
      packet_sha256:document.body.dataset.packet, reviewer, competence, attestations, rows};
    const url = URL.createObjectURL(new Blob([JSON.stringify(doc,null,2)], {type:"application/json"}));
    const a = document.createElement("a"); a.href = url; a.download = doc.batch + ".json";
    a.click(); URL.revokeObjectURL(url);
    msg.textContent = "Downloaded " + rows.length + " completed private judgments. Keep locally; ask operator to seal before unblinding.";
  } catch (e) { msg.textContent = e.message; }
});

document.getElementById("resume").addEventListener("change", async (event) => {
  try {
    const file = event.target.files[0];
    if (!file || file.size > 1024 * 1024) throw new Error("Choose a local draft under 1 MiB.");
    const d = JSON.parse(await file.text());
    if (d.schema !== "nemovox-c9-human-review/v1" || d.batch !== document.body.dataset.batch ||
        d.packet_sha256 !== document.body.dataset.packet || !Array.isArray(d.rows))
      throw new Error("Draft belongs to a different review packet.");
    const records = new Map([...document.querySelectorAll("article")].map(el => [el.dataset.id, el]));
    const seen = new Set();
    for (const row of d.rows) {
      if (!records.has(row.id) || seen.has(row.id)) throw new Error("Draft contains invalid record identities.");
      seen.add(row.id);
    }
    document.getElementById("reviewer").value = d.reviewer || "";
    document.getElementById("competence").value = d.competence || "";
    document.querySelectorAll(".attest").forEach(el => { el.checked = d.attestations?.[el.dataset.key] === true; });
    for (const el of records.values()) {
      el.querySelector(".done").checked = false;
      for (const field of el.querySelectorAll("select,textarea")) field.value = "";
    }
    for (const row of d.rows) {
      const el = records.get(row.id);
      el.querySelector(".source").value = row.source_status;
      el.querySelector(".t1").value = row.t1_status;
      el.querySelector(".source-note").value = row.source_note;
      for (const card of el.querySelectorAll(".candidate")) {
        const r = row.candidates?.[card.dataset.label];
        if (!r) continue;
        card.querySelector(".status").value = r.status;
        card.querySelector(".error").value = r.error || "";
        card.querySelector(".note").value = r.note;
      }
      el.querySelector(".done").checked = true;
    }
    msg.textContent = "Restored local draft. Review and export again; final validation occurs at sealing.";
  } catch (e) { msg.textContent = e.message; }
});
