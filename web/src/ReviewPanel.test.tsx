import {renderToStaticMarkup} from "react-dom/server";
import {describe, expect, it} from "vitest";
import {ReviewAlternativeDetails} from "./ReviewPanel";
import type {ReviewItem} from "./api";

describe("exact retained review alternatives", () => {
  it("distinguishes the chosen earlier proposal from latest and final guarded delivery", () => {
    const item: ReviewItem = {
      owner: "u1", atomic: false, comparison_state: "compared",
      findings: [], allocation: [],
      alternative_set: {schema: "admitted-review-alternatives/v1", owner_ids:["u1"], set_sha256:"set",
        alternatives: (["primary","initial","supplementary"] as const).map((role,i) => ({
          id:"a"+i,content_sha256:"c"+i,
          allocation:[{id:"u1",english:["He told her","She told him","They told him"][i]}],
          origins:[{role,request_sha256:role === "primary" ? null : "receipt"+i}],
          support:[],observed_receipt_sha256s:[],
        }))},
      alternative_selection: {selected_alternative_id:"a1",proposal_alternative_id:"a1",
        eligible_alternative_ids:["a1"],disposition:"supported_repair",assessment_sha256:"assessment",set_sha256:"set"},
      alternative_findings: [{dimension:"meaning",criterion:"Role",source_basis:"Dialogue",materiality:"consequential",
        assessments:{a1:{status:"supported",basis:"Exact relation",anchor_kind:"literal",
          spans:[{id:"u1",quote:"She told him"}]}}}],
    };
    const html=renderToStaticMarkup(<ReviewAlternativeDetails item={item}/>);
    expect(html).toContain("a1 · initial · comparator choice");
    expect(html).toContain("He told her");
    expect(html).toContain("She told him");
    expect(html).toContain("They told him");
    expect(html).toContain("Final guarded delivery");
    expect(html).toContain("Exact relation");
    expect(renderToStaticMarkup(<ReviewAlternativeDetails item={{...item,alternative_set:undefined}}/>)).toBe("");
  });
});
