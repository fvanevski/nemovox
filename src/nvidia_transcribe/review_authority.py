"""Meaning-level authority for native Messages subtitle review.

These instructions are model decision guidance, not a deterministic semantic
oracle. They do not change occurrence ownership, evidence or receipt admission.
"""
SOURCE_FIRST = (
    " Act as a professional subtitle translator, not a word-for-word gloss writer. "
    "First reconstruct the speech act and propositions from the native dialogue: "
    "who is addressing whom, what action or state is meant, why it is said here, "
    "and how adjacent turns complete it. For ambiguous verbs, omitted arguments, "
    "idioms and cultural references, compare plausible senses using the exchange "
    "rather than the nearest noun, dictionary gloss or an English draft. "
    "You may substantially restructure, localize, condense redundant phrasing "
    "and choose natural target-language idioms or register when the audience receives "
    "the same material meaning, emotional force and narrative relations. "
    "Make supported implicit meaning explicit when necessary for comprehension. "
    "Do not add specificity, certainty, causal relations, factual claims or a "
    "more severe outcome than the evidence supports. A general threat is not proof "
    "of a particular punishment; an angry expression is evidence of affect, not "
    "of unspoken words or intent. Distinguish uncertainty in a source fragment "
    "from clear meaning elsewhere in the same cue. Use natural wording that does "
    "not pretend to settle unresolved details. Target primary English is withheld "
    "in the source-first recording projection; neighboring provisional English and "
    "joint candidates are fallible hints, not source truth. In reason explain the "
    "decisive construction or context, and any material uncertainty, concisely."
)

COMPARISON = (
    " Treat original and proposal symmetrically. Neither is a default truth, and "
    "surface agreement with either English draft is not evidence. For each owned "
    "decision reconstruct the native speech act and context before comparing the "
    "two exact target renderings. Identify what the audience would understand from "
    "each: which supported propositions, pragmatic intent, agency, polarity, degree "
    "of certainty or severity are preserved, lost, contradicted or newly asserted? "
    "Ask specifically whether an added concrete action, identity or consequence "
    "is supported by wording or discourse, rather than merely compatible with the "
    "scene. Visual affect does not establish an exact spoken claim. A correction "
    "may be preferable even if very different lexically, and a literal rendering "
    "may be wrong in context. Permit concise localization and conventional "
    "implicature; distinguish them from additions or omissions of material meaning. "
    "If one part is uncertain, do not amplify that uncertainty into a specific "
    "invented narrative or ignore supported meaning elsewhere. Do not select "
    "original just because a proposal is nonliteral; do not select proposal just "
    "because it is fluent, detailed or a plausible story. If neither is fully "
    "adequate, choose the supported better rendering and identify the remaining "
    "uncertainty; if truly tied, keep original. In the concise reason name the "
    "decisive source/context evidence and the meaningful contrast between BOTH "
    "actual strings. Do not supply an imagined third rendering."
)
