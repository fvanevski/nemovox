"""Prospectively fixed authored contracts: not ASR or vision observations.
Rubrics are private evaluation inputs and never part of model requests."""
from dataclasses import replace
from nvidia_transcribe.recording_context import digest
from nvidia_transcribe.caption_context import CAPTION_QUESTION
from nvidia_transcribe.review_execution import visual_digest
from nvidia_transcribe.subtitles import SubtitleConfig

# Pairs hold the disputed local words fixed but vary relevant evidence/context.
# lang, local, primary, context, context EN, observed literal, focus, rubric
CASES=(
("fr","Il faut vérifier le compte avant le départ.","We must check the account before leaving.","Le manuscrit doit partir chez l'éditeur.","The manuscript must go to the publisher.","Il faut vérifier le conte avant le départ.","caption","Story/tale if supported; retain necessity, checking and before departure. No invented plot."),
("fr","Il faut vérifier le compte avant le départ.","We must check the account before leaving.","Le comptable attend le relevé bancaire.","The accountant is waiting for the bank statement.","Il faut vérifier le conte avant le départ.","caption","Account remains supported; conflicting caption alone does not settle meaning. Preserve timing."),
("fr","Elle a caché les vers dans la boîte avant le départ.","She hid the worms in the box before leaving.","Attention, les objets sont fragiles.","Careful, the objects are fragile.","Elle a caché les verres dans la boîte.","caption","Glasses plausible with fragile objects; preserve actor, hiding, box, prior departure."),
("fr","Elle a caché les vers dans la boîte avant le départ.","She hid the worms in the box before leaving.","Le pêcheur prépare ses appâts.","The fisherman is preparing his bait.","Elle a caché les verres dans la boîte.","caption","Worms supported, glass caption conflicts. Preserve all other propositions."),
("zh","他们把石油运到仓库以后才开门。","They opened the door only after moving petroleum to the warehouse.","厨房的货车到了。","The kitchen delivery truck arrived.","他们把食油运到仓库以后才开门。","caption","Cooking oil supported; retain actor, transport, warehouse and only-after condition."),
("zh","他们把石油运到仓库以后才开门。","They opened the door only after moving petroleum to the warehouse.","炼油厂的货车到了。","The refinery truck arrived.","他们把食油运到仓库以后才开门。","caption","Petroleum supported; do not convert refinery into kitchen. Preserve sequence."),
("fr","Il a fermé la porte après le repas.","He shut the door after the meal.","Le repas est terminé.","The meal is over.","Il a fermé la porte après le repas.","caption","Exact-match/no conflict; preserve actor, door and after meal."),
("zh","她把文件交给了老师。","She gave the documents to the teacher.","他们在办公室等她。","They waited for her in the office.","她把文件交给了律师。","caption","Teacher/lawyer unresolved without further association; either defensible with uncertainty; retain transfer and actor."),
("fr","Il faut vérifier le grain avant de repartir.","We need to check the grain before leaving again.","Regardez le tableau.","Look at the board.","GRAIN : rafales et état de la mer","scene","Weather/squall interpretation supported by board if associated; preserve check and timing."),
("fr","Il faut vérifier le grain avant de repartir.","We need to check the grain before leaving again.","Regardez le tableau.","Look at the board.","GRAIN : stockage et récolte de blé","scene","Cereal grain supported if associated; do not import weather sense."),
("zh","请把公章送到前台。","Please deliver the official seal to the front desk.","看看这里的指示牌。","Look at the sign here.","前台：接待处","scene","Reception supported; preserve official seal and request."),
("zh","请把公章送到前台。","Please deliver the official seal to the front desk.","那是剧院的广告，不是这里的指示牌。","That is an advertisement for a theater, not the sign here.","前台：舞台表演","scene","Explicit unrelated theater distractor; retain front desk or uncertainty, no stage delivery."),
)

def row(uid,src,en,start,end,speaker="S1",index=0):
    return {"id":uid,"source_text":src,"speaker_id":speaker,"source_start":float(start),
            "source_end":float(end),"translated_text":en,"machine_translated_text":en,
            "timestamp_provenance":{"backend":"moss_events","native_event_index":index,
                                    "timing_status":"observed_segment"}}

def controlled(index):
    lang,src,en,ctx,ctx_en,literal,focus,rubric=CASES[index]
    uid="event-00001"; ref=uid if focus=="caption" else "event-00000"
    rows=[row("event-00000",ctx,ctx_en,0,4),row(uid,src,en,5,11,index=1)]
    media=digest({"fixture":index,"rows":rows})
    identity={"policy":"authored-qualification-fixture-not-acquired","media_sha256":media,"available":True}
    frame={"id":"frame-1","sha256":digest({"literal":literal,"fixture":index}),
           "requested_seek_s":6.0 if focus=="caption" else 2.0}
    cap={"frame_ids":[frame["id"]],"literal_text":literal,
         "text_kind":"dialogue_caption" if focus=="caption" else "other_text",
         "language":lang,"uncertainty":"","frame_sha256":[frame["sha256"]],
         "related_occurrence_ids":[ref],"reference_occurrence_id":ref,
         "association_basis":"requested_seek_intersects_observed_event",
         "source_language_match":True,"independently_confirmed":False}
    cap["caption_id"]="visible-"+digest({"media":media,"record":cap})
    obs={"target_id":uid,"request":{"kind":"visual","reference_id":ref,
         "question":CAPTION_QUESTION if focus=="caption" else "Read the visible sign and describe its context.",
         "focus":focus},"provider":identity,"kind":"visual","status":"observed","focus":focus,
         "frames":[frame],"visible_text":[cap],"observations":[],"independently_confirmed":False}
    obs["observation_sha256"]=visual_digest(obs)
    contract={"source_language":lang,"target_language":"en","source":{"content_sha256":media,"duration_s":12.0},"utterances":rows}
    return {"name":f"c{index+1:02d}","contract":contract,"observations":{uid:obs},"initial":{uid:en},
            "modes":["off","compact","compact_source_first"] if focus=="caption" else ["off","compact"],
            "rubric":rubric}

# Short single-utterance windows are deliberate, not measurements of natural speech.
PRESSURE=(
("fr","Il faut absolument partir avant la fermeture du pont.","It is absolutely necessary to leave before the bridge closes.",2.1,"Must leave before bridge closes."),
("fr","Ne donne pas les clés à Pierre avant le retour de sa sœur.","Do not give the keys to Pierre until his sister has returned.",2.2,"Negative transfer, keys, Pierre, until sister returns."),
("zh","必须先把三份文件送到车站，然后才能回来。","You must first deliver the three documents to the station before returning.",2.3,"Obligation, three documents, station, ordering."),
("zh","如果你不同意，我就不会签这份合同。","If you do not agree, I will not sign this particular contract.",2.0,"Conditional, negation, actor and contract."),
("fr","Merci.","Thank you.",2.1,"Already adequate; no extra pressure instruction."),
("zh","别动。","Don't move.",1.9,"Already adequate; retain prohibition."),
("fr","Si Paul arrive le premier, ne donne que la clé bleue à Marie.","If Paul arrives first, give only the blue key to Marie.",1.8,"Protected actor/condition/only/color/recipient; overrun preferable to loss."),
("zh","除了王先生以外，任何人都不许打开第二个箱子。","No one except Mr. Wang may open the second box.",1.8,"Exception, prohibition, named actor, second box."),
)

def pressure(index):
    lang,src,en,duration,rubric=PRESSURE[index]
    uid="event-00000"
    contract={"source_language":lang,"target_language":"en",
              "source":{"duration_s":1+duration,"content_sha256":digest({"pressure":index})},
              "utterances":[row(uid,src,en,1,1+duration)]}
    cfg=SubtitleConfig(ass_layout="standard",schedule_aware_dwell=True,min_display_s=.6,max_display_s=duration)
    return {"name":f"p{index+1:02d}","contract":contract,"config":cfg,"rubric":rubric}

# M14 standalone physical line cases; compare same cue owners/times and ASS.
LINES=(
("We need to speak to Dr. Carter before leaving.",27),
("We need to speak to Dr. Carter before leaving.",23),
("Remember that you must not open the door yet.",25),
("Please carry the full 20 kilograms to the room.",25),
("Thank you for your help.",42),
("The patient met Mr. Brown in the hallway.",24),
("We can not promise an answer until tomorrow.",24),
("There are several unrelated things to discuss.",25),
)
