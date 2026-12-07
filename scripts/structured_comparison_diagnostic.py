"""Four-call developmental B/D comparison of the frozen novel singleton cohort.

Labels are admitted only as offline reference identities. They never enter a
native request or the response decoder. No production selection or rendering.
"""
from functools import partial
from pathlib import Path
import time

from nvidia_transcribe import basalt_messages_client as native
from nvidia_transcribe.model_resources import load_model_resources
from nvidia_transcribe.resource_lifecycle import ModelLifecycle, managed_text_client
from nvidia_transcribe.review_execution import comparison_ownership
from nvidia_transcribe.recording_context import digest
from scripts import novel_comparison as novel
from scripts import comparison_order_diagnostic as transport
from scripts.semantic_evidence import admit_source, frozen, verify_bundle

RUNTIME = "89bace06f5fb26def48b2a2366fb887cca4c5d8aeb1c9c73998606678253dff4"
REGISTRY = "830d942b63bec5bb2832790a493284c4ceedc0bc536140f95147b1ad2afcb0af"
LIMIT = 4
TIMEOUT_S = 120
ADMISSION_S = 600
CONTROLS = {"cap":8192,"thinking_budget":1024,"effort":"xhigh","temperature":0,"retry":False}
COHORT = {
    "ja": {
        "owners":12,
        "media":"4295f49f315b35524e6f51c4c88910b2d7b9a35255aee192ed1ae2209e50549b",
        "proposal":"94b06048a3e55aeb16cd59a817096100b849b77ecf8584e18dd79e326c7d2c42",
        "labels":"7d596edb628f8edb0a79453d73c7ea4406cc1ebe43b18f7d1794567557f55ffa",
        "files":{
            "manifest.json":"dc9f5bbd8d9784c25226b07ab1e3062e2a467ce4eeec44ab6f299a71b327d84b",
            "assessment-cases.json":"bff2b21c78f3bb0957f80f89ddd217d06e413c8f73e954f7082183f1e2c8753d",
            "case-mapping.json":"fd6bc1fddbdb1b5be89a76dc140db174c7ce608a37a1269df5c58a1a7aadcdfa",
            "matched-inputs.json":"de6c62a91cd014d331576741463dc8a67dd7acb1896d60e07175492cf6de27a0",
            "original-contract.json":"9acec7c1a4e102b2042d9b993dfc31d7c90362ad6208f5e01f76e976363c0e3d",
            "primary.contract.json":"7834d1e621e860669688fc6b087601e0332aa1d17b91532aa35aa5dd64ab559d",
            "proposal.checkpoint.json":"8c1f19bca1716ecb09910225973c099ce7e6b7b5c3a91a512ddb32cde97629a0"},
        "wire":{"B":"940e70739dd6fbbe87efab715a6bc1f2f6be1dcee0aaad59210110de1bbf12c3",
                "D":"10afc3d2308b9b978df7d897fb14688114c2a8147b9e9a17e717bb36ed3461cc"}},
    "zh": {
        "owners":11,
        "media":"c456b903ec225ae3f4ea97abf0670f6758e71f058688829f329e14dda1a0b62d",
        "proposal":"6e3d49add94171538d4df5bbb4c20a77e2646d05ed71d60b074a22f68632512a",
        "labels":"0e519ba364a7c92a32bd8b50535cd53f749dcd36d3cd14a4c92cbb429c236822",
        "files":{
            "manifest.json":"9ce74aad3b5d87429b6afda25f59bb7bd5447be94539feb7f8ae1f9298b8c784",
            "assessment-cases.json":"330d787e7b176541f341e5ee1334b60e79e192687967261bbafd629bae0e0adc",
            "case-mapping.json":"85d989617ff1f9b9984dfbf0a46ca50ef58e2db645e403de473c5acb2081fe95",
            "matched-inputs.json":"f112b5957c4a2b1d1ae10ce82326bcb5ae96d168653ad67c520552a40006bebe",
            "original-contract.json":"dd2cf877e47d1070fc9492dbe3d2e3730b50cc520d648a73402435c14ed53396",
            "primary.contract.json":"1010985c428b32e8fdff61784f7b5f2bac0dd614c2aa7a3e248dd1121e7dedb5",
            "proposal.checkpoint.json":"6cfcd2d0f1266635df55aab9ee5a8d7ea54e1bcd67616a5a22566fe22cf74e5f"},
        "wire":{"B":"451a68fc5418c3a3066c4566e4c9dc86fe907b74e4e9626ce5f4b28816f49087",
                "D":"1797757c79d3fca04a639f36b1de3d4d31ae4ec80c616d3de35d7064fdbce51e"}}
}


def verified_documents(bundle, label_path, spec):
    bundle = Path(bundle)
    if verify_bundle(bundle)["verified_members"] != 6:
        raise ValueError("Unexpected novel bundle membership")
    documents = {name:novel.read_json(frozen(bundle/name, identity))
                 for name,identity in spec["files"].items()}
    label_path = Path(label_path)
    if label_path.is_symlink() or not label_path.is_file() or label_path.stat().st_mode & 0o077:
        raise ValueError("Labels must be a private regular file")
    labels = novel.read_json(frozen(label_path,spec["labels"]))
    return documents, labels


def admit_recording(bundle, label_path, language):
    spec = COHORT[language]
    docs, labels = verified_documents(bundle,label_path,spec)
    inputs = docs["matched-inputs.json"]
    cases = docs["assessment-cases.json"]
    mapping = docs["case-mapping.json"]
    original = docs["original-contract.json"]
    primary = docs["primary.contract.json"]
    if (inputs["schema"] != novel.INPUT_SCHEMA or inputs["language"] != language
            or original["source_language"] != language or primary["source_language"] != language
            or inputs["media_sha256"] != original["source"]["content_sha256"]
            or inputs["media_sha256"] != primary["source"]["content_sha256"]
            or inputs["media_sha256"] != spec["media"]
            or inputs["controls"] != CONTROLS or inputs["production_admission"] is not False
            or inputs["execution_authorized"] is not False
            or inputs["source_bound_proposal_request"] != spec["proposal"]):
        raise ValueError("Frozen novel input identity mismatch")
    # Recreate the declared treatment, never synthesize an approximate arm.
    arms = inputs["arms"]
    reconstructed, members = novel.representation_arms(arms["A"]["messages"],arms["A"]["schema"])
    if not transport.same_json(arms,reconstructed) or members != inputs["members"]:
        raise ValueError("Frozen arm or ownership differs from declared intervention")
    if not transport.same_json(arms["A"],arms["B"]):
        raise ValueError("This cohort requires identical A/B requests")
    wire = {name:native.sha(transport.wire_bytes(arm)) for name,arm in arms.items()}
    if wire != inputs["wire_sha256"] or wire != {"A":spec["wire"]["B"],**spec["wire"]} or wire["B"]==wire["D"]:
        raise ValueError("Unexpected actual wire identities")
    rows = primary["utterances"]
    novel.validate_moss_contract(original,source_language=language)
    novel.validate_translated_rows(rows,primary["translation"])
    selected = novel.first_complete_batch(rows)
    rebuilt_cases, rebuilt_mapping = novel.frozen_cases(language,inputs["media_sha256"],arms,rows,selected)
    if rebuilt_cases!=cases or rebuilt_mapping!=mapping:
        raise ValueError("Frozen assessor alternatives or mapping differ from actual inputs")
    if len(cases["cases"])!=spec["owners"] or len(members)!=spec["owners"] or any(len(v)!=1 for v in members.values()):
        raise ValueError("Wrong singleton cohort")
    admitted = novel.validate_labels(cases,labels,spec["files"]["assessment-cases.json"])
    if admitted["unlabeled_case_ids"] or admitted["labeled"]!=spec["owners"]:
        raise ValueError("Incomplete developmental labels")
    # Keep the assessment binding out of the generation schedule.
    assessment = {"language":language,"case_sha256":spec["files"]["assessment-cases.json"],
                  "labels_sha256":spec["labels"],"mapping":mapping,
                  "labels_count":admitted["labeled"],"independent_truth_certified":False}
    return {"language":language,"request_sha256":digest(arms["A"]),"arms":arms,
            "owners":len(members),"wire":wire},assessment


def build_schedule(records):
    if [r["language"] for r in records]!=["ja","zh"] or [r["owners"] for r in records]!=[12,11]:
        raise ValueError("Unexpected diagnostic cohort")
    schedule = []
    for record,order in zip(records,(("B","D"),("D","B")),strict=True):
        for arm in order:
            schedule.append({"sequence":len(schedule)+1,"language":record["language"],
                "request_sha256":record["request_sha256"],"owners":record["owners"],"arm":arm,
                "input":record["arms"][arm],"wire_sha256":record["wire"][arm]})
    return schedule


def evaluate_d(response,task,raw_reply,*,base_schema):
    if task["arm"]!="D" or task["input"]["schema"]!=novel.structured_schema(base_schema):
        raise ValueError("Wrong D response schema authority")
    return transport.evaluate_response(response,task,raw_reply,ownership_schema=base_schema,
                                       decoder=novel.decode_structured)


def preserve_terminal(output,dest,att):
    terminal_data = (output/".diagnostic.json.basalt-terminal").read_bytes()
    terminal = novel.read_json(terminal_data)
    keys=("request_sha256","response_sha256","client_request_id","response_id",
          "native_session","max_tokens","stop_reason")
    if (terminal["schema"]!="basalt-native-terminal/v1"
            or any(terminal["receipt"][k]!=att[k] for k in keys)
            or any(terminal["intent"][k]!=att[k] for k in ("request_sha256","client_request_id","native_session","max_tokens"))):
        raise ValueError("Native terminal mismatch")
    transport.durable_write(dest/"native-terminal.json",terminal_data)
    if (output/".diagnostic.json.basalt-inflight").exists():
        raise ValueError("Unresolved native attempt")


def run_public(args):
    execution=admit_source(args.source_root,args.expected_commit)
    root=Path(args.source_root).resolve()
    for module in (novel,transport,native):
        expected=root/("scripts" if module.__name__.startswith("scripts.") else "src/nvidia_transcribe")
        if not Path(module.__file__).resolve().is_relative_to(expected):
            raise ValueError("Wrong diagnostic dependency import")
    if not Path(__file__).resolve().is_relative_to(root/"scripts"):
        raise ValueError("Wrong diagnostic runner import")
    records, assessments = [], []
    for lang in ("ja","zh"):
        record, assessment = admit_recording(getattr(args,lang+"_bundle"),getattr(args,lang+"_labels"),lang)
        records.append(record)
        assessments.append(assessment)
    schedule=build_schedule(records)
    output=Path(args.output).absolute()
    parent=output.parent.resolve(strict=True)
    if any((p/".git").exists() for p in (parent,*parent.parents)):
        raise ValueError("Private diagnostic output must be outside Git")
    output=parent/output.name
    output.mkdir(mode=0o700)
    transport.durable_write(output/"execution-plan.json",{
        "schema":"nemovox-structured-developmental-diagnostic/v1","execution":execution,
        "scope":"blinded_model_mediated_text_relative_only","cohort":COHORT,
        "runtime_identity":RUNTIME,"controls":CONTROLS,"schedule":schedule,
        "call_limit":LIMIT,"call_timeout_s":TIMEOUT_S,"admission_seconds":ADMISSION_S})
    transport.durable_write(output/"assessment-binding.json",{"assessments":assessments})
    if not args.execute:
        return 0
    if not args.model_resources:
        raise ValueError("Explicit admitted registry required")
    frozen(args.model_resources,REGISTRY)
    resource=load_model_resources(args.model_resources).resolve("translation_review",require_local_paths=True)
    manager=ModelLifecycle()
    start=time.monotonic()
    completed=[]
    released=False
    preserved=False
    session=None
    try:
        with managed_text_client(manager,resource,timeout_s=TIMEOUT_S,reasoning_effort="xhigh",
                                 wire_protocol="basalt_messages") as client:
            if client.execution_fingerprint!=RUNTIME or client.execution_receipt["identity"]!=RUNTIME:
                raise ValueError("Wrong actual installed native runtime")
            transport.durable_write(output/"observed-runtime.json",client.execution_receipt)
            client.bind_native_attempt_journal(output/"diagnostic.json")
            schemas={r["language"]:r["arms"]["B"]["schema"] for r in records}
            for task in schedule:
                if time.monotonic()-start>=ADMISSION_S:
                    raise TimeoutError("Diagnostic admission ceiling")
                dest=output/f"attempt-{task['sequence']:02d}"
                evaluator=(partial(evaluate_d,base_schema=schemas[task["language"]])
                           if task["arm"]=="D" else transport.evaluate_response)
                result=transport.execute_one(client,task,dest,evaluator=evaluator)
                att=result["native_attempt"]
                preserve_terminal(output,dest,att)
                if not att["native_session"] or (session is not None and att["native_session"]!=session):
                    raise ValueError("Native session changed")
                session=att["native_session"]
                if any(att["client_request_id"]==r["native_attempt"]["client_request_id"]
                       or att["response_id"]==r["native_attempt"]["response_id"] for r in completed):
                    raise ValueError("Duplicate native attempt identity")
                completed.append({**{k:v for k,v in task.items() if k!="input"},
                                  "state":result["state"],"native_attempt":att})
            client.check_execution_identity()
        released=True
        # Verify exact original bytes again before claiming preservation.
        for lang in ("ja","zh"):
            verified_documents(getattr(args,lang+"_bundle"),getattr(args,lang+"_labels"),COHORT[lang])
        frozen(args.model_resources,REGISTRY)
        preserved=True
    finally:
        transport.durable_write(output/"execution-summary.json",{
            "execution":execution,"completed":completed,"expected_calls":LIMIT,
            "managed_scope_exited_cleanly":released,"frozen_inputs_reverified":preserved,
            "wall_s":time.monotonic()-start,"selected_model_stages":manager.selected_stages,
            "production_admission":False,"independent_quality_assessed":False})
    return 0 if preserved and released and len(completed)==LIMIT and all(
        r["state"]=="complete" for r in completed) else 1
