"""CPU-only, sampled picture observations and libass-measured placement.

Coordinates in observation documents are normalized, half-open frame regions.
Samples are not proof of caption absence or scene boundaries. No OCR, embedded
subtitle stream, or language inference is used by this module.
"""
from __future__ import annotations

import ctypes as C
import ctypes.util
import json
import hashlib
import math
import subprocess
from dataclasses import replace
from pathlib import Path

from nvidia_transcribe.media import _bounded_file_fingerprint, compute_file_sha256, visual_stream_index
from nvidia_transcribe.caption_context import admit_frame_observations

SCHEMA = "nemovox-presentation-observations/v2"
# Which sampled caption candidates reserve vertical space for a cue group.
REGION_POLICY = "confirmed-persistent-or-recurring-text-candidates/v4"
# How dialogue is seated: one fixed baseline per line count (#146 L2).
LAYOUT_POLICY = "fixed-baseline-per-line-count/v1"
# Ascenders and every descender: a full ordinary line. Taller ink keeps its own bounds.
_FULL_LINE = "Hdgjpqy()"
# A band is text-like when at most this share of its bright pixels lies in
# horizontal runs longer than LONG_RUN_FRACTION of the frame width: glyph
# strokes are short, drawn shapes, highlights and long edges are not.
LONG_RUN_FRACTION = 1 / 60
MAX_LONG_RUN_SHARE = .5
# Dim text on a dark frame (end cards, quotes): when the lower frame is
# near-black overall (median <= NEAR_BLACK), a stroke at least DIM_STROKE
# bright beside a near-black neighbour also counts.
DIM_STROKE = 96
NEAR_BLACK = 24
# A band seen at a cue's onset is held when the window's earliest frame, at
# least this much earlier, shows a matching band.
HELD_S = .25
# A sampled band displaces cues only when a caption read saw a caption at
# that sample, or a matching band recurs in another sample this close.
NEIGHBOUR_S = 12.
# A box seen in this many occurrence windows, each at most NEIGHBOUR_S after
# the last and with both edges this close to the first, is on-screen text for
# the whole span (#146 L3). Declared before held-out qualification.
RECURRING_WINDOWS = 3
RECURRING_EDGE = .01
CONFIRMED_S = 1.


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _region(x):
    return (isinstance(x, (tuple, list)) and len(x) == 4
            and all(_number(v) and 0 <= v <= 1 for v in x)
            and x[0] < x[2] and x[1] < x[3])


def admit_observations(doc, source):
    """Fail closed on wrong source or malformed observations, not on absence."""
    if doc is None:
        return None
    if isinstance(doc, dict) and isinstance(doc.get("schema"), str) and doc["schema"] != SCHEMA \
            and doc["schema"].startswith("nemovox-presentation-observations/"):
        raise ValueError("Presentation observations use an earlier schema; resume the job with its "
                         "media to observe them again")
    if (not isinstance(doc, dict) or doc.get("schema") != SCHEMA
            or not source.get("fingerprint_sha256")
            or doc.get("media_fingerprint_sha256") != source["fingerprint_sha256"]
            or doc.get("media_content_sha256") != source.get("content_sha256")
            or not _number(source.get("duration_s"))
            or doc.get("duration_s") != source["duration_s"]):
        raise ValueError("Presentation observation source identity mismatch")
    size = doc.get("frame_size")
    if size is not None and (not isinstance(size, list) or len(size) != 2
            or any(type(v) is not int or not 1 <= v <= 16384 for v in size)):
        raise ValueError("Invalid presentation frame dimensions")
    picture = doc.get("active_picture")
    if picture is not None and not _region(picture):
        raise ValueError("Invalid active-picture region")
    samples = doc.get("samples")
    targeted = doc.get("targeted_samples", [])
    if not isinstance(samples, list) or not isinstance(targeted, list):
        raise ValueError("Invalid presentation samples")
    for sample in [*samples, *targeted]:
        if (not isinstance(sample, dict) or not _number(sample.get("time_s"))
                or not 0 <= sample["time_s"] <= doc["duration_s"]
                or (sample.get("active_picture") is not None and not _region(sample["active_picture"]))
                or not isinstance(sample.get("caption_candidates"), list)
                or not all(_region(b) for b in sample["caption_candidates"])):
            raise ValueError("Invalid presentation sample")
    for sample in targeted:
        if not _valid_window(sample, doc["duration_s"]):
            raise ValueError("Invalid presentation onset window")
        onset = sample.get("onset_frame")
        if (not isinstance(onset, dict) or not _number(onset.get("time_s"))
                or not sample["window_s"][0] <= onset["time_s"] <= sample["window_s"][1]
                or not isinstance(onset.get("caption_candidates"), list)
                or not all(_region(b) for b in onset["caption_candidates"])
                or not isinstance(onset.get("held_candidates"), list)
                or any(b not in onset["caption_candidates"] for b in onset["held_candidates"])):
            raise ValueError("Invalid presentation onset frame")
    # Optional independently acquired interval-bound region evidence is shared
    # with subsequent semantic inspection. A sampled empty candidate list is
    # NOT such evidence, and no literal target-language text is admitted here.
    confirmed = doc.get("caption_observations", [])
    if not isinstance(confirmed,list):
        raise ValueError("Invalid caption observations")
    for item in confirmed:
        if not isinstance(item,dict):
            raise ValueError("Invalid caption observation")
        span,regions = item.get("interval_s"),item.get("regions")
        evidence = item.get("evidence_sha256")
        if (not isinstance(span,list) or len(span)!=2 or not all(_number(v) for v in span)
                or not 0 <= span[0] < span[1] <= doc["duration_s"]
                or item.get("status") not in ("present","absent","unknown")
                or not isinstance(regions,list) or not all(_region(b) for b in regions)
                or (item["status"]=="present") != bool(regions)
                or not isinstance(evidence,str) or len(evidence)!=64
                or any(ch not in "0123456789abcdef" for ch in evidence)
                or not isinstance(item.get("method"),str) or not item["method"].strip()):
            raise ValueError("Invalid caption observation")
    # Optional confirmed spatial prior from burned-in caption detection.
    # A prior guides layout away from the confirmed band; it never claims
    # full-recording presence or absence on its own.
    prior = doc.get("caption_band_prior")
    if prior is not None:
        if not isinstance(prior, dict):
            raise ValueError("Invalid caption band prior")
        ev = prior.get("evidence_sha256")
        pic = prior.get("active_picture")
        if (not _region(prior.get("region"))
                or (pic is not None and not _region(pic))
                or not isinstance(prior.get("bilingual_stack_detected"), bool)
                or not isinstance(ev, str) or len(ev) != 64
                or any(ch not in "0123456789abcdef" for ch in ev)
                or not isinstance(prior.get("method"), str) or not prior["method"].strip()):
            raise ValueError("Invalid caption band prior")
    admit_frame_observations(doc)
    # Known scene boundaries are exactly the shot changes the onset windows
    # observed: one set, each with its window as provenance.
    cuts = doc.get("known_scene_boundaries_s", [])
    observed = sorted({t for s in targeted for t in s["cuts_s"] if 0 < t < doc["duration_s"]})
    if (not isinstance(cuts, list) or any(not _number(t) for t in cuts) or cuts != observed):
        raise ValueError("Invalid known scene boundaries")
    return doc


def _stroke(value, darkest_neighbour, dark_frame):
    return ((value >= 190 and darkest_neighbour <= 85)
            or (dark_frame and value >= DIM_STROKE and darkest_neighbour <= NEAR_BLACK))


def frame_text(raw: bytes, width: int, height: int, first_row: int = 1) -> list:
    """Bands of bright text-like strokes from ``first_row`` down, as frame shares."""
    rows = [raw[y * width:(y + 1) * width] for y in range(height)]
    # Bright, high-contrast adjacent horizontal strokes, away from outer
    # edges. Candidate only; false positives reserve space, not change text.
    lower = sorted(raw[first_row * width:])
    dark_frame = lower[len(lower) // 2] <= NEAR_BLACK
    eligible = []
    for y in range(first_row, height - 1):
        row = rows[y]
        xs = [x for x in range(width//10, width-width//10)
              if _stroke(row[x], min(row[x-1], row[x+1], rows[y-1][x], rows[y+1][x]), dark_frame)]
        # Short (one to three character) captions are accepted: their stroke
        # span is a few percent of the frame width.
        if len(xs) >= max(4, width//160) and max(xs)-min(xs) >= width*.035:
            eligible.append((y, min(xs), max(xs)))
    bands = []
    for y, x0, x1 in eligible:
        if bands and y <= bands[-1][3] + 3:
            b = bands[-1]
            b[0], b[2], b[3] = min(x0,b[0]), max(x1,b[2]), y
        else:
            bands.append([x0,y,x1,y])
    long_run = max(2, round(width * LONG_RUN_FRACTION))
    def text_like(x0, y0, x1, y1):
        # Lit pixels at the band's own contrast level: bright text, or dim
        # text on a near-black background.
        lit = 190 if not dark_frame or max(max(rows[y][x0:x1 + 1]) for y in range(y0, y1 + 1)) >= 190 else DIM_STROKE
        bright = long = 0
        for y in range(y0, y1 + 1):
            run = 0
            for v in (*rows[y][x0:x1 + 1], 0):
                if v >= lit:
                    run += 1
                    continue
                bright += run
                long += run if run > long_run else 0
                run = 0
        return bright > 0 and long <= MAX_LONG_RUN_SHARE * bright
    pad = max(3, width//160)
    return [[max(0,(x0-pad)/width), max(0,(y0-pad)/height),
             min(1,(x1+pad+1)/width), min(1,(y1+pad+1)/height)]
            for x0,y0,x1,y1 in bands if 2 <= y1-y0 <= height*.12 and text_like(x0,y0,x1,y1)]


def observe_frame(raw: bytes, width: int, height: int) -> dict:
    """Near-black border consensus candidate and lower-frame text-like stroke evidence.

    This intentionally does NOT label bright graphics as confirmed subtitles.
    Black frames are indeterminate. Captions can interrupt the dark border;
    a narrow centered bright region is retained separately as a candidate.
    """
    if len(raw) != width * height or width < 32 or height < 32:
        raise ValueError("Invalid grayscale frame")
    rows = [raw[y * width:(y + 1) * width] for y in range(height)]
    # Ignore central glyphs for detecting horizontal bars, but require dark
    # outer strips on both sides. Full dark frames cannot establish geometry.
    strip = width // 5
    def dark(row):
        edge = row[:strip] + row[-strip:]
        return sum(v <= 24 for v in edge) >= .98 * len(edge)
    top = 0
    while top < height and dark(rows[top]):
        top += 1
    bottom = height
    while bottom > top and dark(rows[bottom-1]):
        bottom -= 1
    picture = None
    if bottom - top >= .45 * height and sum(not dark(row) for row in rows) >= .35 * height:
        picture = [0., top/height, 1., bottom/height]
    candidates = frame_text(raw, width, height, int(height * .68))
    return {"active_picture": picture, "caption_candidates": candidates}


def verify_media_source(path, source):
    path = Path(path)
    if (not source.get("fingerprint_sha256")
            or _bounded_file_fingerprint(path) != source["fingerprint_sha256"]
            or (source.get("content_sha256") and compute_file_sha256(path) != source["content_sha256"])):
        raise ValueError("Media does not match presentation observation source")


TARGETED_SAMPLE_LIMIT = 240
_SAMPLE_WORKERS = 16


# Each targeted occurrence gets one seek that starts just before its onset:
# frames before the onset show whether a shot change falls where a bounded
# lead-in would place the cue, and the frame at the occurrence midpoint is the
# targeted caption sample. Frames in between are decoded but not processed.
WINDOW_BEFORE_S = .35
WINDOW_AFTER_S = .05
CUT_SCORE = .3


def _occurrence_targets(intervals, duration, limit=TARGETED_SAMPLE_LIMIT):
    """(onset, midpoint) of distinct source occurrences, evenly capped. An
    occurrence starting within 0.25 s of the previous kept one shares it."""
    points = []
    for start, end in sorted(intervals or ()):
        if _number(start) and _number(end) and 0 <= start < end <= duration:
            t = round(start, 3)
            if not points or t - points[-1][0] > .25:
                points.append((t, round((start+end)/2, 3)))
    if len(points) > limit:
        points = [points[round(i*(len(points)-1)/(limit-1))] for i in range(limit)]
    return points


def _valid_window(sample, duration):
    """The onset-window rules admission enforces, shared with acquisition."""
    span, cuts = sample.get("window_s"), sample.get("cuts_s")
    return not (not isinstance(span, list) or len(span) != 2 or not all(_number(v) for v in span)
                or not _number(sample.get("time_s")) or not 0 <= sample["time_s"] <= duration
                or not 0 <= span[0] < span[1] <= duration or span[0] > sample["time_s"]
                or not _number(sample.get("onset_s")) or not span[0] - 1 <= sample["onset_s"] <= span[1]
                or not _number(sample.get("frame_interval_s")) or not 0 < sample["frame_interval_s"] <= 1
                or not isinstance(cuts, list) or cuts != sorted(cuts)
                or any(not _number(t) or not span[0] < t <= span[1] for t in cuts))


def scene_cuts(metadata: str, start: float):
    """(frame times, cut times) from ffmpeg per-frame scene metadata.

    ffmpeg's scene score is min(mafd, |mafd - previous mafd|) / 100 between
    consecutive decoded frames; a score above CUT_SCORE begins a new shot.
    Times are the actual decoded presentation times after the seek start.
    """
    times, cuts, pending = [], [], None
    for line in metadata.splitlines():
        if line.startswith("frame:") and "pts_time:" in line:
            pending = round(start + float(line.split("pts_time:")[1].split()[0]), 3)
        elif line.startswith("lavfi.scene_score=") and pending is not None:
            if times and float(line.split("=", 1)[1]) > CUT_SCORE:
                cuts.append(pending)
            times.append(pending)
            pending = None
    return times, cuts


def observe_media(path: str | Path, source: dict, *, max_samples: int = 24, intervals=(),
                  cancelled=lambda: False) -> dict:
    """Bounded, explicit video-only acquisition from an admitted media path.

    Uniform samples cover the whole recording. When source occurrence
    intervals are known, one seek per occurrence (bounded) observes any shot
    change just before its onset and what is on screen at its midpoint.
    """
    path = Path(path)
    fingerprint = source.get("fingerprint_sha256")
    duration = source.get("duration_s")
    if not _number(duration) or duration <= 0:
        raise ValueError("Invalid presentation observation duration")
    verify_media_source(path,source)
    doc = {"schema": SCHEMA, "media_fingerprint_sha256": fingerprint,
           "media_content_sha256": source.get("content_sha256"),
           "duration_s": duration, "frame_size": None, "active_picture": None,
           "samples": [], "caption_observations": [], "known_scene_boundaries_s": [],
           "sample_time_basis": "requested_seek_not_exact_pts",
           "method": "bounded-grayscale-edge-and-text-like-strokes/v2",
           "status": "unknown", "caption_status": "unknown"}
    try:
        stream = visual_stream_index(path)
        if stream is None:
            doc["status"] = "no_video"
            verify_media_source(path,source)
            return admit_observations(doc,source)
        probe = json.loads(subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "V:0",
             "-show_entries", "stream=index,width,height,sample_aspect_ratio:stream_side_data=rotation",
             "-of", "json", str(path)], timeout=30))
        info = probe["streams"][0]
        if info["index"] != stream:
            raise ValueError("Video stream changed")
        w,h = int(info["width"]), int(info["height"])
        sar = info.get("sample_aspect_ratio", "1:1")
        if sar not in ("1:1", "N/A", "0:1"):
            a,b = map(int,sar.split(":"))
            w = round(w*a/b)
        if any(int(x.get("rotation",0)) % 180 for x in info.get("side_data_list", [])):
            w,h = h,w
        if not (32 <= w <= 16384 and 32 <= h <= 16384):
            raise ValueError("Unsupported display dimensions")
        doc["frame_size"], doc["video_stream_index"] = [w,h], stream
        sw,sh = 480, max(32, round(480*h/w))
        n = min(24,max(1,int(max_samples)),max(1,math.ceil(duration/2)))
        uniform = [round(duration*(i+.5)/n, 3) for i in range(n)]
        targeted = _occurrence_targets(intervals, duration)
        def grab(t, length=None, keep=""):
            # Input-side duration: decoding stops there whatever the filters drop.
            cmd = ["ffmpeg","-v","error","-threads","1","-ss",str(t)]
            cmd += ["-t",f"{length:.3f}"] if length else []
            cmd += ["-i",str(path),"-map",f"0:{stream}","-an","-sn","-dn"]
            scene = ""
            if length:
                cmd += ["-fps_mode","passthrough"]
                scene = (",select=gte(scene\\,0),metadata=mode=print"
                         ":key=lavfi.scene_score:file=/dev/stderr")
            else:
                cmd += ["-frames:v","1"]
            done = subprocess.run(cmd + ["-vf",f"{keep}scale={sw}:{sh},setsar=1,format=gray{scene}",
                   "-f","rawvideo","-pix_fmt","gray","-"], capture_output=True, timeout=30, check=True)
            return done.stdout, done.stderr.decode("utf-8", "replace")
        def sample(t):
            if cancelled():
                return None
            try:
                raw = grab(t)[0][:sw*sh]
                return {"time_s":t, "grayscale_frame_sha256":hashlib.sha256(raw).hexdigest(),
                        **observe_frame(raw,sw,sh)}
            except (OSError,subprocess.SubprocessError,ValueError):
                return None
        def window(target):
            if cancelled():
                return None
            onset, middle = target
            try:
                a = max(0., round(onset - WINDOW_BEFORE_S, 3))
                cut_end = onset + WINDOW_AFTER_S
                keep = f"select=lte(t\\,{cut_end - a:.3f})+gte(t\\,{middle - a:.3f}),"
                raw, meta = grab(a, min(duration, max(middle, cut_end) + .05) - a, keep)
                times, cuts = scene_cuts(meta, a)
                frames = [raw[i:i+sw*sh] for i in range(0, len(raw) - sw*sh + 1, sw*sh)]
                # The filter can see one frame past the -t output limit.
                if len(frames) < 2 or len(times) < len(frames):
                    return None
                times = times[:len(frames)]
                near = [t for t in times if t <= cut_end]
                caption = min(range(len(times)), key=lambda i: abs(times[i] - middle))
                if len(near) < 2 or not near[0] < near[-1]:
                    return None
                found = {"time_s":times[caption], "onset_s":onset, "window_s":[near[0], near[-1]],
                         "frame_interval_s":round((near[-1] - near[0]) / (len(near) - 1), 4),
                         "cuts_s":[t for t in cuts if near[0] < t <= near[-1]]}
                # A window the admission rules would reject (e.g. no frame
                # reaching the onset in a low-rate source) is not evidence;
                # drop it rather than fail the whole document.
                if not _valid_window(found, duration):
                    return None
                # What is on screen as the cue appears: the last frame at or
                # before the onset, and whether the earliest frame shows it too.
                last = len(near) - 1
                at_onset = observe_frame(frames[last],sw,sh)["caption_candidates"]
                earliest = (observe_frame(frames[0],sw,sh)["caption_candidates"]
                            if at_onset and near[-1] - near[0] >= HELD_S else [])
                onset = {"time_s":near[-1], "caption_candidates":at_onset,
                         "held_candidates":[b for b in at_onset
                                            if any(_vertical_match(b, e) for e in earliest)]}
                return {**found, "grayscale_frame_sha256":hashlib.sha256(frames[caption]).hexdigest(),
                        **observe_frame(frames[caption],sw,sh), "onset_frame":onset}
            except (OSError,subprocess.SubprocessError,ValueError,IndexError):
                return None
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(_SAMPLE_WORKERS) as pool:
            results = list(pool.map(sample, uniform)) + list(pool.map(window, targeted))
        doc["samples"] = [r for r in results[:n] if r is not None]
        doc["targeted_samples"] = [r for r in results[n:] if r is not None]
        doc["requested_targeted_sample_count"] = len(targeted)
        doc["known_scene_boundaries_s"] = sorted({t for s in doc["targeted_samples"] for t in s["cuts_s"]
                                                  if 0 < t < duration})
        pictures = [s["active_picture"] for s in doc["samples"] if s["active_picture"] is not None]
        if pictures:
            # Ignore isolated dark scenes, not a competing framing regime.
            clusters = [[p for p in pictures if abs(p[1]-anchor[1]) <= .012
                         and abs(p[3]-anchor[3]) <= .012] for anchor in pictures]
            stable = max(clusters,key=len)
            if len(stable) >= max(3,math.ceil(.75*n)):
                doc["active_picture"] = [0.,min(p[1] for p in stable),1.,max(p[3] for p in stable)]
                doc["geometry_support_samples"] = len(stable)
        doc["requested_sample_count"] = n
        doc["status"] = "sampled" if doc["samples"] else "unknown"
        doc["caption_status"] = ("candidate_regions_observed" if any(s["caption_candidates"]
                                for s in doc["samples"]) else "unknown")
    except (OSError,subprocess.SubprocessError,ValueError,KeyError,IndexError,TypeError,ZeroDivisionError,RuntimeError):
        doc["status"] = "inspection_unavailable"
    verify_media_source(path,source)
    return admit_observations(doc,source)


def adaptive_config(cfg, doc):
    if doc and doc["frame_size"]:
        w,h = doc["frame_size"]
        # Preserve relative font height while matching actual display aspect.
        return replace(cfg,play_res=(max(1,round(cfg.play_res[1]*w/h)),cfg.play_res[1]))
    return cfg


def constrain_scene_padding(cues, doc):
    """Only clamp discretionary padding at positively known scene boundaries."""
    for c in cues:
        if c.unrenderable or c.raw_end is None:
            continue
        for t in (doc or {}).get("known_scene_boundaries_s", []):
            if c.raw_end <= t < c.end and t > c.start:
                # Floor to emitted precision, without cutting source timing.
                limit = math.floor(t*100)/100
                if limit >= c.raw_end and limit > c.start:
                    c.end = limit
                    c.conflicts.append("display_clamped_at_known_scene_boundary")
                break


class _Image(C.Structure):
    pass


_Image._fields_ = [("w",C.c_int),("h",C.c_int),("stride",C.c_int),
                   ("bitmap",C.POINTER(C.c_ubyte)),("color",C.c_uint32),
                   ("dst_x",C.c_int),("dst_y",C.c_int),("next",C.POINTER(_Image))]


def measure_blocks(cues, cfg):
    """Measure the exact wrapped ASS events in one in-memory native libass track.

    Libass image rectangles conservatively enclose the rasterized glyphs,
    border and shadow. Measurement and output use the same styles and position
    override. No temporary subtitle file, model, or media access is involved.
    """
    from nvidia_transcribe.subtitles import format_ass
    library = ctypes.util.find_library("ass")
    if not library:
        raise RuntimeError("libass unavailable")
    lib = C.CDLL(library)
    P,I = C.c_void_p,C.c_int
    def bind(name, result, args):
        fn = getattr(lib,name)
        fn.restype,fn.argtypes = result,args
        return fn
    init = bind("ass_library_init",P,[])
    finish = bind("ass_library_done",None,[P])
    renderer_init = bind("ass_renderer_init",P,[P])
    renderer_done = bind("ass_renderer_done",None,[P])
    frame = bind("ass_set_frame_size",None,[P,I,I])
    storage = bind("ass_set_storage_size",None,[P,I,I])
    fonts = bind("ass_set_fonts",None,[P,C.c_char_p,C.c_char_p,I,C.c_char_p,I])
    read = bind("ass_read_memory",P,[P,C.c_char_p,C.c_size_t,C.c_char_p])
    free = bind("ass_free_track",None,[P])
    render = bind("ass_render_frame",C.POINTER(_Image),[P,P,C.c_longlong,C.POINTER(I)])
    version = bind("ass_library_version",I,[])
    width,height = cfg.play_res
    x,y = width//2,height//2
    # Identical text/style geometry; synthetic timestamps are measurement only.
    probes = [replace(c,start=i*2.,end=i*2.+1.,lane=0,ass_position=(x,y))
              for i,c in enumerate(cues)]
    data = format_ass(probes,config=cfg).encode("utf-8")
    context = init()
    if not context:
        raise RuntimeError("libass initialization failed")
    renderer = track = None
    try:
        renderer = renderer_init(context)
        if not renderer:
            raise RuntimeError("libass renderer initialization failed")
        frame(renderer,width,height)
        storage(renderer,width,height)
        fonts(renderer,None,cfg.font_name.encode("utf-8"),1,None,1)
        track = read(context,data,len(data),None)
        if not track:
            raise RuntimeError("libass measurement track failed")
        boxes = {}
        for i,c in enumerate(cues):
            image = render(renderer,track,i*2000+500,None)
            rects = []
            while image:
                im = image.contents
                if im.w > 0 and im.h > 0 and (im.color & 255) != 255:
                    rects.append((im.dst_x-x,im.dst_y-y,im.dst_x+im.w-x,im.dst_y+im.h-y))
                image = im.next
            if rects:
                boxes[c.display_order] = (min(b[0] for b in rects),min(b[1] for b in rects),
                                          max(b[2] for b in rects),max(b[3] for b in rects))
        return boxes,version()
    finally:
        if track:
            free(track)
        if renderer:
            renderer_done(renderer)
        finish(context)


# Twice the dialogue sampling width: cards carry smaller text than captions.
CARD_FRAME_WIDTH = 960
_INVERTED = bytes(range(255, -1, -1))


def _card_frame(path, t):
    """One grayscale frame (raw, width, height), or None when it cannot be read."""
    try:
        done = subprocess.run(["ffmpeg","-v","error","-threads","1","-ss",f"{t:.3f}","-i",str(path),
                               "-map","0:V:0","-an","-sn","-dn","-frames:v","1",
                               "-vf",f"scale={CARD_FRAME_WIDTH}:trunc({CARD_FRAME_WIDTH}/dar/2)*2,setsar=1,format=gray",
                               "-f","rawvideo","-pix_fmt","gray","-"], capture_output=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    height = len(done.stdout)//CARD_FRAME_WIDTH
    return (done.stdout[:CARD_FRAME_WIDTH*height],CARD_FRAME_WIDTH,height) if height >= 32 else None


# Cards fade in and change while they are up.
CARD_MOMENTS = (.25, .5, .75)


def observe_card_text(path, source, cards):
    """Text in the picture while each (id, start, end) card is up; unread cards are left out.

    Separate from the dialogue observations, so dialogue placement and the
    review's physical previews do not change with it.
    """
    from concurrent.futures import ThreadPoolExecutor
    if not source.get("fingerprint_sha256"):
        return {}
    verify_media_source(path, source)
    moments = [(uid, round(a+(b-a)*share,3)) for uid,a,b in cards for share in CARD_MOMENTS]
    with ThreadPoolExecutor(_SAMPLE_WORKERS) as pool:
        frames = list(pool.map(lambda m: _card_frame(path, m[1]), moments))
    found = {}
    seen = {}  # a still card gives the same frame at every moment
    for (uid,t),frame in zip(moments,frames):
        if frame is None:
            continue
        entry = found.setdefault(uid,{"times_s":[],"regions":[]})
        entry["times_s"].append(t)
        if frame not in seen:
            raw,width,height = frame
            # Bright text, then dark writing on a light ground.
            seen[frame] = [*frame_text(raw,width,height), *frame_text(raw.translate(_INVERTED),width,height)]
        for band in seen[frame]:
            band = [round(v,4) for v in band]
            if band not in entry["regions"]:
                entry["regions"].append(band)
    return found


def _components(cues):
    group = []
    end = -1.
    for c in sorted(cues,key=lambda c:(c.start,c.display_order)):
        if group and c.start >= end:
            yield group
            group = []
        end = max(end,c.end) if group else c.end
        group.append(c)
    if group:
        yield group


def _vertical_match(a, b):
    overlap = min(a[3], b[3]) - max(a[1], b[1])
    return overlap > 0 and overlap >= .5 * min(a[3]-a[1], b[3]-b[1])


def recurring_bands(doc):
    """Boxes that recur across occurrence windows, with the span they cover.

    Windows sample dialogue, so a caption track shows up as the same box in
    window after window even when single samples miss it between two captions.
    Onset frames count here because both edges must agree across windows.
    """
    seen = sorted((frame["time_s"], i, tuple(band))
                  for i,s in enumerate((doc or {}).get("targeted_samples", []))
                  for frame in (s, s.get("onset_frame")) if frame
                  for band in frame["caption_candidates"])
    used, found = set(), []
    for k,(t,_,first) in enumerate(seen):
        if k in used:
            continue
        run, last = [k], t
        for j in range(k+1,len(seen)):
            u,_,band = seen[j]
            if u-last > NEIGHBOUR_S:
                break
            if j not in used and all(abs(band[e]-first[e]) <= RECURRING_EDGE for e in (1,3)):
                run.append(j)
                last = u
        windows = {seen[j][1] for j in run}
        if len(windows) >= RECURRING_WINDOWS:
            used.update(run)
            boxes = [seen[j][2] for j in run]
            # Use quartile-trimmed horizontal bounds (25th/75th percentile) so
            # narrow side graphics cannot merge with isolated scene highlights
            # into a wide centered competing band, while corroborated wide or
            # shifted caption bands retain their full horizontal extent.
            x0s = sorted(b[0] for b in boxes)
            x1s = sorted(b[2] for b in boxes)
            trim = (len(boxes) + 1) // 4
            found.append({"interval_s":[t,last],"windows":len(windows),
                          "region":[x0s[trim],min(b[1] for b in boxes),
                                    x1s[-1 - trim],max(b[3] for b in boxes)]})
    return found


def recurring_at(doc, start, end):
    """Recurring bands whose span reaches within 1 s of the interval."""
    return [b for b in recurring_bands(doc)
            if start-1 <= b["interval_s"][1] and end+1 >= b["interval_s"][0]]


def _sampled_reservations(doc, start, end):
    """Sampled caption candidates that bear on one occupancy interval.

    A detector band is a candidate, not a caption. It reserves space only when
    it is confirmed (a caption read within CONFIRMED_S of the sample saw a
    caption), held (seen in a cue's onset frame and in its window's earliest
    frame at least HELD_S before) or persistent (a vertically matching band in another sample
    within NEIGHBOUR_S, or in at least three uniform samples spread over more
    than two uniform spacings), or when it recurs across occurrence windows
    (``recurring_bands``), for the whole span it recurs in. Drawn graphics seen in one sample therefore never move
    cues. Locality is unchanged: when a targeted sample was taken within the
    interval (+/- 1 s), the samples in that window describe what is on screen;
    otherwise samples within one uniform spacing do. Persistent bands across
    the recording also reserve. Sampled emptiness is still never absence.
    """
    uniform = (doc or {}).get("samples", [])
    targeted = (doc or {}).get("targeted_samples", [])
    if not uniform and not targeted:
        return []
    count = max(len(uniform), int((doc or {}).get("requested_sample_count") or 0), 1)
    spacing = doc["duration_s"] / count
    present = [f["time_s"] for f in (doc or {}).get("caption_frame_observations", [])
               if f["status"] == "present"]
    tagged_uniform = [(s["time_s"], b) for s in uniform for b in s["caption_candidates"]]
    tagged_targeted = [(s["time_s"], b) for s in targeted for b in s["caption_candidates"]]
    tagged = [*tagged_uniform, *tagged_targeted]
    # Onset held candidates only apply locally (+/- 1 s) and only when confirmed
    # by a caption read or corroborated across distinct samples (>= 1.5 s apart),
    # so a single static decoration in one shot never raises a dialogue line (#157 Q4).
    held = [(s["onset_frame"]["time_s"], b) for s in targeted for b in s["onset_frame"]["held_candidates"]]
    def admitted(t, band, *, min_gap_s=0.0):
        if any(abs(f - t) <= CONFIRMED_S for f in present):
            return True
        return any(u != t and min_gap_s <= abs(u - t) <= NEIGHBOUR_S and _vertical_match(band, other)
                   for u, other in tagged)
    across = tagged_uniform
    def persistent(band):
        # Recording-wide persistence is judged on uniform samples only: dense
        # targeted samples through one long sequence are not a caption band.
        times = sorted({u for u, other in across if _vertical_match(band, other)})
        return len(times) >= 3 and times[-1] - times[0] > 2 * spacing
    direct = any(start - 1 <= s["time_s"] <= end + 1 for s in targeted)
    uniform_window = 1. if direct else spacing
    recurring_here = [b["region"] for b in recurring_at(doc, start, end)]
    persistent_bands = [band for _, band in across if persistent(band)]
    established_bands = [*recurring_here, *persistent_bands]
    kept = []
    # Local held candidates never reach across uniform spacing (+/- 73s).
    # When an established caption band is already present, an uncorroborated
    # single-shot decoration above it cannot raise the dialogue line (#157 Q4).
    for t, b in held:
        if not (start - 1. <= t <= end + 1.) or b in kept:
            continue
        above_established = bool(established_bands) and all(b[3] <= eb[1] + 0.02 or b[1] < eb[1] - 0.02 for eb in established_bands)
        if not above_established or admitted(t, b, min_gap_s=1.5):
            kept.append(b)
    for t, band in tagged_targeted:
        if band not in kept and start - 1. <= t <= end + 1. and admitted(t, band):
            kept.append(band)
    for t, band in tagged_uniform:
        if band not in kept and ((start - uniform_window <= t <= end + uniform_window and admitted(t, band))
                                 or persistent(band)):
            kept.append(band)
    kept.extend(recurring_here)
    return kept


def _genuine_competing_bands(doc, start, end, confirmed_regions):
    """Recurring bands that represent a genuine competing caption region above confirmed bands.

    Prevents narrow side decorations and uncorroborated uniform-sample highlights
    from overriding confirmed burned-caption evidence, while preserving protection
    for real shifted/bilingual recurring bands.
    """
    if not confirmed_regions:
        return []
    min_top = min(r[1] for r in confirmed_regions)
    out = []
    for rb in recurring_at(doc, start, end):
        r = rb["region"]
        if (r[2] - r[0] >= 0.20 and r[0] < 0.75 and r[2] > 0.25
                and r[1] < min_top - 0.02):
            out.append(r)
    return out


def project_burned_caption_observations(doc, *, detection_path=None, reader_path=None, source=None):
    """Project source-bound burned-caption detection/reader receipts into presentation observations.

    Binds the confirmed selected band as a spatial prior and projects actual
    observed dialogue-caption intervals with digest links. Never manufactures
    full-recording presence or absence, and never projects broad ``other`` cues.
    """
    if doc is None or not isinstance(doc, dict) or not isinstance(source, dict):
        return doc
    media_sha = source.get("content_sha256")
    duration = doc.get("duration_s")
    if not media_sha or not _number(duration) or duration <= 0:
        return doc

    det_p = Path(detection_path) if detection_path is not None else None
    rd_p = Path(reader_path) if reader_path is not None else None
    if not (det_p and det_p.is_file()):
        return doc

    try:
        det = json.loads(det_p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return doc
    if (not isinstance(det, dict) or det.get("media_sha256") != media_sha
            or det.get("decision") != "present"):
        return doc
    band = (det.get("selected_band") or {}).get("box")
    if not _region(band):
        return doc
    band_r = [round(float(v), 4) for v in band]
    if not _region(band_r):
        return doc
    det_pic = det.get("active_picture")
    det_pic_r = [round(float(v), 4) for v in det_pic] if det_pic is not None and _region(det_pic) else None
    if det_pic_r is not None and not _region(det_pic_r):
        det_pic_r = None
    det_sha = compute_file_sha256(det_p)
    prior = {
        "region": band_r,
        "bilingual_stack_detected": bool(det.get("bilingual_stack_detected")),
        "active_picture": det_pic_r,
        "evidence_sha256": det_sha,
        "method": "burned-caption-detection/v1",
    }

    projected = []
    if rd_p and rd_p.is_file():
        try:
            rd = json.loads(rd_p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            rd = None
        if (isinstance(rd, dict) and rd.get("media_sha256") == media_sha
                and rd.get("status") == "completed"):
            rd_sha = compute_file_sha256(rd_p)
            for cap in rd.get("captions") or []:
                if not isinstance(cap, dict) or cap.get("segment_kind") != "dialogue_caption":
                    continue
                s, e = cap.get("start_s"), cap.get("end_s")
                if not (_number(s) and _number(e) and 0 <= s < min(e, duration) and e <= duration + 0.05):
                    continue
                s_r = round(float(s), 3)
                e_r = math.floor(min(float(e), float(duration)) * 1000.0) / 1000.0
                if not (0.0 <= s_r < e_r <= float(duration)):
                    continue
                frame_boxes = [f["box"] for f in (cap.get("frames") or [])
                               if isinstance(f, dict) and _region(f.get("box"))]
                if frame_boxes:
                    box = [min(b[0] for b in frame_boxes), min(b[1] for b in frame_boxes),
                           max(b[2] for b in frame_boxes), max(b[3] for b in frame_boxes)]
                else:
                    box = band_r
                box_r = [round(float(v), 4) for v in box]
                if not _region(box_r):
                    continue
                projected.append({
                    "interval_s": [s_r, e_r],
                    "status": "present",
                    "regions": [box_r],
                    "evidence_sha256": rd_sha,
                    "method": "burned-caption-reader/v1",
                })

    existing = [o for o in (doc.get("caption_observations") or [])
                if o.get("method") != "burned-caption-reader/v1"]
    updated = {
        **doc,
        "caption_band_prior": prior,
        "caption_observations": [*existing, *projected],
        "caption_status": "confirmed_burned_captions",
    }
    return admit_observations(updated, source)


def _regions(cfg, doc, start, end, *, floor=None):
    """Return vertical regions, preferring bottom and top letterbox space.

    Sampled bright-stroke candidates near the interval, and persistent ones,
    are reserved conservatively. When source-bound burned-caption evidence or
    a confirmed spatial prior is present, confirmed regions govern and
    heuristic decorations cannot override them without a genuine competing
    recurring region. Unobserved source captions are not asserted absent.
    Stable letterbox bars permit a distinct policy from full-frame or unknown
    geometry. ``floor`` replaces the reserve for unobserved captions where the
    caller sampled the picture itself.
    """
    _,h = cfg.play_res
    gap = max(8,round(h*.012))
    picture = (doc or {}).get("active_picture")
    bottom_bar = bool(picture and picture[3] <= .94)
    top_bar = bool(picture and picture[1] >= .06)
    # A source-bound absence interval covering the whole occupancy group can
    # release the lower reserve. Conflicting present/unknown evidence defeats
    # that release. Automatically sampled emptiness never does so.
    applicable = [o for o in (doc or {}).get("caption_observations",[])
                  if o["interval_s"][0] < end and o["interval_s"][1] > start]
    absent = (any(o["status"]=="absent" and o["interval_s"][0]<=start
                  and o["interval_s"][1]>=end for o in applicable)
              and all(o["status"]=="absent" for o in applicable)
              and not any(start<=f["time_s"]<=end and
                          (f["status"]=="present" or f["contradictory"])
                          for f in (doc or {}).get("caption_frame_observations",[])))
    if floor is None:
        floor = h-gap if bottom_bar or absent else int(h*.84)
    prior = (doc or {}).get("caption_band_prior")
    confirmed_regions = [b for o in applicable for b in o["regions"]]
    if prior is not None and not absent:
        confirmed_regions = [prior["region"], *confirmed_regions]
    if absent:
        candidates = []
    elif confirmed_regions:
        candidates = [*confirmed_regions, *_genuine_competing_bands(doc, start, end, confirmed_regions)]
    else:
        candidates = _sampled_reservations(doc, start, end)
    bands = [(max(gap,math.floor(b[1]*h)-gap),
              min(h-gap,math.ceil(b[3]*h)+gap)) for b in candidates]
    def subtract(lo,hi):
        free = [(lo,hi)]
        for a,b in bands:
            if b <= a:
                continue
            free = [(x,y) for l,u in free
                    for x,y in ((l,min(u,a)),(max(l,b),u))
                    if x < y] if free else []
        return sorted(free,key=lambda p:p[1],reverse=True)
    preferred = []
    if bottom_bar:
        preferred.extend(subtract(math.ceil(picture[3]*h)+gap,h-gap))
    if top_bar:
        preferred.extend(subtract(gap,math.floor(picture[1]*h)-gap))
    preferred.extend(subtract(gap,floor))
    return list(dict.fromkeys(preferred)), picture


def _line_boxes(cues, cfg):
    """Ink bounds of each cue, and of a full-height block for each line count in use."""
    from nvidia_transcribe.subtitles import SubtitleCue, wrap_subtitle_lines
    def lines(text):
        return len(wrap_subtitle_lines(text,cfg.max_chars,cfg.max_lines))
    count = {c.display_order:lines(c.text) for c in cues}
    probes = {}
    for n in sorted(set(count.values())):
        text = _FULL_LINE
        while lines(text) < n:
            text += " "+_FULL_LINE
        probes[n] = SubtitleCue("",0.,1.,text,"",display_order=-n)
    boxes,version = measure_blocks([*cues,*probes.values()],cfg)
    full = {}
    for order,n in count.items():
        ink,line = boxes.get(order),boxes.get(-n)
        if ink is not None:
            # The probe has the same line count as the cue, or it is no guide.
            line = line if line and lines(probes[n].text) == n else ink
            full[order] = (ink[0],min(ink[1],line[1]),ink[2],max(ink[3],line[3]))
    return boxes,full,version


def place_ass(cues,cfg,doc):
    """Place connected occupancy groups in fixed lane slots.

    Blocks are seated by the font's full line height, not by their own ink, so
    every cue with the same line count shares a position and all cues share
    the last baseline. A cue leaves it only for a reservation, a raised lane,
    or a region that holds its ink but not a full line; the report says which.

    Overlapping events impose vertical precedence constraints: a line that is
    already up keeps its slot and the next sits just above it. If the group
    cannot fit, trim only discretionary padding and solve again; never shift
    acoustic onsets or discard text silently. Unfit measured blocks are
    explicitly overflowed (SRT is independent). No mid-event motion.
    """
    from nvidia_transcribe.subtitles import _acoustically_concurrent
    report = {"layout":"auto","status":"measured","observation_status":(doc or {}).get("status","unknown"),
              "caption_status":(doc or {}).get("caption_status","unknown"),
              "active_picture":(doc or {}).get("active_picture"),"play_res":list(cfg.play_res),
              "region_policy":REGION_POLICY,"layout_policy":LAYOUT_POLICY,
              "recurring_bands":recurring_bands(doc),
              "caption_band_prior":(doc or {}).get("caption_band_prior"),
              "confirmed_caption_observation_count":len((doc or {}).get("caption_observations",[])),
              "scene_boundary_count":len((doc or {}).get("known_scene_boundaries_s",[]))}
    if not cues:
        return [],[],report
    try:
        boxes,full,version = _line_boxes(cues,cfg)
    except (OSError,RuntimeError,AttributeError,ValueError):
        for c in cues:
            c.conflicts.append("placement_measurement_unavailable")
        report["status"] = "measurement_unavailable"
        return list(cues),[],report
    report["libass_version"] = version
    report["font_name"] = cfg.font_name
    width,height = cfg.play_res
    center,gap = width//2, max(8,round(height*.012))
    picture = (doc or {}).get("active_picture")
    accepted,overflow = [],[]
    usable = []
    for c in cues:
        b = boxes.get(c.display_order)
        if b is None or center+b[0] <= 1 or center+b[2] >= width-1 or b[1] <= -height//2+1 or b[3] >= height//2-1:
            c.overflow = True
            c.conflicts.append("placement_unmeasurable_or_width_exceeded")
            overflow.append(c)
        else:
            usable.append(c)
    def solve(group, floor, boxes=full):
        positions = {}
        # Lane slots: lane 0 takes the floor and a higher lane sits just above
        # every overlapping event already placed (lower lane, or earlier in
        # the same lane). A held cue keeps its slot while the next cue
        # appears above it; no mid-event motion.
        for c in sorted(group, key=lambda c: (c.lane, c.start, c.display_order)):
            b = boxes[c.display_order]
            next_top = min((positions[n.display_order]+boxes[n.display_order][1]-gap
                            for n in group if n.display_order in positions
                            and n.start < c.end and n.end > c.start),default=floor)
            positions[c.display_order] = min(floor,next_top)-b[3]
        return positions
    def find_positions(group):
        regions,_ = _regions(cfg,doc,min(c.start for c in group),max(c.end for c in group))
        for lo,hi in regions:
            for seat in (full,boxes):
                pos = solve(group,hi,seat)
                if all(pos[c.display_order]+boxes[c.display_order][1] >= lo for c in group):
                    return pos,seat is boxes
        return None,False
    # Where a lone cue of each kind sits when nothing sampled is in its way.
    unreserved = {k:v for k,v in (doc or {}).items()
                  if k in ("frame_size","active_picture","duration_s","caption_band_prior")}
    homes = {}
    def home(c):
        b = full[c.display_order]
        key = (b[1],b[3])
        if key not in homes:
            regions,_ = _regions(cfg,unreserved,0.,0.)
            homes[key] = next((hi-b[3] for lo,hi in regions if hi-b[3]+b[1] >= lo),None)
        return homes[key]
    moved = []
    for group in _components(usable):
        positions,by_ink = find_positions(group)
        if positions is None:
            # Keep real concurrency, sacrifice only sequential tail padding.
            for i,c in enumerate(group):
                for n in group[i+1:]:
                    if n.start >= c.end:
                        break
                    if (c.start < n.start and not _acoustically_concurrent(c,n,cfg.overlap_threshold_s)
                            and c.raw_end is not None and n.start >= c.raw_end):
                        c.end = n.start
                        c.conflicts.append("placement_clamped_discretionary_padding")
                        break
            positions,by_ink = find_positions(group)
        if positions is None:
            positions = solve(group,height-gap)
            for c in group:
                c.conflicts.append("placement_caption_region_conflict")
        for c in group:
            b = boxes[c.display_order]
            y = positions[c.display_order]
            if y+b[1] < gap:
                c.overflow = True
                c.conflicts.append("placement_region_saturation")
                overflow.append(c)
                continue
            c.ass_position = (center,y)
            if y != home(c):
                below = any(n is not c and n.start < c.end and n.end > c.start
                            and positions[n.display_order] > y for n in group)
                moved.append({"display_event_id":c.display_order,"reason":
                              "raised_lane" if below else "tight_region" if by_ink else
                              "released_caption_space" if home(c) is not None and y > home(c) else "reservation"})
            c.ass_bounds = (center+b[0],y+b[1],center+b[2],y+b[3])
            if (picture and (picture[1] >= .06 or picture[3] <= .94)
                    and c.ass_bounds[1] < math.ceil(picture[3]*height)
                    and c.ass_bounds[3] > math.floor(picture[1]*height)):
                c.conflicts.append("placement_active_picture_used")
            if len(c.text)/(c.end-c.start) > cfg.target_cps+4:
                c.conflicts = [v for v in c.conflicts if not v.startswith("high_reading_speed:")]
                c.conflicts.append(f"high_reading_speed:{len(c.text)/(c.end-c.start):.1f}cps")
            accepted.append(c)
    # Reconcile pressure flags after final placement-driven trimming.
    for c in accepted:
        c.conflicts = [v for v in c.conflicts if v != "sequential_display_overlap"
                       and v != "simultaneous_display_pressure"
                       and not v.startswith("high_reading_speed:")]
        prior = [p for p in accepted if p.display_order < c.display_order
                 and p.start < c.end and p.end > c.start]
        if any(not _acoustically_concurrent(p,c,cfg.overlap_threshold_s) for p in prior):
            c.conflicts.append("sequential_display_overlap")
        pool = [c,*prior]
        if prior and (len(pool)>2 or sum(len(p.text) for p in pool)>100
                      or sum(len(p.text)/(p.end-p.start) for p in pool)>cfg.target_cps*1.8):
            c.conflicts.append("simultaneous_display_pressure")
        cps = len(c.text)/(c.end-c.start)
        if cps>cfg.target_cps+4:
            c.conflicts.append(f"high_reading_speed:{cps:.1f}cps")
    report["baseline"] = {"moved":sorted(moved,key=lambda m:m["display_event_id"])}
    report["placed_cues"],report["overflow_cues"] = len(accepted),len(overflow)
    return accepted,overflow,report
