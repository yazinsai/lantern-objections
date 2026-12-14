"""Find the objections non-Muslims and ex-Muslims raise in each debate, then normalise them.

uv run --with anthropic python extract.py <step>   (key in .env)
  submit     one batch request per transcript in data/transcripts -> data/batches.json
  collect    batch results -> data/extract/<id>.json
  taxonomy   all objections -> data/taxonomy.json (categories + canonical objections)
  assign     each objection -> canonical id -> data/assign.json
  answers    how the host answers each canonical objection, in plain words -> data/answers.json
  build      site/site.json for the dashboard
"""
import json, os, sys, time
from pathlib import Path

D = Path("data")
MODEL = "claude-opus-5-5"
WORLDVIEWS = ["christian", "ex_muslim", "atheist", "agnostic", "jewish", "hindu", "sikh", "buddhist",
              "deist", "spiritual", "muslim", "other", "unknown"]


def client():
    import anthropic
    key = dict(l.split("=", 1) for l in open(".env").read().split()).get("ANTHROPIC_API_KEY")  # this project's own key
    return anthropic.Anthropic(api_key=key, timeout=1200)


def mmss(s):
    s = int(s)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def transcript_text(doc):
    return "\n".join(f"[{mmss(x['start'])}] {x['speaker']}: {x['text']}" for x in doc["segments"])


EXTRACT_SYSTEM = """You analyse transcripts of live debates hosted by Muhammed Ali ("The Muslim Lantern"), a Muslim \
apologist who talks with Christians, atheists, ex-Muslims, Jews and others about Islam.

The transcript comes from automatic speech recognition with automatic speaker labels (speaker_0, speaker_1, ...). \
Expect mistakes: misheard names and Arabic terms, short interjections credited to the wrong speaker, and a host label \
that differs between videos. Work out who the host is from content: he defends Islam, cites the Quran, hadith and the \
Bible, and usually runs the conversation.

Your job: list every distinct objection, challenge or sincere question about Islam that the OTHER participants raise. \
That includes attacks on Islam's claims, the Quran, the Prophet, hadith, law and ethics, history, science, and \
questions that challenge the Islamic position by comparison with their own view (for example "why isn't the Trinity \
coherent to you" is not an objection to Islam, but "the Quran misunderstands the Trinity" is). Skip:
- the host's own arguments and questions against other faiths;
- small talk, logistics and clarifying questions ("what do you mean?");
- repeats of an objection already listed for this video (keep the clearest occurrence).
If a participant is Muslim and only asks for advice, skip it unless it is a doubt or challenge about Islam.

For each objection give: who raised it, their worldview, the time it starts (seconds, from the nearest [timestamp]), \
a one-sentence neutral summary of the objection in plain English (as the objector would put it at their strongest), \
a short verbatim quote from the transcript (at most 40 words, copy the words exactly as transcribed), and a 2-5 word \
topic label. Do not evaluate the host's answers.

If the video is not a conversation with a non-host (a lecture, a monologue, a reaction video), set format accordingly \
and return the objections the host is responding to only if they are clearly quoted from a specific person; \
otherwise return an empty list."""

EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "host_speaker": {"type": "string"},
        "format": {"type": "string", "enum": ["one_on_one", "multi_guest", "call_in", "street", "lecture_or_monologue",
                                              "reaction_or_review", "other"]},
        "guests": {"type": "array", "items": {"type": "object", "properties": {
            "speaker": {"type": "string"},
            "label": {"type": "string"},
            "worldview": {"type": "string", "enum": WORLDVIEWS}},
            "required": ["speaker", "label", "worldview"], "additionalProperties": False}},
        "objections": {"type": "array", "items": {"type": "object", "properties": {
            "speaker": {"type": "string"},
            "worldview": {"type": "string", "enum": WORLDVIEWS},
            "t": {"type": "integer"},
            "summary": {"type": "string"},
            "quote": {"type": "string"},
            "topic": {"type": "string"}},
            "required": ["speaker", "worldview", "t", "summary", "quote", "topic"], "additionalProperties": False}},
    },
    "required": ["host_speaker", "format", "guests", "objections"],
    "additionalProperties": False,
}


def submit():
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    meta = {m["id"]: m for m in json.load(open(D / "meta.json"))}
    done = {p.stem for p in (D / "extract").glob("*.json")} if (D / "extract").exists() else set()
    reqs = []
    for p in sorted((D / "transcripts").glob("*.json")):
        if p.stem in done or p.stem not in meta:
            continue
        doc, m = json.load(open(p)), meta[p.stem]
        user = (f"Video title: {m['title']}\nPublished: {m['date']}\n"
                f"Description (start): {m['description'][:600]}\n\nTranscript:\n{transcript_text(doc)}")
        reqs.append(Request(custom_id=p.stem, params=MessageCreateParamsNonStreaming(
            model=MODEL, max_tokens=32000,
            system=[{"type": "text", "text": EXTRACT_SYSTEM, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": EXTRACT_SCHEMA}})))
    if not reqs:
        print("nothing to submit")
        return
    b = client().messages.batches.create(requests=reqs)
    hist = json.load(open(D / "batches.json")) if (D / "batches.json").exists() else []
    hist.append({"id": b.id, "n": len(reqs), "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    json.dump(hist, open(D / "batches.json", "w"), indent=1)
    print(b.id, len(reqs), "requests")


def collect(wait=True):
    c = client()
    (D / "extract").mkdir(exist_ok=True)
    usage = {"in": 0, "out": 0, "cache_read": 0}
    for h in json.load(open(D / "batches.json")):
        while True:
            b = c.messages.batches.retrieve(h["id"])
            if b.processing_status == "ended" or not wait:
                break
            print(h["id"], b.request_counts, flush=True)
            time.sleep(60)
        if b.processing_status != "ended":
            continue
        for r in c.messages.batches.results(h["id"]):
            out = D / "extract" / f"{r.custom_id}.json"
            if r.result.type != "succeeded":
                print("FAILED", r.custom_id, r.result.type)
                continue
            msg = r.result.message
            usage["in"] += msg.usage.input_tokens
            usage["out"] += msg.usage.output_tokens
            usage["cache_read"] += msg.usage.cache_read_input_tokens or 0
            if msg.stop_reason not in ("end_turn",):
                print("STOP", r.custom_id, msg.stop_reason)
                continue
            text = next(b.text for b in msg.content if b.type == "text")
            json.dump(json.loads(text), open(out, "w"), ensure_ascii=False, indent=1)
    n = len(list((D / "extract").glob("*.json")))
    cost = (usage["in"] * 2 + usage["cache_read"] * 0.1 + usage["out"] * 10) / 1e6  # Opus 5.5 batch = half list price
    print(f"{n} extracted; tokens {usage}; ~${cost:.2f}")


def all_objections():
    rows = []
    for p in sorted((D / "extract").glob("*.json")):
        for i, o in enumerate(json.load(open(p))["objections"]):
            rows.append({"key": f"{p.stem}:{i}", "video": p.stem, **o})
    return rows


def ask_json(system, user, schema, max_tokens=64000, effort="high"):
    c = client()
    with c.messages.stream(model=MODEL, max_tokens=max_tokens, system=system,
                           messages=[{"role": "user", "content": user}],
                           output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}}) as s:
        msg = s.get_final_message()
    if msg.stop_reason != "end_turn":
        sys.exit(f"stopped: {msg.stop_reason}")
    return json.loads(next(b.text for b in msg.content if b.type == "text"))


TAX_SCHEMA = {
    "type": "object",
    "properties": {"categories": {"type": "array", "items": {"type": "object", "properties": {
        "id": {"type": "string"}, "name": {"type": "string"}, "description": {"type": "string"},
        "objections": {"type": "array", "items": {"type": "object", "properties": {
            "id": {"type": "string"}, "name": {"type": "string"}, "description": {"type": "string"}},
            "required": ["id", "name", "description"], "additionalProperties": False}}},
        "required": ["id", "name", "description", "objections"], "additionalProperties": False}}},
    "required": ["categories"], "additionalProperties": False,
}


def taxonomy():
    rows = all_objections()
    lines = "\n".join(f"- [{r['worldview']}] {r['topic']}: {r['summary']}" for r in rows)
    system = ("You build a taxonomy of the objections people raise against Islam in debates. It will drive a "
              "dashboard that counts how often each objection comes up, with drill-down by category.")
    user = (f"Here are {len(rows)} objections extracted from {len({r['video'] for r in rows})} debates.\n\n{lines}\n\n"
            "Group them into 10-14 categories, and within each category into canonical objections: the recurring "
            "arguments a well-read apologist would recognise as one objection (for example 'Islamic dilemma: the "
            "Quran affirms the Torah and Gospel, which contradict it', 'Aisha's age at marriage', 'Problem of "
            "evil'). Aim for 80-140 canonical objections in total. Every objection above must fit one canonical "
            "objection; include an 'Other ...' entry per category for one-offs. Names: short and plain (under 60 "
            "characters). Descriptions: one sentence. ids: short kebab-case, unique.")
    tax = ask_json(system, user, TAX_SCHEMA)
    json.dump(tax, open(D / "taxonomy.json", "w"), ensure_ascii=False, indent=1)
    print(len(tax["categories"]), "categories,", sum(len(c["objections"]) for c in tax["categories"]), "objections")


def assign(chunk=150):
    tax = json.load(open(D / "taxonomy.json"))
    ids = [o["id"] for c in tax["categories"] for o in c["objections"]]
    menu = "\n".join(f"{o['id']}: {o['name']} - {o['description']}" for c in tax["categories"] for o in c["objections"])
    path = D / "assign.json"
    done = json.load(open(path)) if path.exists() else {}
    rows = [r for r in all_objections() if r["key"] not in done]
    schema = {"type": "object", "properties": {"items": {"type": "array", "items": {"type": "object", "properties": {
        "key": {"type": "string"}, "id": {"type": "string", "enum": ids}},
        "required": ["key", "id"], "additionalProperties": False}}}, "required": ["items"], "additionalProperties": False}
    system = f"Assign each objection to the single best canonical objection id from this list:\n{menu}"
    for i in range(0, len(rows), chunk):
        part = rows[i:i + chunk]
        user = "\n".join(f"{r['key']}: [{r['topic']}] {r['summary']}" for r in part)
        got = ask_json(system, user, schema, max_tokens=16000, effort="low")
        done.update({x["key"]: x["id"] for x in got["items"]})
        json.dump(done, open(path, "w"), indent=1)
        print(f"{min(i + chunk, len(rows))}/{len(rows)}", flush=True)
    missing = [r["key"] for r in all_objections() if r["key"] not in done]
    print("assigned", len(done), "missing", len(missing))


ANSWER_SYSTEM = """You summarise how Muhammed Ali ("The Muslim Lantern"), a Muslim apologist, answers one recurring \
objection in his debates. You get the objection and excerpts from several debates where a guest raised it, each \
starting just before the objection and running a few minutes. Transcripts come from speech recognition: expect \
misheard words and Arabic terms, and speaker labels that are sometimes wrong.

Write for someone with no background in religion or philosophy, reading on a phone:
- question: the objection as the plain question a curious person would ask, at most 12 words.
- label: the question condensed to 2-5 plain words, ideally still a question ("Who created God?"), at most 28 \
characters, to float beside a lantern.
- answer: his answer in one or two short sentences, at most 40 words, in plain everyday English (no jargon; explain \
any Arabic term in a few words). State his position directly, in his voice of reasoning, not as your own verdict. \
It appears under a heading "His answer", so do not open with "He says" or "He argues"; the same goes for points.
- points: 2 to 4 short supporting points he actually makes, at most 18 words each.
- best: the number of the excerpt where he answers it most clearly and completely.
- answered: "clear" if the excerpts show a consistent answer, "partial" if they only show part of one, "none" if \
he does not really answer it in these excerpts (then keep answer to what he does say, and say so).
Only use what is in the excerpts. Do not add arguments he does not make."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "question": {"type": "string"}, "label": {"type": "string"}, "answer": {"type": "string"},
        "points": {"type": "array", "items": {"type": "string"}},
        "best": {"type": "integer"}, "answered": {"type": "string", "enum": ["clear", "partial", "none"]}},
    "required": ["question", "label", "answer", "points", "best", "answered"], "additionalProperties": False,
}


def excerpt(vid, t, host, before=10, after=240, max_words=800):
    segs = json.load(open(D / "transcripts" / f"{vid}.json"))["segments"]
    lines, words = [], 0
    for s in segs:
        if t - before <= s["start"] <= t + after:
            lines.append(f"[{mmss(s['start'])}] {'HOST' if s['speaker'] == host else 'GUEST'}: {s['text']}")
            words += len(s["text"].split())
            if words > max_words:
                break
    return "\n".join(lines)


def answer_occurrences(per=12):
    """Per canonical objection: up to `per` occurrences, one per debate, most-viewed debates first."""
    meta = {m["id"]: m for m in json.load(open(D / "meta.json"))}
    asg = json.load(open(D / "assign.json"))
    by = {}
    for r in all_objections():
        if r["key"] in asg:
            by.setdefault(asg[r["key"]], {}).setdefault(r["video"], r)  # first occurrence per debate
    return {c: sorted(v.values(), key=lambda r: -(meta[r["video"]]["views"] or 0))[:per] for c, v in by.items()}


def answers():
    """One batch request per canonical objection -> data/answers.json. Re-run to resume."""
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    tax = json.load(open(D / "taxonomy.json"))
    objs = {o["id"]: o for c in tax["categories"] for o in c["objections"]}
    path = D / "answers.json"
    done = json.load(open(path)) if path.exists() else {}
    occ = answer_occurrences()
    host = {p.stem: json.load(open(p))["host_speaker"] for p in (D / "extract").glob("*.json")}
    reqs = []
    for cid, rows in occ.items():
        if cid in done:
            continue
        o = objs[cid]
        parts = [f"Excerpt {i + 1} (guest's objection: {r['summary']})\n{excerpt(r['video'], r['t'], host[r['video']])}"
                 for i, r in enumerate(rows)]
        user = f"Objection: {o['name']}\n{o['description']}\n\n" + "\n\n".join(parts)
        reqs.append(Request(custom_id=cid, params=MessageCreateParamsNonStreaming(
            model=MODEL, max_tokens=8000,
            system=[{"type": "text", "text": ANSWER_SYSTEM, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": ANSWER_SCHEMA}})))
    c = client()
    if reqs:
        b = c.messages.batches.create(requests=reqs)
        print(b.id, len(reqs), "requests", flush=True)
        while (b := c.messages.batches.retrieve(b.id)).processing_status != "ended":
            print(b.request_counts, flush=True)
            time.sleep(60)
        for r in c.messages.batches.results(b.id):
            if r.result.type != "succeeded" or r.result.message.stop_reason != "end_turn":
                print("FAILED", r.custom_id, r.result.type)
                continue
            a = json.loads(next(x.text for x in r.result.message.content if x.type == "text"))
            row = occ[r.custom_id][max(0, min(a.pop("best") - 1, len(occ[r.custom_id]) - 1))]
            done[r.custom_id] = {**a, "clip": {"v": row["video"], "t": row["t"]}}
        json.dump(done, open(path, "w"), ensure_ascii=False, indent=1)
    if "_categories" not in done:
        menu = "\n".join(f"{x['id']}: {x['name']} - {x['description']}" for x in tax["categories"])
        schema = {"type": "object", "properties": {"items": {"type": "array", "items": {"type": "object", "properties": {
            "id": {"type": "string"}, "short": {"type": "string"}, "plain": {"type": "string"}},
            "required": ["id", "short", "plain"], "additionalProperties": False}}},
            "required": ["items"], "additionalProperties": False}
        got = ask_json("You rename categories of objections to Islam for a general audience on a phone screen.",
                       f"{menu}\n\nFor each category give short: a 1-3 word plain label (e.g. 'God exists?', "
                       "'Jesus', 'Women'), and plain: one plain-English sentence, at most 15 words, saying what "
                       "people question.", schema, max_tokens=4000, effort="low")
        done["_categories"] = {x["id"]: {"short": x["short"], "plain": x["plain"]} for x in got["items"]}
        json.dump(done, open(path, "w"), ensure_ascii=False, indent=1)
    print(len(done) - 1, "objections answered of", len(occ))


def build():
    meta = {m["id"]: m for m in json.load(open(D / "meta.json"))}
    tax = json.load(open(D / "taxonomy.json"))
    asg = json.load(open(D / "assign.json"))
    ans = json.load(open(D / "answers.json"))
    for c in tax["categories"]:
        c.update(ans["_categories"][c["id"]])
        for o in c["objections"]:
            o.update(ans.get(o["id"], {}))
    videos, objs = [], []
    for p in sorted((D / "extract").glob("*.json")):
        x, m = json.load(open(p)), meta[p.stem]
        videos.append({"id": p.stem, "title": m["title"], "date": m["date"], "duration": m["duration"],
                       "views": m["views"], "format": x["format"],
                       "worldviews": sorted({g["worldview"] for g in x["guests"]})})
        for i, o in enumerate(x["objections"]):
            k = f"{p.stem}:{i}"
            if k in asg:
                objs.append({"v": p.stem, "c": asg[k], "w": o["worldview"], "t": o["t"],
                             "s": o["summary"], "q": o["quote"]})
    json.dump({"generated": time.strftime("%Y-%m-%d"), "taxonomy": tax, "videos": videos, "objections": objs},
              open("site/site.json", "w"), ensure_ascii=False)
    print(len(videos), "videos,", len(objs), "objections -> site/site.json")


if __name__ == "__main__":
    {"submit": submit, "collect": collect, "taxonomy": taxonomy, "assign": assign, "answers": answers,
     "build": build}[sys.argv[1]]()
