"""Merge flat-playlist durations/views with per-video details into data/meta.json."""
import json, re, subprocess

flat = {}
out = subprocess.run(["yt-dlp", "--flat-playlist", "--print", "%(id)s\t%(duration)s\t%(view_count)s\t%(title)s",
                      "https://www.youtube.com/@TheMuslimLantern/videos"], capture_output=True, text=True).stdout
for line in out.splitlines():
    i, dur, views, title = line.split("\t", 3)
    flat[i] = {"duration": int(float(dur)) if dur not in ("NA", "None") else None,
               "views": int(views) if views.isdigit() else None, "title": title}

meta = []
for i in open("data/ids.txt").read().split():
    d = json.load(open(f"data/meta_raw/{i}.json")).get("data") or {}
    m = re.match(r"(\d{4})年(\d{1,2})月(\d{1,2})日", d.get("date_text") or "")
    num = lambda s: int(re.sub(r"\D", "", s)) if s and re.sub(r"\D", "", s) else None
    f = flat.get(i, {})
    meta.append({"id": i, "title": f.get("title") or d.get("title"),
                 "date": f"{m[1]}-{int(m[2]):02d}-{int(m[3]):02d}" if m else None,
                 "duration": f.get("duration"), "views": f.get("views") or num(d.get("view_count_text")),
                 "likes": num(d.get("like_count_text")), "comments": num(str(d.get("comment_count") or "")),
                 "description": (d.get("description") or "")[:2000],
                 "url": f"https://www.youtube.com/watch?v={i}"})
json.dump(meta, open("data/meta.json", "w"), ensure_ascii=False, indent=1)
print(len(meta), "videos;", sum(1 for x in meta if x["date"]), "with dates;",
      min(x["date"] for x in meta if x["date"]), "to", max(x["date"] for x in meta if x["date"]))
