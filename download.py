"""Download Muslim Lantern audio on Modal through an Evomi residential proxy.

modal run download.py --limit 5          # pilot
modal run download.py --limit 0          # whole channel
"""
import json, os, random, string, subprocess, time
import modal

app = modal.App("lantern-download")
vol = modal.Volume.from_name("lantern-audio", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "curl", "unzip")
    .run_commands("curl -fsSL https://deno.land/install.sh | DENO_INSTALL=/usr/local sh")
    .pip_install("yt-dlp[default]")
)
# YouTube serves auto-dubbed audio (Japanese, Malay, ...) by viewer country; keep the original track.
FORMAT = ("bestaudio[abr<=80][ext=webm][format_note*=original]/bestaudio[abr<=80][format_note*=original]/"
          "bestaudio[abr<=80][ext=webm]/bestaudio[abr<=80]/bestaudio")
CHANNEL = "https://www.youtube.com/@TheMuslimLantern/videos"


def proxy_url(session: str) -> str:
    # Evomi puts session options on the password: one sticky IP per video.
    e = os.environ
    return (f"http://{e['EVOMI_PROXY_USER']}:{e['EVOMI_PROXY_PASS']}_country-US_session-{session}_lifetime-30"
            f"@{e['EVOMI_PROXY_HOST']}:{e['EVOMI_PROXY_PORT']}")


@app.function(image=image, secrets=[modal.Secret.from_name("evomi-proxy")], timeout=60 * 30)
def egress() -> str:
    return subprocess.run(["curl", "-s", "--proxy", proxy_url("probe1234"), "https://ipinfo.io/json"],
                          capture_output=True, text=True).stdout


@app.function(image=image, secrets=[modal.Secret.from_name("evomi-proxy")],
              volumes={"/audio": vol}, timeout=60 * 30, retries=0, max_containers=8)
def fetch(video_id: str) -> dict:
    have = [f for f in os.listdir("/audio") if f.startswith(video_id + ".")]
    if have:
        return {"id": video_id, "ok": True, "skipped": True, "bytes": os.path.getsize(f"/audio/{have[0]}")}
    t = time.time()
    for attempt in range(4):  # bot checks and proxy drops are per-IP: retry on a fresh session
        session = "".join(random.choices(string.ascii_lowercase + string.digits, k=10))
        r = subprocess.run(
            ["yt-dlp", "--proxy", proxy_url(session), "-f", FORMAT,
             "--no-playlist", "--retries", "3", "-o", f"/tmp/{video_id}.%(ext)s",
             f"https://www.youtube.com/watch?v={video_id}"],
            capture_output=True, text=True)
        if not r.returncode:
            break
    files = [f for f in os.listdir("/tmp") if f.startswith(video_id + ".") and not f.endswith(".part")]
    if r.returncode or not files:
        return {"id": video_id, "ok": False, "err": (r.stderr or r.stdout)[-800:]}
    src = f"/tmp/{files[0]}"
    dst = f"/audio/{files[0]}"
    subprocess.run(["cp", src, dst], check=True)
    vol.commit()
    return {"id": video_id, "ok": True, "bytes": os.path.getsize(dst), "secs": round(time.time() - t)}


@app.local_entrypoint()
def main(limit: int = 5, probe: bool = False, ids: str = ""):
    if probe:
        print(egress.remote())
        return
    if ids:  # re-fetch specific videos (delete their audio first)
        picked = ids.split(",")
    else:
        rows = subprocess.run(["yt-dlp", "--flat-playlist", "--print", "%(id)s|%(duration)s", CHANNEL],
                              capture_output=True, text=True).stdout.split()
        vids = [i.split("|")[0] for i in rows if i.split("|")[1] not in ("NA", "None") and float(i.split("|")[1]) >= 600]
        picked = vids[:limit] if limit else vids
    results = list(fetch.map(picked, return_exceptions=True, wrap_returned_exceptions=False))
    ok = [r for r in results if isinstance(r, dict) and r.get("ok")]
    print(json.dumps([r for r in results if r not in ok], indent=1, default=str))
    print(f"{len(ok)}/{len(picked)} ok, {sum(r['bytes'] for r in ok)/1e6:.1f} MB")
