![Lantern Objections](.github/social-preview.png)

# Lantern Objections

Statistics on the objections people raise in The Muslim Lantern's YouTube debates, with a plain-language summary of how Muhammed Ali answers each one. The live site is at [lantern-objections.whhite.com](https://lantern-objections.whhite.com) (a 3D lantern sky of questions) with a question-first list at [lantern-objections.whhite.com/questions.html](https://lantern-objections.whhite.com/questions.html).

## How it works

1. Download the channel's audio. `download.py` uses `yt-dlp` to list videos of at least 10 minutes from `@TheMuslimLantern` and fetches each original audio track on Modal. Downloads run through an Evomi residential proxy with a fresh US session per video because YouTube blocks cloud datacenter IPs, and the audio files are saved to a Modal volume.

2. Transcribe and tell speakers apart. `transcribe.py` converts each audio file to 16 kHz mono WAV with `ffmpeg` and runs two GPU jobs in parallel on Modal. Qwen3-ASR-1.7B with Qwen3-ForcedAligner-0.6B produces the transcript and word timestamps on H100 GPUs, while NVIDIA Nemotron-3-Diarization marks when each speaker talks on L4 GPUs. A merge step assigns each sentence to the speaker who overlapped it most and writes a JSON transcript.

3. Gather video details. `build_meta.py` fetches titles, durations, and view counts with `yt-dlp` and merges them with per-video metadata (dates, likes, comments, and descriptions) into `data/meta.json`.

4. Pull out each objection per debate. `extract.py` sends each transcript to Claude through the Anthropic Batch API. Claude works out who the host is, records each guest's worldview, and lists every distinct objection about Islam with its timestamp, short verbatim quote, topic, and one-sentence summary.

5. Group objections into a taxonomy. `extract.py` sends all extracted objections to Claude to organise recurring arguments into 10 to 14 categories and 80 to 140 canonical objections in `data/taxonomy.json`.

6. Match each objection to its group. `extract.py` passes the individual objections to Claude in chunks of 150 and maps each one to its closest canonical objection id in `data/assign.json`.

7. Summarise his answers in plain words. `extract.py` gathers transcript excerpts from up to 12 of the most-viewed debates per canonical objection, starting 10 seconds before the objection and running up to 4 minutes after. Claude writes a plain-English question, a short summary of Muhammed Ali's answer, 2 to 4 supporting points, and picks the clearest clip timestamp.

8. Build `site/site.json`. `extract.py` combines the video metadata, taxonomy, assignments, and answer summaries into one JSON file for the front end.

9. Serve the static site. `site/Dockerfile` packages `site/index.html` and `site/site.json` into an `nginx:alpine` container with gzip enabled on port 5000. The page loads `site.json` in the browser to render the Three.js lantern sky and grouped list, linking every answer back to the YouTube video at that timestamp.

## Run it yourself

What you need:

- A Modal account with secrets named `evomi-proxy` (`EVOMI_PROXY_USER`, `EVOMI_PROXY_PASS`, `EVOMI_PROXY_HOST`, `EVOMI_PROXY_PORT`) and `huggingface`.
- An `ANTHROPIC_API_KEY` in a local `.env` file.
- `uv` and `yt-dlp` installed locally.

Intermediate files live in `data/`, which is gitignored and not in the repository. Only the generated `site/site.json` is committed.

Download audio to the `lantern-audio` Modal volume:

```sh
modal run download.py --limit 5          # pilot
modal run download.py --limit 0          # whole channel
```

Transcribe and diarize on Modal, then combine the outputs:

```sh
modal run transcribe.py::asr      # these two run as separate processes, side by side
modal run transcribe.py::diar
modal run transcribe.py::combine_all   # once both are done; --ids a,b limits any stage
```

Download the merged transcripts from the Modal volume into `data/transcripts/`, place per-video metadata in `data/ids.txt` and `data/meta_raw/`, and build `data/meta.json`:

```sh
python build_meta.py
```

Run the Claude extraction, taxonomy, assignment, answer summary, and site build steps:

```sh
uv run --with anthropic python extract.py submit
uv run --with anthropic python extract.py collect
uv run --with anthropic python extract.py taxonomy
uv run --with anthropic python extract.py assign
uv run --with anthropic python extract.py answers
uv run --with anthropic python extract.py build
```

Serve the site locally with Docker:

```sh
docker build -t lantern-objections site
docker run -p 5000:5000 lantern-objections
```

## License

The code is licensed under the MIT License (see [LICENSE](LICENSE)).

The summaries in `site/site.json` describe The Muslim Lantern's public videos and link back to them. The views and content are his, and this project is not affiliated with him.
