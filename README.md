# Archer Robot Vocal Collaboration System

A real-time system in which a robot listens to a singer and harmonizes back with synthesized and neurally rendered vocables. The same repository also runs a research web application for Cree language tools, sentiment analysis, transcription, and a notes-grounded assistant.

The project is part of the **Abundant Intelligences** research program.

## Collaborators

- **Sara Diamond** ([LinkedIn](https://www.linkedin.com/in/sadiamond))
- **Archer Pechawis** ([website](http://apxo.net/))
- **Orus Mateo Castaño Suárez** ([website](https://orusmateo.com/))
- **Harsh Upadhyay** ([website](http://www.harshupadhyayy.com/))
- **Joshua Pothen** ([website](https://www.joshuapothen.com/))

## What it does

There are two ways to run the project. They share the audio, synthesis, and language code.

1. **Live performance.** A microphone feeds a real-time pipeline: pitch detection, rhythm and phrase tracking, a harmony engine, and a vocable synthesizer. The synthesized part can be re-skinned through a trained neural singing voice.
2. **Web application.** `server.py` runs a FastAPI server and a browser frontend with the live pipeline plus Cree word analysis, Cree and English translation, sentiment analysis, offline transcription, live captions, and a notes-grounded chat assistant.

### Live pipeline

```
mic -> AudioCapture -> Preprocessor -> PitchDetector (yin or rmvpe)
                                     -> RhythmAnalyzer
                                     -> CreeTokenizer
                                             |
                                     HarmonyEngine.decide()
                                             |
                                 VocableSynthesizer.synthesize()
                                             |
                        [optional] Neural Timbre Converter (RVC sidecar)
                                             |
                                     TimingSync -> speaker
```

The DSP synthesizer works without any downloaded model. `yin` pitch tracking runs on CPU. `rmvpe` and the neural voice converter require the model files listed below.

### Web application

| Feature | Endpoint | Backend |
|---|---|---|
| Cree word analysis | `/api/cree/analyze`, `/api/cree/health` | ALTLab Plains Cree finite-state analyzer |
| Cree to English translation | `/api/translate`, `/api/translate/health` | Project transformer in `translation/` |
| Sentiment analysis | `/api/sentiment`, `/api/sentiment/health` | RoBERTa, VADER fallback |
| Track transcription | `/api/transcribe`, `/api/transcribe/annotated` | faster-whisper, or Meta MMS-1b-all with the two `crk` adapters when the language is Cree |
| Cree transcription | `/api/cree/transcribe`, `/api/cree/transcribe/health` | Meta MMS-1b-all with the two `crk` adapters |
| Live captions | `ws://.../ws/live-transcribe` | Vosk for English, MMS-1b-all for Cree (`?language=crk`) |
| Neural voice rendering | `/api/neural/render-track`, `/api/neural/convert-track` | RVC sidecar |
| Pitch analysis | `/api/pitch/analyze-track` | yin or rmvpe |
| Notes assistant | `/api/chat` | Local Archer model through Ollama or llama.cpp |

Speech recognition is bilingual. An English request goes to faster-whisper, or to Vosk on the live socket. A request tagged `cr`, `crk` or `cree` goes to `analysis/cree_asr.py` instead: MMS-1b-all with both `crk` adapters, a lexicon and character model built from the project corpus, and constrained search, so it can only write nêhiyawêwin. Whisper is never asked to read Cree, because it answers in English when it does. The live Cree preview re-reads a rolling window instead of streaming frame by frame, so it arrives a few seconds late.

The desktop app serves the same page from the same backend, so the speech and
audio behaviour is identical. See [Desktop app](#desktop-app).

## Quick start

Requirements: Python 3.12, and `ffmpeg` on the system path.

```bash
git clone https://github.com/haaaarsh4/Archer-Robot-Vocal-Collaboration-System.git
cd Archer-Robot-Vocal-Collaboration-System
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python server.py
```

`requirements.txt` is the single dependency list for the whole project.

Open `http://localhost:8000`. On Linux or Raspberry Pi, install PortAudio first:

```bash
sudo apt-get install portaudio19-dev python3-pyaudio ffmpeg
```

`requirements.txt` includes the full runtime set: speech, translation, sentiment,
neural voice, training and build tools.

Download the public model files once:

```bash
python scripts/downloads/download_whisper_model.py
python scripts/downloads/download_vosk_model.py
python scripts/downloads/download_sentiment_model.py
python scripts/downloads/download_rvc_core_models.py
python scripts/downloads/download_cree_model.py
```

The Cree morphological analyzer is a separate release from ALTLab. Download `crk-descriptive-analyzer.hfstol` from the `UAlbertaALTLab/plains-cree-fsts` releases page and place it at `data/models/crk-descriptive-analyzer.hfstol`. The `hfst` binding is included in `requirements.txt`.

The Cree and English translation model uses project files in `data/models/transformer_mt.pt`, `data/models/spm.model`, and `data/models/spm_config.json`. These are not public downloads.

The neural singing voice runs as a sidecar from the same environment:

```bash
python neural_env/rvc_server.py
```

The sidecar listens on `127.0.0.1:8801` by default. Set `synthesis.neural.enabled: false` in `config/config.yaml` to run without it.

## The Archer model

The chat assistant runs one local model trained for this project. The same weights handle conversation about Archer's work, answers from the song notes, English and Cree translation, SRO and syllabics conversion, and word explanations.

The supported training path is the Colab notebook [`training/notebooks/Cree_LLM_Training.ipynb`](training/notebooks/Cree_LLM_Training.ipynb), generated from [`training/cree_llm/`](training/cree_llm/) with `python training/cree_llm/build_notebook.py` (`--check` verifies it is current).

The model is a research preview. Its held-out Cree translation scores are low, and its output should be reviewed by a fluent speaker before publication. It is not a substitute for an Elder or a fluent speaker.

## Training

| System | Source |
|---|---|
| Archer Cree assistant | `training/notebooks/Cree_LLM_Training.ipynb`, `training/cree_llm/`, `chat/` |
| SingSong accompaniment | `sing_song/`, `synthesis/` |
| Cree SingSong data | `data/cree_songs/`, `data/cree_singsong/`, `scripts/downloads/` |
| MySong accompaniment | `mysong/`, `tools/build_autoharmonizer_corpus.py` |

The SingSong and MySong systems are separate from the live RVC voice path. SingSong composes an instrumental that follows a vocal. MySong chooses chords and renders a symbolic arrangement. RVC re-sings an existing performance.

## Project layout

```
analysis/       pitch, rhythm, phonetics and corpus tools
assets/         site art, neural voice models, local LLM files
chat/           assistant API, retrieval and local LLM client
config/         configuration and loader
core/           audio capture, preprocessing, pipeline and timing
data/           all non-code data: corpora, song notes and the local model cache
docs/           voice provenance records
frontend/       browser application and static assets
logs/           runtime logs (not tracked)
mysong/         symbolic accompaniment system
neural_env/     RVC neural voice sidecar
scripts/        setup and download helpers
sing_song/      SingSong implementation
synthesis/      harmony engine and vocable synthesis
tools/          build utilities
training/       Cree LLM notebook sources
translation/    Cree and English translation model
server.py       FastAPI application
```

## Desktop app

The studio also runs as a desktop app: one window, the same page, the same
backend. The window is a Chromium view of `http://127.0.0.1:8010/`, and the
backend inside the app is this repository's own `server.py`. **The website is
not replaced.** While the app runs, `http://localhost:8010` serves the site on
that machine, and **Studio → Open in browser** in the app opens it.

```bash
cd desktop
npm install
npm run start:dev      # uses this checkout's .venv
```

To build an installer, stage the app tree first (one portable Python runtime,
the code, and every model), then pack it:

```bash
python3 desktop/scripts/build_app.py          # about 32 GB staged, once per build
cd desktop && npx electron-builder --linux --config electron-builder.yml
```

Use `--mac` or `--win` instead of `--linux` on those systems: a `.dmg` can only
be made on macOS and a signed `.exe` only on Windows.
`.github/workflows/desktop.yml` builds all three from one tag.

The files land in `desktop/dist/`, one per platform:

| Your computer | File |
|---|---|
| Windows 10 or 11, 64-bit | `Archer Robot Setup 1.0.0.exe` |
| macOS, Apple silicon or Intel | `Archer Robot-1.0.0.dmg` |
| Linux, no install step | `Archer Robot-1.0.0.AppImage` |
| Linux, installed | `archer-robot_1.0.0_amd64.deb` |

Each file is about 22 GB, because the models travel inside it.

**Linux, no install:** the AppImage is one file. `chmod +x
"Archer Robot-1.0.0.AppImage"` once, then open it.

**Linux, installed:** `sudo apt install ./archer-robot_1.0.0_amd64.deb`. It adds
the menu entry, the icon and `sudo apt remove archer-robot` as the uninstaller.

**All three, as downloads:** push a tag (`git tag desktop-v1.0.0 && git push
origin desktop-v1.0.0`). `.github/workflows/desktop.yml` builds Windows, macOS
and both Linux files, cuts each into 1900 MiB parts (GitHub refuses a release
asset over 2 GB), and makes a release page with join instructions and
`SHA256SUMS.txt`.

What the installer contains: the Python runtime, the full model set
(`data/models`, `assets/rmvpe`, the three trained voices, the Archer GGUF
files), the frontend and the backend. What it does not contain: the training
corpora unless staged with `--with-corpora`, and Ollama, which the chat panel
needs and which the user installs.

One thing a user will meet on first open, and it is expected: the app is
unsigned, so macOS makes them right-click → Open once and Windows shows
SmartScreen until the publisher is known.

The private-access door (the site password) is for the **website only**. The app
window writes the studio's own session stamp before the page loads
(`desktop/preload.js`), so the studio opens directly. A browser at
`http://localhost:8010` is still asked for the password, and the app's
**Open in browser** item opens that gated page.

## Data and credits

- Archer Pechawis's song notes and project text are used with permission and are project-owned.
- The Cree text corpus draws on EdTeKLA's Indigenous Languages Corpora, the Plains Cree Figurative Language corpus, Cree Wikipedia, FineWeb-2, FinePDFs, FineTranslations, GlotCC, GlotStoryBook, Tatoeba, the Plains Cree phrase recordings, the project's aligned pairs, Watkins 1865, and public-domain books from the Internet Archive. Every source is recorded with its licence, dialect, and script in the training ledger.
- Cree singing recordings used for SingSong and voice work come from YouTube uploads marked Creative Commons Attribution. Attribution and licence metadata are stored in `data/cree_songs/metadata.jsonl`. Consent is separate from a licence; do not publish a voice model without the singer's permission.
- MUSDB18-HQ is used under its research licence. VocalSet is used for voice training. These datasets are not redistributed in this repository.
- RVC, HuBERT, RMVPE, Whisper, Vosk, RoBERTa, and the ALTLab analyzer remain under their own licences.

## Known limitations

Each line below says what is true now, what it was, and the command that
reproduces the number. None of them is a promise about the future.

**Cree speech recognition runs; its accuracy is the limit.** A request tagged
`cr`, `crk` or `cree` is read by `analysis/cree_asr.py` (MMS-1b-all with both
`crk` adapters, a corpus lexicon, a character model and constrained search), and
never by Whisper, which answers sung Cree with English words. The live caption
socket takes the same tag and previews a rolling 8-second window re-read every
2.5 seconds, so the Cree preview arrives seconds late rather than instantly as
the English one does. On a sung Cree test phrase,
`/api/transcribe` returned `wata akonikê` and `/api/transcribe/annotated` returned
`watê nohkonikê`, with per-phrase confidence 0.45-0.50: a reading of the syllables,
not a transcript to quote.
Treat Cree speech output as a draft and check it with a speaker.

**Cree translation is measured, better than it was, and still a draft.** The
served transformer is scored on 54 held-out rows that do not appear in the
training corpus. Before this pass: chrF++ 5.66, BLEU 0.11,
7.6 words per output where the references average 17.6, and a looped hypothesis.
Now: chrF++ 10.08, BLEU 0.31, 17.9 words (a length ratio of 1.02), no looped
hypothesis. The gain is decoding, not new weights: the search now uses beam 8, a
length penalty of 1.65, a four-token repeat guard, and a step budget that follows
the source length. The checkpoint is still a 6-million-parameter model trained on 11k-18k pairs, so
it will miss phrases it has not seen, and its output is a draft. A wider model
was retrained in this pass on the cleaned corpus
(`translation/train_mt_clean.py`, 30 epochs, 11,374 pairs) and scored worse on
the same held-out rows, so the shipped weights are unchanged. That trainer was
corrected in the same pass: it now segments Cree input with Morfessor exactly as
the served model expects, which is why its earlier checkpoints answered one
repeated word for every sentence. Retraining again is a data problem, not a
setting.

**The neural voice converts every harmony layer on its own.** `_render_track_offline`
keeps one buffer per voice, calls the sidecar once per layer (round-robin over the
configured models), and sums the converted layers at the levels they were rendered
at. A layer whose conversion fails keeps its DSP audio, so an ensemble degrades to
"some voices are the trained voice", never to silence. Measured on `00_input.mp3`
with the 7-voice `unison_shadowing` texture: `[neural render] 7 layer(s), 7 converted
on their own (voice(s) 0, round-robin over 3 models), 22.6s total (...), mixed at
their rendered levels` inside a 35-second render.

**Voice provenance is recorded, and permission is not granted.**
[`docs/voice-provenance.json`](docs/voice-provenance.json) records what the
repository can prove about each trained voice (sha256, retrieval index, config
slot, absence from git) and marks everything it cannot (`source_recording`,
`consent_status`, `redistribution_allowed`) as unknown. The release gate stays
closed until the singer's permission is in writing.

## Licence

The repository code and the third-party data and models have separate terms. Check the source and model documentation before redistributing weights, audio, or derived datasets.
