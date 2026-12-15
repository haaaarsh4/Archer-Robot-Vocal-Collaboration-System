# Archer Robot Vocal Collaboration System

<img src="assets/readme/banner-site-4k.png" alt="Archer Robot banner: Live harmony. Cree language tools. Local audio." width="100%">

Archer Robot is a local, real-time vocal collaboration system built around Plains Cree artist Archer Pechawis. A singer sings into a microphone. The system reads pitch, rhythm and vocal colour, chooses a harmony that fits the phrase, and answers with a synthesized or neural singing voice.

The same codebase runs a live stage, a browser studio and a desktop app. It also includes Cree language tools and Archer, a local chat model grounded in Archer's song notes.

## What it does

- **Live stage.** A microphone feeds a real-time path: pitch, rhythm and phrase analysis, harmony selection and vocable synthesis. An optional RVC sidecar can re-sing each layer through a trained neural voice.
- **SingSong.** Composes an instrumental accompaniment that follows a vocal.
- **MySong.** Chooses chords and renders a symbolic arrangement.
- **Cree language studio.** Cree word analysis, Cree and English translation, sentiment analysis, transcriptions, live captions and spoken playback.
- **Archer assistant.** A local model for conversation about Archer's work, song-note answers, translation, SRO and syllabics conversion, and word explanations.
- **Desktop app.** One window around the same page and backend.

<img src="assets/readme/site-system-map-4k.png" alt="System context diagram from the website: singer, browser, two model families, server.py, speakers, renderer, RVC sidecar, Ollama and FluidSynth." width="100%">

## How it works

A singer sings into a 44.1 kHz microphone. The backend reads pitch, rhythm and vocal colour, picks a harmony mode from the phrase, renders a vocable part, and plays the result through the speakers. The DSP path uses `yin` pitch tracking and a formant vocable voice on CPU, so it works without neural weights. The optional RVC sidecar can re-sing each layer through a trained neural voice. If a neural model is missing, the DSP voice still plays. `rmvpe`, the RVC sidecar and the Archer chat model need their model files.

### Mode selection

The harmony engine picks one of ten accompaniment modes with a fixed checklist. Protocol silence comes first, before any musical test.

<img src="assets/readme/site-mode-flow-4k.png" alt="Harmony mode selection flow chart from the website: protocol silence, call and response, drone, triadic harmony, contour following and timbral thickening." width="100%">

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

Open `http://localhost:8000`. On Linux or Raspberry Pi, install PortAudio first:

```bash
sudo apt-get install portaudio19-dev python3-pyaudio ffmpeg
```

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

Web search is on by default in `config/config.yaml` (`chat.web_search.mode: auto`). Set `chat.web_search.mode: off` to keep chat fully local.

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

## Desktop app

The studio also runs as a desktop app: one window, the same page, the same backend. The window is a Chromium view of `http://127.0.0.1:8010/`, and the backend is this repository's own `server.py`. While the app runs, `http://localhost:8010` serves the site on that machine.

```bash
cd desktop
npm install
npm run start:dev
```

Stage the app tree and build the installers:

```bash
python3 desktop/scripts/build_app.py
cd desktop && npx electron-builder --linux --config electron-builder.yml
```

The files land in `desktop/dist/`: `Archer Robot Setup 1.0.0.exe` for Windows, `Archer Robot-1.0.0.dmg` for macOS, and the Linux AppImage and `.deb`. Each file is about 22 GB, because the models travel inside it. For Linux, either make the AppImage executable and open it, or run `sudo apt install ./archer-robot_1.0.0_amd64.deb`. `.github/workflows/desktop.yml` builds all three from one tag.

The private-access door is for the website only. The app window writes the studio's own session stamp before the page loads (`desktop/preload.js`), so the studio opens directly. A browser at `http://localhost:8010` is still asked for the password.

## Data and credits

- Archer Pechawis's song notes and project text are used with permission and are project-owned.
- Collaborators: Sara Diamond, Archer Pechawis, Orus Mateo Castaño Suárez, Harsh Upadhyay and Joshua Pothen.
- The Cree text corpus draws on EdTeKLA's Indigenous Languages Corpora, the Plains Cree Figurative Language corpus, Cree Wikipedia, FineWeb-2, FinePDFs, FineTranslations, GlotCC, GlotStoryBook, Tatoeba, the Plains Cree phrase recordings, the project's aligned pairs, Watkins 1865, and public-domain books from the Internet Archive. Every source is recorded with its licence, dialect, and script in the training ledger.
- Cree singing recordings used for SingSong and voice work come from YouTube uploads marked Creative Commons Attribution. Attribution and licence metadata are stored in `data/cree_songs/metadata.jsonl`. Consent is separate from a licence; do not publish a voice model without the singer's permission.
- MUSDB18-HQ is used under its research licence. VocalSet is used for voice training. These datasets are not redistributed in this repository.
- RVC, HuBERT, RMVPE, Whisper, Vosk, RoBERTa, and the ALTLab analyzer remain under their own licences.

## Known limitations

**Cree speech recognition runs; its accuracy is the limit.** A request tagged `cr`, `crk` or `cree` is read by `analysis/cree_asr.py` (MMS-1b-all with both `crk` adapters, a corpus lexicon, a character model and constrained search), and never by Whisper. On a sung Cree test phrase, `/api/transcribe` returned `wata akonikê` and `/api/transcribe/annotated` returned `watê nohkonikê`, with per-phrase confidence 0.45-0.50: a reading of the syllables, not a transcript to quote. Treat Cree speech output as a draft and check it with a speaker. The live caption socket previews a rolling 8-second window re-read every 2.5 seconds, so the Cree preview arrives seconds late.

**Cree translation is measured, better than it was, and still a draft.** The served transformer is scored on 54 held-out rows that do not appear in the training corpus. Before this pass: chrF++ 5.66, BLEU 0.11, 7.6 words per output where the references average 17.6, and a looped hypothesis. Now: chrF++ 10.08, BLEU 0.31, 17.9 words (a length ratio of 1.02), no looped hypothesis. The gain is decoding, not new weights: beam 8, a length penalty of 1.65, a four-token repeat guard, and a step budget that follows the source length. The checkpoint is still a 6-million-parameter model trained on 11k-18k pairs, so it will miss phrases it has not seen. A wider model was retrained on the cleaned corpus (30 epochs, 11,374 pairs) and scored worse on the same held-out rows, so the shipped weights are unchanged.

**The neural voice converts every harmony layer on its own.** `_render_track_offline` keeps one buffer per voice, calls the sidecar once per layer, and sums the converted layers at the levels they were rendered at. A layer whose conversion fails keeps its DSP audio. Measured on `00_input.mp3` with the 7-voice `unison_shadowing` texture: 7 layers, 7 converted on their own, round-robin over 3 models, 22.6s total inside a 35-second render.

**Voice provenance is recorded, and permission is not granted.** [`docs/voice-provenance.json`](docs/voice-provenance.json) records what the repository can prove about each trained voice and marks everything it cannot as unknown. The release gate stays closed until the singer's permission is in writing.

## Licence

The repository code and the third-party data and models have separate terms. Check the source and model documentation before redistributing weights, audio, or derived datasets.
