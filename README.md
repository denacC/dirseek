<div align="center">

# dirseek

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-3776AB?logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/platform-Linux-555)

</div>

dirseek indexes the documents on your computer (PDF, Word, PowerPoint, OpenDocument, text and Markdown) and allows you to find them based on their content and meaning. It combines classic keyword search with local AI models that understand meaning, so a search for *"Economy"* also finds a PDF that talks about *"inflation, interest rates etc."* Everything runs on your own machine: no cloud, no account, and no document ever leaves your computer.

<p align="center">
  <img src="docs/screenshots/menu.png" alt="dirseek start screen with the list of commands" width="100%">
</p>

## Contents

- [Commands](#commands)
- [Tech stack](#tech-stack)
- [How the models work](#how-the-models-work)
- [Hardware requirements and limitations](#hardware-requirements-and-limitations)
- [Configuration](#configuration)

## Commands

Run `dirseek` without arguments to open the interactive shell. Type `/` to see every command, <kbd>Tab</kbd> completes commands, folder names and file names, and <kbd>↓</kbd> from the input field reaches the live indexing switch in the bottom right corner.

### /init

Creates the local database (`~/.local/share/dirseek/dirseek.db`) and the configuration folder (`~/.config/dirseek/`). Run it once after installation. Running it again is safe: existing data remains untouched.

### /source <small>`add` · `list` · `remove`</small>

Manages the folders whose documents are searched.

| Command | What it does |
|---|---|
| `/source add <path>` | Adds a folder. `/source add all` adds your whole home folder. |
| `/source list` | Lists added folders with the number of indexed and skipped documents. |
| `/source remove <path>` | Removes a folder and its index. The original files remain untouched. |

### /scan

Counts the supported documents in your folders, per file type, without indexing anything. Useful to see how much work `/index` will have before you start it.

### /index

Reads every supported document, extracts its text, splits it into passages and turns each passage into a vector with the embedding model. The first run processes everything; later runs only process files that are new or have changed, and remove files that were deleted. A progress bar shows the current file.

dirseek skips what is not useful to search:

- hidden folders, and everything listed in `.gitignore` files;
- dependency and build folders (`node_modules`, `venv`, `site-packages`, `dist`, `build`, `target` and similar) and installed software;
- license and changelog files (`LICENSE`, `CHANGELOG`, `CONTRIBUTING` and similar);
- files larger than 50 MB and PDFs with more than 200 pages (both limits are configurable).

### /search <small>`<query>`</small>

Searches by keywords and by meaning at the same time and shows the best documents with their relevance score, size and path.

- No quotes are needed: `/search Economy`.
- Put a phrase in quotes to require it word for word: `/search "notice period" contract`.
- Bosnian, Croatian and Serbian spelling is handled: a query typed without diacritics (`racun`, `dj`) also finds `račun` and `đ`.
- `--limit 20` shows more results (default 10); `--threshold 0.3` shows only results above a relevance score from 0 to 1.

When a search finds fewer documents than the limit, dirseek can ask a local language model (Qwen) to read the remaining candidates and suggest documents the main search missed. You choose which suggestions to keep. This step is optional and needs Ollama.

### /folder <small>`save` · `list` · `show` · `update` · `rename` · `exclude` · `remove`</small>

Saves search results as virtual folders. They appear in `~/dirseek/` and in your file manager, each one containing links to the original documents, so nothing is copied or moved.

| Command | What it does |
|---|---|
| `/folder save` | Saves a search from this session as a folder. `--all` saves every search, named after its query. |
| `/folder list` | Lists saved folders and how many documents were added or changed since each folder was last updated. |
| `/folder show <name>` | Shows the files in a folder. |
| `/folder update <name>` | Indexes new documents, runs the folder's search again and shows which files would be added or removed; you accept or reject the changes. `--all` updates every folder. |
| `/folder rename <name>` | Renames a folder. |
| `/folder exclude <name> <file>` | Removes a file from a folder and keeps it out of future updates. |
| `/folder remove <name>` | Deletes a folder. The original files remain untouched. `--all` deletes every folder. |

The `~/dirseek/` folder is read-only: folders are managed only through these commands.

### /locate <small>`<name>`</small>

Finds where an installed application lives: its program file, its folder and the size on disk. It looks at desktop entries, Flatpak and Snap packages, understands localized names and suggests close matches for typos. The paths are clickable and open the folder.

### /status

Shows the database location, the number of folders, indexed and skipped documents, passages, saved folders, the last index change, whether `~/dirseek/` is mounted, and the state of live indexing.

### /clear and /exit

`/clear` clears the screen and shows the commands again. `/exit` closes dirseek, stops live indexing, unmounts `~/dirseek/` and frees all memory used by the models.

### Live indexing

While the interactive shell is open, dirseek watches your folders and indexes new, changed and deleted documents a few seconds after they are saved. The bottom right corner shows the current state; press <kbd>↓</kbd> and <kbd>Enter</kbd> to turn it off or on.

## Tech stack

| Area | Technology |
|---|---|
| Language | Python 3.12+ |
| Terminal interface | Typer (commands), prompt_toolkit (interactive shell, completion), Rich (panels, colours, progress) |
| Storage and keyword search | SQLite with FTS5 full-text search and BM25 ranking, versioned schema migrations |
| Text extraction | PyMuPDF (PDF), python-docx, python-pptx, odfpy, lxml |
| AI models | PyTorch, sentence-transformers, Hugging Face models (`BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`) |
| Optional LLM check | Ollama with `qwen3.5:4b` |
| Virtual folders | FUSE through pyfuse3 and Trio |
| Live indexing | Linux inotify (through ctypes) and a background thread |
| Background service | Unix domain socket server that keeps the models loaded between searches |
| Quality | pytest (500+ unit and integration tests), Ruff, GitHub Actions CI |

## How the models work

dirseek uses two specialised models for search and an optional third one for a second opinion. All of them run locally.

**1. Embedding model: `BAAI/bge-m3`.** During indexing every document is split into passages of about 256 tokens that overlap a little, so a sentence is never cut in half without context. The model turns each passage into a vector of 1024 numbers that describes its meaning. Passages about the same topic get similar vectors even when they use different words or languages. The vectors are stored in SQLite next to the text.

**2. Reranker: `BAAI/bge-reranker-v2-m3`.** Comparing vectors is fast but approximate. The reranker is a cross-encoder: it reads the query and a passage *together* and returns how well the passage answers the query, as a score from 0 to 1. It is far more precise, but too slow to run on every passage, so it only reorders the best candidates.

**3. Optional second opinion: Qwen through Ollama.** A small language model reads short excerpts of the documents that did not make it into the results and answers which ones are really about the topic.

**How a search works.** The query is first expanded with spelling variants (č/c, đ/dj) and then searched in two ways at once. Keyword search (SQLite FTS5 with BM25) catches exact names, numbers and rare words; meaning search catches synonyms and paraphrases. Their two rankings are merged with Reciprocal Rank Fusion, and the reranker decides the final order. Documents below the relevance threshold are dropped, so an unrelated query returns nothing instead of random files.

**Memory management.** The models stay in system RAM and are moved to the graphics card only while they compute, then released after three seconds of inactivity. A query vector is computed on the CPU, which takes about 0.15 s. Qwen is unloaded right after each check. Measured on an RTX 3050 (6 GB):

| State | GPU memory used by dirseek |
|---|---|
| Idle, before the first search | 0 MB |
| During a search or indexing | ~1.3 GB |
| A few seconds later | ~110 MB (CUDA context only) |

## Hardware requirements and limitations

The search quality comes from two large models (about 570 million parameters each), so speed depends heavily on the hardware.

| | Minimum | Recommended |
|---|---|---|
| RAM | 8 GB | 16 GB |
| Graphics card | none (CPU only) | NVIDIA with 4 GB or more (6 GB or more for Qwen) |
| Disk | 6 GB (models and CPU PyTorch) | 12 GB (models, CUDA PyTorch and Qwen) |

Measured speed:

| Task | NVIDIA RTX 3050 laptop | CPU only (6-core laptop) |
|---|---|---|
| Indexing | ~35 passages/s | ~2 passages/s |
| One search | ~1.3 s | ~40 s |

**Without an NVIDIA graphics card** the default models work, but slowly: indexing 1,000 passages takes about 8 minutes, and a single search takes up to a minute because of the reranker. AMD and Intel graphics cards are not used; dirseek falls back to the CPU on them. On a weaker computer, switch to smaller models in `~/.config/dirseek/config.toml`:

```toml
embedding_model = "intfloat/multilingual-e5-small"
reranker_model = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
second_opinion = false
```

Measured on the same CPU, this makes indexing about **11 times faster** (~23 passages/s), and a search takes **about 3 seconds**. The results are noticeably less precise, especially for longer or more abstract queries. Run `/index` after changing the embedding model, so the documents are processed again with the new one.

**Qwen** needs about 3.5 GB of graphics memory to answer in a few seconds. On the CPU it works but each check can take a minute or more, so on weaker computers keep `second_opinion = false`.

## Configuration

Settings are read from `~/.config/dirseek/config.toml`. Every key is optional.

```toml
max_file_size_mb = 50
max_pdf_pages = 200
ignore = ["Archive", "*.tmp"]
embedding_model = "BAAI/bge-m3"
reranker_model = "BAAI/bge-reranker-v2-m3"
rerank_threshold = 0.05
device = "auto"
watch = true
second_opinion = true
ollama_model = "qwen3.5:4b"
ollama_url = "http://127.0.0.1:11434"
```

| Key | Meaning |
|---|---|
| `max_file_size_mb`, `max_pdf_pages` | Larger files are skipped during indexing. |
| `ignore` | Extra folder or file patterns to skip, in `.gitignore` style. |
| `embedding_model` | `BAAI/bge-m3`, or `intfloat/multilingual-e5-small`, `-base` or `-large`. |
| `reranker_model` | Any sentence-transformers cross-encoder. |
| `rerank_threshold` | Minimum relevance (0 to 1) for a document to be shown. |
| `device` | `auto` uses an NVIDIA graphics card when available; `cpu` forces the CPU. |
| `watch` | Start live indexing together with the shell. |
| `second_opinion` | Offer the Qwen check when a search finds few documents. |
| `ollama_model`, `ollama_url` | Which Ollama model to use and where Ollama runs. |
