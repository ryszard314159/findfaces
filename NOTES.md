# Project Notes: findfaces

## Overview
findfaces is a fast, local, privacy-respecting CLI tool to find and rank photos in a directory by face similarity. It uses InsightFace for face recognition, Click for the CLI, and SQLite for storage. The tool is designed for explicit, user-controlled operation with clear documentation and no hidden defaults.

## Key Features
- **Indexing**: Scans a directory for images, detects faces, and stores 512-dim embeddings in a SQLite database.
- **Search**: Finds and ranks photos by similarity to a target face image.
- **Stats**: Reports index statistics (file count, face count, DB size).
- **Explicit Arguments**: All commands require explicit positional arguments for directories and database files.
- **Comprehensive Help**: All options and arguments are documented; both --help and -h are supported.

## Technology Stack
- **Python 3.11+**
- **InsightFace** (face recognition backend, 512-dim embeddings)
- **Click** (CLI framework)
- **NumPy, OpenCV (opencv-python-headless)**
- **SQLite** (local index storage)

## CLI Usage
- **Index:**
  ```
  python3 findfaces.py index <DIRECTORY> <DB>
  ```
  Example: `python3 findfaces.py index ~/Pictures ~/faces.db`
- **Search:**
  ```
  python3 findfaces.py search <TARGET_IMAGE> <DB>
  ```
  Example: `python3 findfaces.py search ~/me.jpg ~/faces.db`
- **Stats:**
  ```
  python3 findfaces.py stats <DB>
  ```
  Example: `python3 findfaces.py stats ~/faces.db`

## Design Decisions
- **Embedding Size**: Only 512-dim embeddings are used (default for InsightFace). No CLI option to change this; would require custom model loading.
- **Database**: SQLite is used for simplicity, portability, and local use. MongoDB was considered but rejected as unnecessary for this use case.
- **No Defaults**: All paths (directory, db) must be provided explicitly to avoid ambiguity and ensure user control.
- **Help Output**: All commands and options are fully documented. -h and --help both work.

## Error Handling
- If the required GLIBCXX version is missing (common with InsightFace and Anaconda), update libstdc++ via conda or use system Python with newer libraries.
- The CLI prints clear error messages for missing files, directories, or empty indexes.

## Development History
- Initial brainstorming and design for a privacy-respecting, local face search tool.
- Chose Python and InsightFace for speed and accuracy.
- Implemented CLI with Click, requiring explicit arguments for all commands.
- Refined help text and argument handling based on user feedback.
- Ensured -h works as a help shortcut.
- Added stats command for index monitoring.
- Addressed InsightFace/GLIBCXX errors with troubleshooting steps.

## Outstanding Issues
- If InsightFace fails to load due to missing GLIBCXX_3.4.32, update conda's libstdcxx-ng or use system Python.
- Only 512-dim embeddings are supported unless code is modified to load a different model.

## Next Steps
- (None outstanding for MVP CLI; future work could include a web frontend or additional commands.)

## References
- See DESIGN.md for architectural details and rationale.
- See findfaces.py for the main CLI implementation.
- requirements.txt lists all dependencies.

---
This file is intended to provide all necessary context for any developer or model to continue work on the findfaces project with full background and rationale.
