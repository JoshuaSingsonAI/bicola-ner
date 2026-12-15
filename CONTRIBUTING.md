# Contributing to BicolaNER

Thank you for helping improve Named Entity Recognition resources for **Central Bikol**, a low-resource Philippine language!

## How to Contribute
1. Fork the repository and create a feature branch (`git checkout -b feat/your-improvement`).
2. Follow the entity tagging schema (`PER`, `ORG`, `LOC`) documented in `README.md`.
3. Ensure all `.jsonl` files pass the dataset integrity tests before opening a Pull Request:
   ```bash
   pytest tests/
   ```
4. Open a Pull Request describing your changes, data source attribution, and evaluation impact.

## Data Ethics & Attribution
- Do not commit personal/private data (PII) or copyrighted full-text corpora without attribution and academic/research justification.
- Keep commits clean of local file paths, credentials, or `.env` files.
