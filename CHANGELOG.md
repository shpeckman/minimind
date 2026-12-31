# Changelog

All notable changes to this project are documented in this file.

## [0.1.2] - 2026-12-31

### Fixed

- finish the english cleanup

## [0.1.0] - 2026-12-31

### Added

- add the vocabulary study and choose 16k tokens

## [0.0.1] - 2026-12-31

The first release of this fork of [jingyaogong/minimind](https://github.com/jingyaogong/minimind), retargeted to English, code, SemIf/Jev decisions and PAW programs. Changes up to upstream commit `6c774d8` are upstream's.

### Changed

- Translate the Chinese comments, docstrings, prompts, system prompts, tool test data, help texts, log messages and web demo interface into English. The web demo loses its language switch, and the tokenizer's compression test measures code instead of Chinese.
- Remove the Chinese `README.md`; `README_en.md` stays as the project's README.
- Add `retarget-checklist.md`, the plan of the retarget, and record in it the progress of the Crystal port (`minimind-cr`): model, training, released-weight checks, profiling and CUDA graph decoding.
- Ignore `.venv/` and `checkpoints/`.
