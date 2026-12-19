# Repository instructions

Do not commit changes without the user's explicit authorization. Ask for clarification before making uncertain changes.

## Review major architecture changes

For PRs into main, run `python3 Scripts/architecture_review.py detect origin/main HEAD` against the committed PR branch. Review the actual diff for changes to the experimental path, too. A new or removed entry point, a changed stage handoff, a new persistence boundary or a change to which data reaches training, evaluation or XAI is major. Routine tuning, logging, tests, formatting and implementation fixes that preserve those contracts need no diagram work.

For major changes, require the [architecture update procedure](docs/architecture/README.md) during review. Use the `architecture-major` PR label when the detector misses a boundary. Check the automated update before doing duplicate work. If automation is unavailable or cannot verify the claims, retrace the source, install the pinned Archify skill and regenerate both artifacts manually. Review the claims and citations before accepting them. Keep the diagram in a separate commit after the reviewed source commit when authorized. Treat stale or failed output as a blocking finding. Never run training for a diagram review.
