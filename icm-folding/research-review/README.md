# Folding experiment review

[Open the Word report](folding-experiments-review.docx), prepared December 8, 2026. It reviews the eligible historical experiment families, strategies that reduced at least some folding, conditional or failed results, unresolved questions, mechanism hypotheses, and proposed extensions to higher-dimensional states and realistic observations.

## Exact-observation scope

The user requires the exact same observations for alignment and SIGReg, not merely independent batches from a common dataset. The report therefore omits empirical results from separate-minibatch studies and from split-source/distribution studies. Extra-observation global mining is conservatively excluded. Alternative-objective runs without SIGReg are retained as comparisons. Weighting the shared observations is allowed and is described explicitly. Mathematical constructions are separated from empirical evidence; prospective work is not described as completed validation.

The existing dimensional experiment results do not meet this strict filter, so the dimensional section is a proposed matched-observation test program. No general fold-removal method is claimed. Training from initialization, transient-fold resolution, repair of an existing checkpoint and mathematical guarantees are distinguished.

## Sources and reproduction

- [Authoring content](review-content.json).
- [Word builder](build_review.py), using the bundled `python-docx` runtime returned by `load_workspace_dependencies`.
- [Source hashes and inclusion/exclusion audit](source-audit.json).
- [Document and layout verification](verification.json).

Rebuilding the source audit requires the original workspace, including the local unfinished protocol; a portable checkout should treat the archived audit as evidence rather than claim a new source verification. Run `build_review.py` in that original workspace with the bundled Python, then render with the documents skill's `render_docx.py` and inspect every page. Rendered QA pages and the renderer's intermediate PDF stay outside this research folder. The Word document is the deliverable. Source citations are pinned to research commit `347aa25` where available; the unfinished label-free protocol is identified by a local source locator rather than a nonexistent public link.

No experiment or training run was added by this synthesis. The report's empirical evidence is restricted by the user's scope; it is not an exhaustive restatement of excluded historical conclusions.
