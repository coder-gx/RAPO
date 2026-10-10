# RAPO

The official repository for the paper "Reflection Anchors for Propagation-Aware Visual Retention in Long-Chain Multimodal Reasoning" (NeurIPS 2026).

- [Project page](https://coder-gx.github.io/RAPO/)
- [Paper / arXiv](https://arxiv.org/abs/2605.09614)
- [Workshop / OpenReview](https://openreview.net/forum?id=ntMmMXGVwZ)
- [Code repository](https://github.com/coder-gx/RAPO)

## Local preview

Run from this directory:

```sh
python3 scripts/preview.py
```

Open <http://127.0.0.1:8000/RAPO/>. The preview serves `docs/` at `/RAPO/`, matching the GitHub Pages project path. No build step or package installation is required. Pass `--port 8080` to choose a different port.

## GitHub Pages

The project page is served from `docs/`. In **Settings → Pages**, use **Deploy from a branch**, **main**, and **/docs**. Updates to these files are published automatically after pushing to `main`.

The project URL is `https://coder-gx.github.io/RAPO/`.

## Editing

- `docs/index.html`: title, authors, sections, resource links, and citation.
- `docs/assets/style.css`: responsive visual layout.
- `docs/assets/script.js`: Table 1 data, backbone selector, figure viewer, and citation copying.
- `docs/assets/images/`: original-paper figures converted to web images.

All asset paths are relative so the page works under the GitHub Pages project subdirectory. The site loads without external fonts, frameworks, analytics, or API calls.
