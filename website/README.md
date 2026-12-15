# Project website

The entry point is `../index.html`; styles and figures live in this folder.
No dependencies or build step are required. The font stack uses Helvetica Neue
when installed, then Helvetica or Arial.

Preview from the repository root:

```sh
python3 -m http.server 8000
```

Open http://localhost:8000. To publish, choose **Settings → Pages → Deploy from
a branch**, select the intended branch and **/ (root)**, and save. The root
`.nojekyll` file disables Jekyll processing. Relative asset paths support the
GitHub Pages `/eSharp/` URL as well as local previews.

The four displayed figures are rendered from the author-provided originals in
`figures/`: `framework.pdf`, `dsec_result.pdf`, `mvsec_result.pdf`, and
`zero_shot.pdf`. The PDFs are preserved; the PNGs in `assets/` are web versions
without embedded captions. Captions are HTML text. The quantitative comparison
is an HTML table transcribed from the paper, with all 16 rows and eight metrics.

Source: https://arxiv.org/html/2611.08731v1 (CC BY 4.0).
These are reported paper results, not a claim that this source release reproduces them.
