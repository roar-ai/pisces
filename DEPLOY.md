# Deploying the new PISCES page

This folder replaces the contents of the `gh-pages` branch.

```bash
git clone -b gh-pages https://github.com/roar-ai/pisces.git pisces-pages && cd pisces-pages
git rm -r -q static/css static/js index.html static/videos/teaser.mp4 static/images/teaser.jpg
unzip -o /path/to/pisces_site.zip -d .     # zip root = site root
git add -A && git commit -m "Redesign project page: method animation, interactive results, comparisons"
git push origin gh-pages
```

Editing math: change `index.src.html`, then `npm i katex && node tools/build_math.js index.src.html index.html`
(equations are pre-rendered, so the live page needs no math JavaScript).
