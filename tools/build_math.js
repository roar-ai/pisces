// Usage: npm i katex && node tools/build_math.js index.src.html index.html
// Pre-renders \( ... \) and $$ ... $$ in index.src.html with KaTeX -> index.html (no runtime math JS).
const fs = require('fs');
const katex = require('katex');
const [src, out] = process.argv.slice(2);
let html = fs.readFileSync(src, 'utf8');
const opts = { throwOnError: true, strict: 'ignore', output: 'html' };
html = html.replace(/\$\$([\s\S]+?)\$\$/g, (_, tex) => katex.renderToString(tex.trim(), { ...opts, displayMode: true }));
html = html.replace(/\\\(([\s\S]+?)\\\)/g, (_, tex) => katex.renderToString(tex.trim(), { ...opts, displayMode: false }));
fs.writeFileSync(out, html);
console.log('wrote', out, html.length, 'bytes');
