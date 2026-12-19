'use strict';
const fs = require('node:fs');
const path = require('node:path');
const root = __dirname;
const input = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
const mime = file => ({ '.png':'image/png','.jpg':'image/jpeg','.jpeg':'image/jpeg','.woff':'font/woff','.woff2':'font/woff2','.ttf':'font/ttf','.otf':'font/otf' }[path.extname(file).toLowerCase()] || 'application/octet-stream');
const dataUri = file => `data:${mime(file)};base64,${fs.readFileSync(file).toString('base64')}`;
function inlineCss(file) {
  const abs = path.join(root, file);
  return fs.readFileSync(abs, 'utf8').replace(/url\(\s*(['"]?)([^'")]+)\1\s*\)/g, (all, quote, src) => {
    if (/^(data:|https?:|#)/i.test(src)) return all;
    const target = path.resolve(path.dirname(abs), src);
    if (!target.startsWith(root + path.sep)) throw new Error(`CSS asset escapes source directory: ${src}`);
    return `url("${dataUri(target)}")`;
  });
}
function inlineScript(file) {
  const target = path.resolve(root, file);
  if (!target.startsWith(root + path.sep)) throw new Error(`Script escapes source directory: ${file}`);
  return fs.readFileSync(target, 'utf8').replace(/<\/script/gi, '<\\/script');
}
function decodeEntities(text) {
  return text.replace(/&amp;/g,'&').replace(/&lt;/g,'<').replace(/&gt;/g,'>').replace(/&quot;/g,'"').replace(/&#39;/g,"'").replace(/&nbsp;/g,' ');
}
let output = input.replace(/<link\s+rel="stylesheet"\s+href="([^"]+)"\s*>/g, (_m, file) => `<style>\n${inlineCss(file)}\n</style>`);
output = output.replace(/<script\s+src="([^"]+)"\s*>\s*<\/script>/g, (_m, file) => `<script>\n${inlineScript(file)}\n</script>`);
output = output.replace(/\b(src)="(assets\/[^\"]+)"/g, (_m, attr, file) => `${attr}="${dataUri(path.join(root,file))}"`);
output = output.replace(/<span id="total-slides">\d+<\/span>/, `<span id="total-slides">${(input.match(/<section\b/g)||[]).length}</span>`);
const titleMatch = [...input.matchAll(/<section\b[^>]*data-title="([^"]+)"[^>]*>[\s\S]*?<aside class="notes">([\s\S]*?)<\/aside>[\s\S]*?<\/section>/g)];
const notes = ['# Speaker notes','',`${titleMatch.length} slides · notes embedded in ${path.basename(path.join(root,'index.html'))}`,''];
titleMatch.forEach((match,index) => {
  const title = decodeEntities(match[1]);
  const note = decodeEntities(match[2].replace(/<[^>]*>/g,'').trim());
  notes.push(`## ${String(index+1).padStart(2,'0')} · ${title}`,'',note,'');
});
fs.writeFileSync(path.join(root,'speaker-notes.md'), notes.join('\n'), 'utf8');
const finalPath = path.resolve(root, '..', 'TCLDS_Premium.html');
fs.writeFileSync(finalPath, output, 'utf8');
console.log(`Built ${finalPath} (${Buffer.byteLength(output)} bytes; ${titleMatch.length} speaker-note sections).`);
