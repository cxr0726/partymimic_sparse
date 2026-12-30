// Local offscreen renderer. Only the generated bundle is reachable from the page.
import { chromium } from 'playwright-core';
import { readFile, mkdir, writeFile, appendFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
let input = '';
for await (const chunk of process.stdin) input += chunk;
const { folder, out, seeds, order, masks, backend = 'swiftshader', raw } = JSON.parse(input);
const gpu = backend === 'nvidia';
const build = path.join(here, 'node_modules/three/build');
const browser = await chromium.launch({
  executablePath: process.env.CHROME_BIN || '/usr/bin/google-chrome',
  chromiumSandbox: true,
  headless: true,
  ignoreDefaultArgs: gpu ? ['--enable-unsafe-swiftshader'] : [],
  args: gpu ? ['--enable-gpu', '--use-gl=angle', '--use-angle=gl', '--ozone-platform=x11']
            : ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
});
try {
  const page = await browser.newPage({ serviceWorkers: 'block' });
  page.on('pageerror', err => console.error(err));
  page.on('console', msg => { if (msg.type() === 'error') console.error(msg.text()); });
  const origin = 'http://local-render.invalid';
  await page.route('**/*', async route => {
    const { origin: host, pathname } = new URL(route.request().url());
    if (host !== origin) return route.abort();
    if (pathname === '/') {
      return route.fulfill({ contentType: 'text/html', body: '<!doctype html><title>Pick replay</title>' });
    }
    const name = pathname.slice(1);
    if (['three.core.js','three.module.js','scene.mjs'].includes(name)) {
      return route.fulfill({ path: path.join(name === 'scene.mjs' ? here : build, name), contentType: 'text/javascript' });
    }
    if (/^(scene\.json|model\.bin|frames\.bin|texture-\d+\.png)$/.test(name)) {
      return route.fulfill({ path: path.join(folder, name) });
    }
    return route.abort();
  });
  await page.goto(origin);
  const env = await page.evaluate(async () => {
    window.replay = await (await import('/scene.mjs')).create();
    return window.replay.env;
  });
  if (env.samples !== 0 || !env.renderer.includes(gpu ? 'NVIDIA' : 'SwiftShader')) throw Error(JSON.stringify(env));
  const report = { ...env, chrome: browser.version(), node: process.version, appearances: {} };
  const { ticks } = JSON.parse(await readFile(path.join(folder, 'scene.json'), 'utf8'));
  for (const seed of seeds) {
    const dir = path.join(out,String(seed));
    await mkdir(path.join(dir,'rgb'), {recursive: true});
    if (masks) await mkdir(path.join(dir,'mask'), {recursive: true});
    report.appearances[seed] = await page.evaluate(s => window.replay.appearance(s), seed);
    if (raw) {
      const flat = path.join(dir, 'rgb', 'frames.rgb');
      await writeFile(flat, Buffer.alloc(0), {flag:'wx'});
      for (let i=0; i<order.length; i+=32) {
        const [file, url] = await Promise.all([
          page.waitForEvent('download'),
          page.evaluate(indices => window.replay.batch(indices), order.slice(i,i+32))
        ]);
        await appendFile(flat, await readFile(await file.path()));
        await file.delete();
        await page.evaluate(s => URL.revokeObjectURL(s), url);
      }
      continue;
    }
    for (const index of order) {
      const files = await page.evaluate(([i, mask]) => window.replay.render(i,mask), [index,masks]);
      for (const [kind,url] of Object.entries(files)) {
        const target = path.join(dir,kind,String(ticks[index]).padStart(4,'0')+'.png');
        await writeFile(target,Buffer.from(url.split(',')[1], 'base64'));
      }
    }
  }
  await writeFile(path.join(out,'run.json'), JSON.stringify(report,null,2)+'\n');
} finally {
  await browser.close();
}
