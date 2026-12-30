// One headless Chrome for the worker. All browser resources are local.
import { chromium } from 'playwright-core';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createInterface } from 'node:readline';

const [requested, executablePath] = process.argv.slice(2);
const here = path.dirname(fileURLToPath(import.meta.url));
const build = path.join(here, 'node_modules/three/build');
const origin = 'http://local-render.invalid';
let browser, page, backend;

function reply(data) {
  const bytes = Buffer.isBuffer(data) ? data : Buffer.from(JSON.stringify(data));
  const header = Buffer.alloc(4);
  header.writeUInt32LE(bytes.length);
  process.stdout.write(header);
  process.stdout.write(bytes);
}

async function load(folder, seed, mode) {
  const gpu = mode.startsWith('nvidia');
  if (!browser) {
    browser = await chromium.launch({
      executablePath,
      headless: true,
      chromiumSandbox: process.getuid?.() !== 0,
      ignoreDefaultArgs: gpu ? ['--enable-unsafe-swiftshader'] : [],
      args: mode === 'nvidia-gl'
        ? ['--enable-gpu', '--use-gl=angle', '--use-angle=gl', '--ozone-platform=x11']
        : ['--ozone-platform=headless', '--use-gl=angle', ...(gpu
          ? ['--use-angle=vulkan', '--enable-gpu', '--ignore-gpu-blocklist',
             '--enable-features=Vulkan', '--disable-vulkan-surface']
          : ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'])],
    });
  }
  await page?.close();
  page = await browser.newPage({serviceWorkers: 'block'});
  page.on('pageerror', err => console.error(err));
  await page.route('**/*', route => {
    const {origin: host, pathname} = new URL(route.request().url());
    if (host !== origin) return route.abort();
    if (pathname === '/') {
      return route.fulfill({contentType: 'text/html', body: '<!doctype html><title>Pick camera</title>'});
    }
    const name = pathname.slice(1);
    if (['three.core.js', 'three.module.js', 'scene.mjs'].includes(name)) {
      return route.fulfill({path: path.join(name === 'scene.mjs' ? here : build, name),
                            contentType: 'text/javascript'});
    }
    if (/^(scene\.json|model\.bin|texture-\d+\.png)$/.test(name)) {
      return route.fulfill({path: path.join(folder, name)});
    }
    return route.abort();
  });
  await page.goto(origin);
  const env = await page.evaluate(async s => {
    window.replay = await (await import('/scene.mjs')).create();
    return {...window.replay.env, appearance: window.replay.appearance(s)};
  }, seed);
  if (env.samples !== 0 || !env.renderer.includes(gpu ? 'NVIDIA' : 'SwiftShader')) {
    throw Error('Unexpected WebGL backend: ' + env.renderer);
  }
  backend = mode;
  return {...env, backend, seed, chrome: browser.version(), node: process.version};
}

async function reset(folder, seed) {
  if (backend || requested !== 'auto') return load(folder, seed, backend || requested);
  try {
    return await load(folder, seed, 'nvidia');
  } catch (error) {
    console.error('Headless NVIDIA unavailable. Trying SwiftShader.', error.message);
    await browser?.close();
    page = browser = undefined;
    return load(folder, seed, 'swiftshader');
  }
}

try {
  for await (const line of createInterface({input: process.stdin})) {
    const {folder, seed, frame} = JSON.parse(line);
    if (folder) {
      reply(await reset(folder, seed));
    } else {
      const rgb = await page.evaluate(data => window.replay.render(data), frame);
      reply(Buffer.from(rgb, 'base64'));
    }
  }
} catch (error) {
  reply({error: String(error.stack || error)});
  process.exitCode = 1;
} finally {
  await browser?.close();
}
