/// <reference types="vitest/config" />
import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { defineConfig, type Plugin } from 'vite';

// What the built pages may load: their own files; IGN's map tiles; today's panoramas from the
// hosts Panoramax serves them from, read in the scene being published (a federation: hosts
// come and go), and by its API, which sends there from a panorama's id; from where our copies are,
// when not beside the pages (VITE_PANORAMAS, in the environment: a .env file would reach the pages
// but not this; see scripts/deploy.sh). Data that slips past the checks still cannot run script
// nor load from elsewhere.
const SCENE = resolve(import.meta.dirname, 'public/data/scene.json');
const shown: { image: string }[] = existsSync(SCENE) ? JSON.parse(readFileSync(SCENE, 'utf8')).panoramas : [];
const PANORAMAS = [
  ...new Set(
    ['https://api.panoramax.xyz', process.env.VITE_PANORAMAS ?? '', ...shown.map((p) => p.image)]
      .filter((url) => url.startsWith('https://')) // the others are beside the pages
      .map((url) => new URL(url).origin),
  ),
];
const IGN = 'https://data.geopf.fr'; // the plan's tiles and street-name glyphs
const POLICY = [
  "default-src 'self'",
  "script-src 'self'",
  "style-src 'self' 'unsafe-inline'", // the map and the 3D view set styles on their elements
  `img-src 'self' data: blob: ${PANORAMAS.join(' ')}`,
  `connect-src 'self' ${IGN} ${PANORAMAS.join(' ')}`, // the map's tiles and glyphs; the 3D walk's panoramas
  'worker-src blob:', // the map's workers
  "font-src 'self'",
  "object-src 'none'",
  "base-uri 'self'",
  "form-action 'none'",
].join('; ');

/** The policy (and the preconnect to IGN), in the built pages only: the development server needs
 *  its own socket. */
function contentSecurityPolicy(): Plugin {
  return {
    name: 'content-security-policy',
    apply: 'build',
    // right after the charset (which must come first), before anything the policy governs
    transformIndexHtml: (html, { path }) => {
      const charset = '<meta charset="UTF-8" />';
      if (!html.includes(charset)) throw new Error(`a page without ${charset}: its security policy would be left out`);
      // and the connections opened while the page loads: to IGN, and for the 3D walk to our copies of
      // the panoramas (every photo in 3D is on one)
      const copies = process.env.VITE_PANORAMAS;
      const ahead = [IGN, ...(copies && path.endsWith('3d.html') ? [new URL(copies).origin] : [])];
      return html.replace(
        charset,
        `$&\n    <meta http-equiv="Content-Security-Policy" content="${POLICY}" />${ahead.map((host) => `\n    <link rel="preconnect" href="${host}" crossorigin />`).join('')}`,
      );
    },
  };
}

// Two pages: the photo walk, and the 3D walk (three.js stays out of the photo walk).
export default defineConfig({
  appType: 'mpa', // a file that is not there is a 404 in development too, not the home page
  base: './', // relative: served at qspinat.github.io/flaneur/
  plugins: [contentSecurityPolicy()],
  test: { css: true }, // style.css read as itself in the tests, not emptied
  build: {
    rollupOptions: {
      input: { walk: resolve(import.meta.dirname, 'index.html'), three: resolve(import.meta.dirname, '3d.html') },
    },
  },
});
