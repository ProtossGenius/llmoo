#!/usr/bin/env node
/**
 * Bundle self-contained offline Temml (LaTeX -> native W3C MathML) into
 * web/vendor/temml.min.js exposing window.temml (and globalThis.temml).
 * ZERO external CDN or .woff2 font requests!
 *
 * Usage:
 *   CM6_NODE_MODULES=/tmp/cm6_bundle/node_modules node scripts/bundle_temml.mjs
 */
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '..');
const NODE_MODULES = process.env.CM6_NODE_MODULES || '/tmp/cm6_bundle/node_modules';
const OUT_FILE = path.join(ROOT_DIR, 'web', 'vendor', 'temml.min.js');

const require = createRequire(import.meta.url);
const esbuild = require(path.join(NODE_MODULES, 'esbuild'));

const ENTRY_SOURCE = `
import temml from 'temml/temml.js';

if (typeof globalThis !== 'undefined') globalThis.temml = temml;
if (typeof window !== 'undefined') window.temml = temml;
`;

fs.mkdirSync(path.dirname(OUT_FILE), { recursive: true });

const result = await esbuild.build({
  stdin: {
    contents: ENTRY_SOURCE,
    resolveDir: path.dirname(NODE_MODULES),
    sourcefile: 'temml_entry.js',
    loader: 'js',
  },
  nodePaths: [NODE_MODULES],
  bundle: true,
  minify: true,
  charset: 'utf8',
  format: 'iife',
  target: ['es2020', 'chrome113', 'safari16', 'firefox115'],
  legalComments: 'none',
  outfile: OUT_FILE,
});

const stat = fs.statSync(OUT_FILE);
console.log(
  `[bundle_temml] Wrote ${path.relative(ROOT_DIR, OUT_FILE)} (${stat.size} bytes, ${(stat.size / 1024).toFixed(1)} KiB)`
);
if (result.warnings.length > 0) {
  console.warn('[bundle_temml] Warnings:', result.warnings);
}
