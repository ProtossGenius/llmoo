#!/usr/bin/env node
/**
 * Bundle self-contained offline CodeMirror 6 + @replit/codemirror-vim into
 * web/vendor/codemirror6.min.js exposing window.CM6 (and globalThis.CM6).
 *
 * Usage:
 *   CM6_NODE_MODULES=/tmp/cm6_bundle/node_modules node scripts/bundle_codemirror6.mjs
 */
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '..');
const NODE_MODULES = process.env.CM6_NODE_MODULES || '/tmp/cm6_bundle/node_modules';
const OUT_FILE = path.join(ROOT_DIR, 'web', 'vendor', 'codemirror6.min.js');

const require = createRequire(import.meta.url);
const esbuild = require(path.join(NODE_MODULES, 'esbuild'));

const ENTRY_SOURCE = `
import {
  EditorState,
  Compartment,
  StateField,
  StateEffect,
  RangeSetBuilder,
  Prec,
  Transaction,
} from '@codemirror/state';

import {
  EditorView,
  Decoration,
  WidgetType,
  ViewPlugin,
  keymap,
  lineNumbers,
  highlightActiveLine,
  highlightActiveLineGutter,
  drawSelection,
  highlightSpecialChars,
  rectangularSelection,
  crosshairCursor,
  hoverTooltip,
  placeholder,
} from '@codemirror/view';

import {
  bracketMatching,
  indentOnInput,
  foldGutter,
  foldKeymap,
  StreamLanguage,
  syntaxHighlighting,
  HighlightStyle,
  defaultHighlightStyle,
} from '@codemirror/language';

import { tags } from '@lezer/highlight';

import {
  closeBrackets,
  closeBracketsKeymap,
  autocompletion,
  startCompletion,
  acceptCompletion,
  closeCompletion,
  completionStatus,
  completionKeymap,
  snippet,
  snippetCompletion,
  snippetKeymap,
  nextSnippetField,
  prevSnippetField,
  hasNextSnippetField,
  hasPrevSnippetField,
  clearSnippet,
} from '@codemirror/autocomplete';

import {
  linter,
  lintGutter,
  setDiagnostics,
} from '@codemirror/lint';

import {
  history,
  undo,
  redo,
  undoDepth,
  redoDepth,
  defaultKeymap,
  historyKeymap,
  indentWithTab,
} from '@codemirror/commands';

import {
  searchKeymap,
  highlightSelectionMatches,
  openSearchPanel,
} from '@codemirror/search';

import { vim, Vim, getCM } from '@replit/codemirror-vim';

const CM6 = {
  EditorState,
  EditorView,
  Compartment,
  StateField,
  StateEffect,
  RangeSetBuilder,
  Prec,
  Transaction,
  Decoration,
  WidgetType,
  ViewPlugin,
  keymap,
  lineNumbers,
  highlightActiveLine,
  highlightActiveLineGutter,
  drawSelection,
  highlightSpecialChars,
  rectangularSelection,
  crosshairCursor,
  bracketMatching,
  closeBrackets,
  closeBracketsKeymap,
  indentOnInput,
  foldGutter,
  foldKeymap,
  StreamLanguage,
  syntaxHighlighting,
  HighlightStyle,
  defaultHighlightStyle,
  tags,
  autocompletion,
  startCompletion,
  acceptCompletion,
  closeCompletion,
  completionStatus,
  completionKeymap,
  snippet,
  snippetCompletion,
  snippetKeymap,
  nextSnippetField,
  prevSnippetField,
  hasNextSnippetField,
  hasPrevSnippetField,
  clearSnippet,
  linter,
  lintGutter,
  setDiagnostics,
  hoverTooltip,
  placeholder,
  history,
  undo,
  redo,
  undoDepth,
  redoDepth,
  defaultKeymap,
  historyKeymap,
  indentWithTab,
  searchKeymap,
  highlightSelectionMatches,
  openSearchPanel,
  vim,
  Vim,
  getCM,
};

if (typeof globalThis !== 'undefined') globalThis.CM6 = CM6;
if (typeof window !== 'undefined') window.CM6 = CM6;
`;

fs.mkdirSync(path.dirname(OUT_FILE), { recursive: true });

const result = await esbuild.build({
  stdin: {
    contents: ENTRY_SOURCE,
    resolveDir: path.dirname(NODE_MODULES),
    sourcefile: 'cm6_entry.js',
    loader: 'js',
  },
  nodePaths: [NODE_MODULES],
  bundle: true,
  minify: true,
  format: 'iife',
  target: ['es2020', 'chrome113', 'safari16', 'firefox115'],
  legalComments: 'none',
  outfile: OUT_FILE,
  metafile: true,
});

const stat = fs.statSync(OUT_FILE);
console.log(
  `[bundle_codemirror6] Wrote ${path.relative(ROOT_DIR, OUT_FILE)} (${stat.size} bytes, ${(stat.size / 1024).toFixed(1)} KiB)`
);
if (result.warnings.length > 0) {
  console.warn('[bundle_codemirror6] Warnings:', result.warnings);
}
