// Checks that technical terms have maintained definitions and valid teaching links.
// The site has several reading routes, so a single global "first use" order is not assumed.
const fs = require('fs'), path = require('path');
const DOCS = path.join(__dirname, '..', '..', 'docs');

const window = {};
eval(fs.readFileSync(path.join(DOCS, 'assets', 'glossary-data.js'), 'utf8'));
const glossary = window.GLOSSARY || [];
const byId = new Map(glossary.map(term => [term.id, term]));
let failures = 0;

function fail(message) {
  console.log(`  FAIL ${message}`);
  failures++;
}

function targetExists(target) {
  const [file, anchor] = target.split('#');
  const full = path.join(DOCS, file);
  if (!fs.existsSync(full)) return false;
  if (!anchor) return true;
  const html = fs.readFileSync(full, 'utf8');
  return new RegExp(`\\bid=["']${anchor.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}["']`).test(html);
}

console.log(`Glossary: ${glossary.length} terms`);
for (const term of glossary) {
  if (!term.id || !term.t || !term.d || !term.see) {
    fail(`incomplete glossary record ${JSON.stringify(term)}`);
    continue;
  }
  if (term.d.trim().length < 20) fail(`${term.id}: definition is too short to explain the term`);
  if (!targetExists(term.see)) fail(`${term.id}: teaching link does not resolve (${term.see})`);
}

let refreshers = 0;
for (const file of fs.readdirSync(DOCS).filter(name => name.endsWith('.html'))) {
  const html = fs.readFileSync(path.join(DOCS, file), 'utf8');
  for (const match of html.matchAll(/<details class="refresh" data-terms="([^"]+)"/g)) {
    refreshers++;
    for (const id of match[1].split(',').map(value => value.trim())) {
      if (!byId.has(id)) fail(`${file}: refresher uses unknown glossary id "${id}"`);
    }
  }
}
console.log(`Refreshers: ${refreshers}`);

// These local explanations are prerequisites for the three advertised routes.
const required = [
  ['index.html', 'Outside the current scope', 'project boundary'],
  ['index.html', 'New to machine learning', 'beginner route'],
  ['index.html', "HiAER-Spike's limits", 'named target in the overview headline'],
  ['index.html', 'a neuromorphic computing system built at UC San Diego', 'HiAER-Spike definition'],
  ['index.html', 'examples kept out of training', 'validation-data definition'],
  ['index.html', "this repository's software implementation of the target arithmetic", 'IntegerSim definition'],
  ['index.html', 'An FPGA is a chip whose circuits can be reconfigured', 'FPGA definition'],
  ['basics.html', 'An artificial neuron is a small calculation', 'artificial-neuron definition'],
  ['bits.html', 'Each HiAER-Spike input line carries one bit', 'named hardware on direct entry'],
  ['basics.html', 'surrogate gradient', 'SNN training bridge'],
  ['data.html', 'Training, validation and test', 'evaluation split'],
  ['pipeline.html', 'Each candidate is a <span class="term">trial</span>', 'trial definition'],
  ['neurons.html', 'fire, reset, leak, integrate', 'chip update order'],
  ['hardware.html', 'not include memory traffic', 'SynOps measurement boundary'],
  ['results.html', 'not a physical-board run', 'software/hardware result boundary'],
];
for (const [file, marker, label] of required) {
  const html = fs.readFileSync(path.join(DOCS, file), 'utf8');
  if (!html.includes(marker)) fail(`${file}: missing ${label}`);
}

const forbiddenOverview = [
  ["the chip's limits", 'unnamed hardware in the overview headline'],
  ['the device format', 'unnamed export format in the overview'],
  ['from the FPGA', 'unnamed FPGA in the overview boundary'],
  ['The first number', 'positional result reference'],
  ['The second is', 'positional result reference'],
  ['The published number', 'positional result reference'],
];
const overview = fs.readFileSync(path.join(DOCS, 'index.html'), 'utf8');
for (const [marker, label] of forbiddenOverview) {
  if (overview.includes(marker)) fail(`index.html: ${label} (found "${marker}")`);
}

for (const term of glossary) {
  if (/\bthe chip\b/i.test(term.d)) fail(`${term.id}: standalone definition uses unnamed "the chip"`);
  if (/\bthe search\b/i.test(term.d)) fail(`${term.id}: standalone definition uses unnamed "the search"`);
  if (/\bthe project(?:'s)?\b/i.test(term.d)) fail(`${term.id}: standalone definition uses unnamed "the project"`);
}

const forbiddenTone = [
  [/\bread it top to bottom\b/i, 'reader choreography'],
  [/\beach step is a problem\b/i, 'problem/idea narrative scaffold'],
  [/\bthe new problem\b/i, 'repeated narrative transition'],
  [/\bthe story in one picture\b/i, 'storybook framing'],
  [/\bevery part of this project\b/i, 'sweeping project framing'],
  [/\bevery idea comes with\b/i, 'sweeping feature promise'],
  [/\bpicture you can play with\b/i, 'toy-like interaction promise'],
  [/\bthis page (?:shows|explains|covers|works out|connects)\b/i, 'page self-narration'],
  [/\bthe rest of this page shows\b/i, 'page self-narration'],
  [/\beach route ends at the same implementation\b/i, 'reading-route narration'],
  [/\bfollow one candidate\b/i, 'guided-journey wording'],
  [/\bchoose the shortest useful path\b/i, 'guided-path wording'],
  [/\bstart with a weighted sum\b/i, 'reader-directed introduction'],
];
for (const file of fs.readdirSync(DOCS).filter(name => name.endsWith('.html'))) {
  const html = fs.readFileSync(path.join(DOCS, file), 'utf8');
  for (const [pattern, label] of forbiddenTone) {
    if (pattern.test(html)) fail(`${file}: ${label} (${pattern})`);
  }
}

if (failures) {
  console.log(`\n${failures} JARGON FAILURES`);
  process.exit(1);
}
console.log('\nJARGON CHECK PASSED');
