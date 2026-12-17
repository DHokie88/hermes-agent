// Focused behavior test for the kanban dashboard run-generation echo (PO #1543).
//
// Loads the ACTUAL plugins/kanban/dashboard/dist/index.js IIFE in a `vm` with a
// stubbed plugin SDK, exposes the pure generation-echo decision functions, and
// asserts their behavior over the real shipped UI logic. Dependency-free — it
// runs under plain `node` (no vitest, no node_modules), because the dashboard
// bundle is a hand-authored "Plain IIFE, no build step" artifact with no JS test
// harness in-tree.
//
//   node plugins/kanban/dashboard/generation-echo.test.mjs [path-to-dist-index.js]
//
// Exit 0 = green, nonzero = red. On a base WITHOUT the generation echo the pure
// functions do not exist and the run reports RED deliberately (the regression
// this test pins): the dashboard UI sent no run generation, so a stale reclaim /
// reclaim-reassign could act on a successor run.
//
// This is a behavior contract over the decision functions the reclaim / reassign
// / bulk-reclaim handlers call — not a source regex. It complements the backend
// HTTP-boundary regressions in tests/plugins/test_kanban_dashboard_reclaim_fencing.py,
// which prove the echoed expected_run_id / expected_run_ids are honored (stale ->
// 409 with the successor untouched, current -> success, bulk mixed -> per-id).

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import vm from 'node:vm';
import assert from 'node:assert';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DIST = process.argv[2] || path.resolve(HERE, 'dist', 'index.js');

const src = readFileSync(DIST, 'utf8');

// Expose the closure-scope pure functions to the harness. Injected just before
// the IIFE's single trailing "})();" so it runs inside the IIFE scope. The
// production file is NOT modified — this is an in-memory copy for testing.
const MARKER = '})();';
const idx = src.lastIndexOf(MARKER);
if (idx <= 0) {
  console.error('RED: IIFE trailing "})();" not found — cannot expose internals.');
  process.exit(1);
}
const instrumented =
  src.slice(0, idx) +
  '\n  globalThis.__KANBAN_GEN_TEST__ = {' +
  ' displayedRunGeneration, planReclaim, planReassign, bulkExpectedRunIds, bulkFailureNotice };\n' +
  src.slice(idx);

function makeSandbox() {
  const registered = {};
  const React = {
    createElement: (type, props, ...children) => ({ type, props, children }),
    Component: class Component { constructor(props) { this.props = props; } },
    Fragment: 'Fragment',
  };
  // Any component the bundle destructures resolves to a dummy; we never render.
  const components = new Proxy({}, { get: () => function DummyComponent() { return null; } });
  const SDK = {
    React,
    components,
    hooks: {
      useState: (init) => [typeof init === 'function' ? init() : init, () => {}],
      useEffect: () => {},
      useCallback: (fn) => fn,
      useMemo: (fn) => fn(),
      useRef: (init) => ({ current: init }),
    },
    utils: { cn: (...a) => a.filter(Boolean).join(' '), timeAgo: () => '' },
    useI18n: () => ({ t: {}, locale: 'en' }),
    fetchJSON: () => Promise.resolve({}),
    authedFetch: () => Promise.resolve({ ok: true }),
    buildWsUrl: () => Promise.resolve('ws://local'),
  };
  const sandbox = {
    console,
    setTimeout, clearTimeout, setInterval, clearInterval,
    URL, URLSearchParams, TextEncoder, TextDecoder,
    navigator: { clipboard: null },
    document: {
      querySelector: () => null,
      addEventListener: () => {}, removeEventListener: () => {},
      createElement: () => ({ style: {}, classList: { add() {}, remove() {} } }),
      body: { appendChild() {} },
      elementFromPoint: () => null,
    },
    localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
  };
  sandbox.window = sandbox;
  sandbox.globalThis = sandbox;
  sandbox.__HERMES_PLUGIN_SDK__ = SDK;
  sandbox.__HERMES_PLUGINS__ = { register: (name, comp) => { registered[name] = comp; } };
  sandbox.__registered = registered;
  return sandbox;
}

const sandbox = makeSandbox();
vm.createContext(sandbox);
try {
  vm.runInContext(instrumented, sandbox, { filename: 'dist-index.js' });
} catch (e) {
  // On a base without the generation echo these functions are undefined, so the
  // exposure line throws a ReferenceError. That is the expected RED state.
  console.error('RED: the dashboard IIFE did not expose the generation-echo functions.');
  console.error('     Expected on a base WITHOUT the PO #1543 UI generation echo.');
  console.error('     Reason:', e && e.message ? e.message : e);
  process.exit(1);
}

const GEN = sandbox.__KANBAN_GEN_TEST__;
if (!GEN || !GEN.planReclaim) {
  console.error('RED: generation-echo functions not reachable — UI sends no run generation.');
  process.exit(1);
}
const { displayedRunGeneration, planReclaim, planReassign, bulkExpectedRunIds, bulkFailureNotice } = GEN;

// The IIFE must have registered the page (proves it ran to completion).
assert.ok(sandbox.__registered && sandbox.__registered.kanban,
  'KanbanPage was not registered — the IIFE did not complete');

let passed = 0;
const failures = [];
function check(name, fn) {
  try { fn(); passed += 1; console.log('  ok  -', name); }
  catch (e) { failures.push(name); console.log('  FAIL-', name, '::', e.message); }
}

console.log('# displayedRunGeneration');
check('returns the numeric generation for a running task', () => {
  assert.equal(displayedRunGeneration({ current_run_id: 7 }), 7);
});
check('null current_run_id (never-run / no active run) -> null', () => {
  assert.equal(displayedRunGeneration({ current_run_id: null }), null);
});
check('absent current_run_id -> null', () => {
  assert.equal(displayedRunGeneration({ id: 't_x' }), null);
});
check('non-numeric / zero / negative / NaN -> null', () => {
  assert.equal(displayedRunGeneration({ current_run_id: 0 }), null);
  assert.equal(displayedRunGeneration({ current_run_id: -3 }), null);
  assert.equal(displayedRunGeneration({ current_run_id: '7' }), null);
  assert.equal(displayedRunGeneration({ current_run_id: NaN }), null);
});
check('null task -> null', () => {
  assert.equal(displayedRunGeneration(null), null);
});

console.log('# planReclaim (destructive: never unbound)');
check('known generation -> ok with expected_run_id echoed', () => {
  const p = planReclaim({ id: 't_a', current_run_id: 12 }, 'stuck_worker');
  assert.equal(p.ok, true);
  assert.equal(p.body.expected_run_id, 12);
  assert.equal(p.body.reason, 'recovery action for stuck_worker');
});
check('absent generation -> refused (fail closed, no body)', () => {
  const p = planReclaim({ id: 't_a', current_run_id: null }, 'stuck_worker');
  assert.equal(p.ok, false);
  assert.equal(p.reason, 'no-generation');
  assert.equal(p.body, undefined);
});
check('never-run task (no current_run_id) -> refused', () => {
  const p = planReclaim({ id: 't_a' }, 'x');
  assert.equal(p.ok, false);
});

console.log('# planReassign (only reclaim_first is destructive)');
check('reclaim_first + known generation -> ok with expected_run_id', () => {
  const p = planReassign({ id: 't_b', current_run_id: 5 }, 'coder', true, 'broken_model');
  assert.equal(p.ok, true);
  assert.equal(p.body.expected_run_id, 5);
  assert.equal(p.body.reclaim_first, true);
  assert.equal(p.body.profile, 'coder');
});
check('reclaim_first + absent generation -> refused (fail closed)', () => {
  const p = planReassign({ id: 't_b', current_run_id: null }, 'coder', true, 'broken_model');
  assert.equal(p.ok, false);
  assert.equal(p.reason, 'no-generation');
});
check('plain reassign (no reclaim) + known generation -> ok, echoes generation', () => {
  const p = planReassign({ id: 't_b', current_run_id: 9 }, 'coder', false, 'x');
  assert.equal(p.ok, true);
  assert.equal(p.body.expected_run_id, 9);
  assert.equal(p.body.reclaim_first, false);
});
check('plain reassign (no reclaim) + absent generation -> ok, NO expected_run_id (unbound, non-destructive)', () => {
  const p = planReassign({ id: 't_b', current_run_id: null }, 'coder', false, 'x');
  assert.equal(p.ok, true);
  assert.equal('expected_run_id' in p.body, false);
  assert.equal(p.body.reclaim_first, false);
});
check('reassign to unassigned ("") keeps profile null', () => {
  const p = planReassign({ id: 't_b', current_run_id: 9 }, '', false, 'x');
  assert.equal(p.ok, true);
  assert.equal(p.body.profile, null);
});

console.log('# bulkExpectedRunIds (selection-specific per-task map)');
const board = {
  columns: [
    { name: 'running', tasks: [
      { id: 't_r1', current_run_id: 101 },
      { id: 't_r2', current_run_id: 102 },
    ] },
    { name: 'ready', tasks: [
      { id: 't_idle', current_run_id: null },
      { id: 't_never' },
    ] },
    { name: 'done', tasks: [
      { id: 't_other_col', current_run_id: 555 },
    ] },
  ],
};
check('maps each selected running task to its OWN generation', () => {
  const m = bulkExpectedRunIds(board, ['t_r1', 't_r2']);
  assert.deepEqual(m, { t_r1: 101, t_r2: 102 });
});
check('selection-specific: only selected ids appear, others ignored', () => {
  const m = bulkExpectedRunIds(board, ['t_r1', 't_other_col']);
  assert.deepEqual(m, { t_r1: 101, t_other_col: 555 });
  assert.ok(!('t_r2' in m));
});
check('mixed generations: running tasks bound, non-running omitted (fence-gated)', () => {
  const m = bulkExpectedRunIds(board, ['t_r1', 't_idle', 't_never']);
  assert.deepEqual(m, { t_r1: 101 });
});
check('empty / missing selection -> empty map', () => {
  assert.deepEqual(bulkExpectedRunIds(board, []), {});
  assert.deepEqual(bulkExpectedRunIds(null, ['t_r1']), {});
  assert.deepEqual(bulkExpectedRunIds(board, null), {});
});
check('board without columns -> empty map', () => {
  assert.deepEqual(bulkExpectedRunIds({}, ['t_r1']), {});
});

// R2 (PO #1577): the bulk reclaim-reassign refusal must be visible and operator-actionable
// (refresh/re-select), never a silent success or raw plumbing. Mirrors the single-path
// "Cannot verify ... refresh the board" UX. These pin the pure wording helper applyBulk uses.
console.log('# bulkFailureNotice (R2: actionable bulk-refusal wording)');
const RACE_ERR = 'reclaim-reassign refused: this task is running but the request carried no run generation for it';
check('reclaim_first refusal carries refresh/re-select guidance', () => {
  const msg = bulkFailureNotice([{ id: 't_x', ok: false, error: RACE_ERR }], 2, true);
  assert.ok(msg.includes('1 of 2 failed'), msg);
  assert.ok(msg.includes('t_x'), msg);
  assert.ok(/refresh the board and re-select/.test(msg), msg);
});
check('reclaim_first refusal names the per-item reason (not raw plumbing)', () => {
  const msg = bulkFailureNotice([{ id: 't_x', ok: false, error: RACE_ERR }], 1, true);
  assert.ok(msg.includes(RACE_ERR), msg);
});
check('non-reclaim bulk refusal carries no reclaim guidance', () => {
  const msg = bulkFailureNotice([{ id: 't_a', ok: false, error: 'assign refused' }], 1, false);
  assert.ok(msg.includes('1 of 1 failed'), msg);
  assert.ok(!/reclaiming a running task/.test(msg), msg);
});
check('truncates the id list to the first 3 but counts all', () => {
  const failed = [1, 2, 3, 4, 5].map(function (i) { return { id: 't' + i, ok: false, error: 'e' }; });
  const msg = bulkFailureNotice(failed, 5, true);
  assert.ok(msg.includes('5 of 5 failed'), msg);
  assert.ok(msg.includes('t1') && msg.includes('t2') && msg.includes('t3'), msg);
  assert.ok(!msg.includes('t4'), msg);
});
check('missing per-item error renders as "refused"', () => {
  const msg = bulkFailureNotice([{ id: 't_c', ok: false }], 1, false);
  assert.ok(msg.includes('t_c (refused)'), msg);
});

console.log(`\n${passed} passed, ${failures.length} failed`);
if (failures.length) { console.error('FAILED:', failures.join(', ')); process.exit(1); }
console.log('ALL GREEN');
