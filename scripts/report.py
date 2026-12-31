#!/usr/bin/env python3
"""All-in-one HTML report: hardware ground truth vs MGPUSim simulation.

Reads three databases and writes one self-contained page with these tabs:
  Report      simulated vs hardware cycles, per suite and benchmark
  Report (vs. Accel-Sim)  both simulators against hardware (report_accelsim.py), when
              scripts/logs_accelsim has a <stamp>_pcie.db (run_accelsim.py run)
  Trace       the trace collection (same page as `trace_collect.py report`)
  Profile     the hardware ground truth (gpubench timing runs)
  Simulation  the simulation runs

Usage (from the repo root):
  python3 scripts/report.py [--gt-db GT] [--trace-db INDEX] [--sim-db SIM]
Defaults: ground_truth_h100_all/ground_truth_all.db,
/scratch/data/enze/gpu_benchmarks_trace/index.db, and the newest
scripts/logs_simulation/<stamp>.db snapshot (not a demo one).
Output: scripts/logs_report/report_<stamp>.html (printed at the end).

Ground truth: the page holds one full report per hardware profiler (gpubench
run --profilers): nsys (default), ncu and event, selected with the switch at the top.
Only runs with a profiler are used; legacy runs (runs.profiler NULL, collected
without --profilers) are ignored. ncu hardware cycles = median over
repetitions of runs.total_cycles (gpc__cycles_elapsed.max summed over the
timed kernels); nsys and event = median of runs.total_time_ms converted to
cycles at the simulator's clock (sim_freq_mhz, 1755 MHz for H100).

Matching: the unit is a configuration (benchmark + scaling value + other
parameters), keyed by trace_id. Metrics: MeanSE, MedSE, MaxSE and <=50% (mean,
median, maximum and share within 50% of the symmetric error |sim - hw| /
min(sim, hw)), MRE (mean signed relative error, (sim - hw) / hw) and MARE (mean
|relative error|) over a benchmark's configurations; PCC (Pearson correlation of sim vs hw cycles) and MALGE (mean
|dlog sim - dlog hw| between neighbouring scaling values) per trajectory (same
non-scaling parameters), averaged over a benchmark's trajectories.
Kernel names: the simulated trace's kernels are compared
with the timed ones (a trailing _<n> on a timed name is ignored when only the
base name is in the trace, e.g. mm_kernel_1 -> mm_kernel).
"""
import argparse
import datetime as dt
import glob
import html
import json
import math
import os
import re
import sqlite3
import statistics
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import trace_collect as tc  # noqa: E402
import report_accelsim as ra  # noqa: E402

REPO = os.path.dirname(HERE)
DEFAULT_GT = os.path.join(REPO, 'ground_truth_h100_all', 'ground_truth_all.db')
DEFAULT_INDEX = os.path.join(tc.DEFAULT_TRACE_ROOT, 'index.db')
SIM_LOGS = os.path.join(REPO, 'scripts', 'logs_simulation')
OUT_DIR = os.path.join(REPO, 'scripts', 'logs_report')
e = html.escape
GT_ORDER = ('nsys', 'ncu', 'event')     # switch order; the first one with data is shown first
GT_LABEL = {'ncu': 'ncu', 'nsys': 'nsys', 'event': 'event'}
GT_DESC = {
    'ncu': 'Nsight Compute: gpc__cycles_elapsed.max of the timed kernels (cycles measured directly)',
    'nsys': 'Nsight Systems: CUPTI start-to-end time of the timed kernels and copies',
    'event': "the benchmark's own CUDA-event bracket around the timed launches",
}


def ro(path):
    con = sqlite3.connect('file:%s?mode=ro' % os.path.abspath(path), uri=True, timeout=60)
    con.row_factory = sqlite3.Row
    return con


def newest_snapshot():
    snaps = [p for p in glob.glob(os.path.join(SIM_LOGS, '2*.db')) if not p.endswith('_demo.db')]
    return max(snaps) if snaps else None


def pct(x, signed=True):
    if x is None:
        return '-'
    v = x * 100
    s = '{:,.2f}'.format(abs(v))
    return (('+' if v >= 0 else '−') if signed else '') + s + '%'


def num(n):
    return '{:,}'.format(int(n))


def ms(v):
    """A time in milliseconds, in a readable unit."""
    if v is None:
        return '-'
    if v < 1:
        return '%.3g µs' % (v * 1000)
    if v < 1000:
        return '%.3g ms' % v
    return '%.3g s' % (v / 1000)


def secs(s):
    return tc.hms(s or 0)


# ── load ─────────────────────────────────────────────────────────────────
def load_gt(path, profiler=None):
    """Per trace_id: config, suite, median time (and ncu cycles), reps, kernel names; plus run stats.

    profiler: keep only the runs of that profiler (ncu, nsys, event); None keeps every run.
    """
    con = ro(path)
    cols = set(r[1] for r in con.execute('PRAGMA table_info(runs)'))
    extra = ', profiler, total_cycles, clock_lock_mhz' if 'profiler' in cols else \
        ', NULL AS profiler, NULL AS total_cycles, NULL AS clock_lock_mhz'
    runs = [dict(r) for r in con.execute(
        'SELECT id, session_id, tier, suite, benchmark, scaling_param_name, scaling_param_value,'
        ' non_scaling_params_json, repetition, status, error_message, total_time_ms, started_at,'
        ' finished_at' + extra + ' FROM runs')]
    runs = [r for r in runs if tc.in_repo(REPO, r['tier'], r['benchmark'])]
    if profiler is not None:
        runs = [r for r in runs if r['profiler'] == profiler]
    kern = {}
    for rid, name in con.execute('SELECT DISTINCT run_id, kernel_name FROM kernel_results'):
        kern.setdefault(rid, set()).add(name)
    plat = con.execute('SELECT * FROM platforms ORDER BY id LIMIT 1').fetchone()
    con.close()
    cfgs = {}
    for r in runs:
        if r['tier'] == 3 and '_' in r['benchmark']:
            # tier3 is one suite (vendor_library) in params.json; group it by library
            # instead: cublas_sgemm -> suite cublas, benchmark shown as sgemm.
            r['suite'] = r['benchmark'].split('_', 1)[0]
        elif r['tier'] == 5 and '_' in r['benchmark']:
            # tier5: every model is its own suite, named as its directory is:
            # gpt_oss_inference -> suite gpt_oss, benchmark shown with its full name.
            r['suite'] = r['benchmark'].rsplit('_', 1)[0]
        c = tc.Config(r['tier'], r['benchmark'], r['scaling_param_name'], r['scaling_param_value'],
                      json.loads(r['non_scaling_params_json'] or '{}'))
        g = cfgs.setdefault(c.trace_id, {
            'trace_id': c.trace_id, 'tier': c.tier, 'suite': r['suite'], 'benchmark': c.bench,
            'sp': c.sp_name, 'sv': tc.fmt_value(c.sp_value), 'ns_json': c.ns_json,
            'times': [], 'cycles': [], 'errors': 0, 'na': 0, 'kernels': set(), 'wall': 0.0,
            'error_message': None})
        try:
            t0 = dt.datetime.strptime(r['started_at'], '%Y-%m-%d %H:%M:%S')
            t1 = dt.datetime.strptime(r['finished_at'], '%Y-%m-%d %H:%M:%S')
            g['wall'] += (t1 - t0).total_seconds()
        except (TypeError, ValueError):
            pass
        if r['status'] == 'ok' and r['total_time_ms'] is not None:
            g['times'].append(r['total_time_ms'])
            if r['total_cycles'] is not None:
                g['cycles'].append(r['total_cycles'])
            g['kernels'] |= kern.get(r['id'], set())
        elif r['status'] == 'no_data':
            g['na'] += 1
        else:
            g['errors'] += 1
            g['error_message'] = g['error_message'] or r['error_message']
    for g in cfgs.values():
        t = g['times']
        g['median_ms'] = statistics.median(t) if t else None
        g['median_cycles'] = statistics.median(g['cycles']) if g['cycles'] and len(g['cycles']) == len(t) else None
        g['cv'] = (statistics.pstdev(t) / statistics.mean(t)) if len(t) > 1 and statistics.mean(t) else None
    span = (min((r['started_at'] for r in runs if r['started_at']), default=''),
            max((r['finished_at'] for r in runs if r['finished_at']), default=''))
    locks = sorted(set(r['clock_lock_mhz'] for r in runs if r['clock_lock_mhz']))
    return cfgs, runs, dict(dict(plat) if plat else {}, clock_lock=locks), span


def load_index(path):
    con = ro(path)
    rows = [dict(r) for r in con.execute('SELECT * FROM traces')]
    con.close()
    rows = [r for r in rows if tc.in_repo(REPO, r['tier'], r['benchmark'])]
    return rows


def load_sim(path):
    con = ro(path)
    sims = [dict(r) for r in con.execute('SELECT * FROM sims')]
    sims = [s for s in sims if tc.in_repo(REPO, s['tier'], s['benchmark'])]
    runs = [dict(r) for r in con.execute('SELECT * FROM runs ORDER BY stamp')]
    con.close()
    versions = sorted(set(s['sim_version'] for s in sims))
    return sims, runs, versions


# Instructions that the simulator reads from the trace but does not model.
UNMODELED = re.compile(r'^(HMMA|HGMMA|DMMA|UTMA|UBLKCP|UBLKPF|UBLKRED)')


def unmodeled_benchmarks(sims, version):
    """Benchmarks whose simulated traces contain tensor-core or TMA instructions."""
    out = set()
    for s in sims:
        if s['sim_version'] == version and s.get('opcode_mix_json'):
            ops = json.loads(s['opcode_mix_json']).get('opcodes') or []
            if any(UNMODELED.match(o['opcode']) for o in ops):
                out.add(s['benchmark'])
    return sorted(out)


# ── kernel-name matching ─────────────────────────────────────────────────
def kernel_split(trace_kernels, timed):
    """(profiled names in the trace, unprofiled names in the trace)."""
    names = [k['name'] for k in trace_kernels]
    have = set(names)
    timed_in_trace = set()
    for t in timed:
        if t in have:
            timed_in_trace.add(t)
        else:
            base = re.sub(r'_\d+$', '', t)
            if base in have:
                timed_in_trace.add(base)
    if not timed_in_trace:
        # Library benchmarks (tier3) report the API they time (e.g. cublasSgemm), not the
        # library's internal kernel names, so nothing matches: every traced kernel is timed.
        return names, []
    prof = [n for n in names if n in timed_in_trace]
    unprof = [n for n in names if n not in timed_in_trace]
    return prof, unprof


def compared_cycles(s, unprof):
    """(simulated cycles to compare with the truth, whether unprofiled launches were excluded).

    The truth times only the profiled kernels. With the simulator's per-launch times
    (kernel_times_json), every launch of an unprofiled kernel (e.g. an untimed primer)
    is taken out together with the launch overhead before it: launch i spans from the
    end of launch i-1 to its own end, so the spans add up to the total."""
    times = json.loads(s.get('kernel_times_json') or 'null')
    if not unprof or not times:
        return s['sim_cycles'], False
    skip = set(unprof)
    prev, drop = 0, 0
    for k in times:
        if k['name'] in skip:
            drop += k['end'] - prev
        prev = k['end']
    if drop <= 0 or drop >= s['sim_cycles']:
        return s['sim_cycles'], False
    return s['sim_cycles'] - drop, True


# ── tabs ─────────────────────────────────────────────────────────────────
def trace_tab(index_rows):
    """Body, style and script of trace_collect.py's report page."""
    summary = tc.report_summary(REPO, index_rows)
    buckets = tc.report_buckets(index_rows)
    tot = tc.report_totals(index_rows, summary)
    fd, tmp = tempfile.mkstemp(suffix='.html')
    os.close(fd)
    try:
        tc.report_html(tmp, tot, summary, buckets)
        page = open(tmp).read()
    finally:
        os.remove(tmp)
    style = page[page.index('<style>') + 7:page.index('</style>')]
    main = page[page.index('<main>') + 6:page.index('</main>')]
    script = page[page.index('<script>') + 8:page.index('</script>')]
    return style, main, script, tot


def profile_tab(gt, runs, plat, span, prof):
    cfgs = [c for c in gt.values() if c['times'] or c['errors']]   # n/a-only configs are not attempts
    ok = [c for c in cfgs if c['times']]
    failed = [c for c in cfgs if not c['times']]
    n_na = sum(1 for c in gt.values() if c['na'] and not c['times'] and not c['errors'])
    if not cfgs:
        return '<p class="headline">No <b>%s</b> runs in this ground truth.</p>' % e(GT_LABEL[prof])
    benches = {}
    for c in cfgs:
        benches.setdefault((c['tier'], c['suite'], c['benchmark']), []).append(c)
    wall = sum(c['wall'] for c in cfgs)
    reps = statistics.median([len(c['times']) for c in ok]) if ok else 0
    cvs = [c['cv'] for c in ok if c['cv'] is not None]
    trs = []
    for (tier, suite, b), cs in sorted(benches.items()):
        okc = [c for c in cs if c['times']]
        meds = sorted(c['median_ms'] for c in okc)
        bcv = [c['cv'] for c in okc if c['cv'] is not None]
        nk = sorted(set(len(c['kernels']) for c in okc))
        fail = [c for c in cs if not c['times']]
        chip = '<span class="chip good">all</span>' if not fail else \
            ('<span class="chip bad">%d failed</span>' % len(fail))
        trs.append(
            '<tr data-tier="%d"><td class="n">%d</td><td class="sname">%s</td><td><b class="bname">%s</b> %s</td>'
            '<td class="n" data-v="%d">%d / %d</td><td class="n" data-v="%d">%s</td>'
            '<td class="n" data-v="%f">%s</td><td class="n" data-v="%f">%s</td>'
            '<td class="n" data-v="%f">%s</td><td class="n">%s</td><td class="n" data-v="%f">%s</td>'
            '<td class="err">%s</td></tr>' % (
                tier, tier, e(suite), e(b), chip, len(okc), len(okc), len(cs),
                sum(len(c['times']) for c in cs), num(sum(len(c['times']) for c in cs)),
                meds[0] if meds else -1, ms(meds[0]) if meds else '-',
                meds[-1] if meds else -1, ms(meds[-1]) if meds else '-',
                statistics.median(bcv) if bcv else -1, pct(statistics.median(bcv), False) if bcv else '-',
                '–'.join(str(x) for x in (nk[:1] + nk[-1:] if len(nk) > 1 else nk)) or '-',
                sum(c['wall'] for c in cs), secs(sum(c['wall'] for c in cs)),
                e(tc.one_line(fail[0]['error_message'] or '', 120)) if fail else ''))
    head = ('<p class="headline"><b>%s</b> configurations profiled on hardware with <b>%s</b> '
            '(%s attempted, %s failed every repetition%s)</p>'
            % (num(len(ok)), e(GT_LABEL[prof]), num(len(cfgs)), num(len(failed)),
               (', %s n/a: no kernel %s can measure' % (num(n_na), e(GT_LABEL[prof]))) if n_na else ''))
    tiles = [
        ('Configurations profiled', num(len(ok)), 'of %s attempted' % num(len(cfgs))),
        ('Timing runs', num(sum(len(c['times']) for c in ok)),
         '%d repetitions per configuration (median)' % reps),
        ('Run-to-run spread', pct(statistics.median(cvs), False) if cvs else '-',
         'median coefficient of variation'),
        ('Profiling time', '%.1f h' % (wall / 3600), '%s to %s' % (span[0][:16], span[1][:16])),
        ('Platform', e(plat.get('gpu_model', '?')),
         'driver %s, %s' % (e(plat.get('driver_version') or '?'),
                           e((plat.get('compiler') or '').split(',')[-1].strip() or '?'))),
    ]
    lock = plat.get('clock_lock') or []
    note = ('Hardware time of a configuration = median over its repetitions of the %s measurement: %s. '
            'GPU core clock lock: %s. '
            'Host %s, %s, %s cores, %s GB RAM.' % (
                e(GT_LABEL[prof]), e(GT_DESC[prof]),
                ('%s MHz' % '/'.join(str(x) for x in lock)) if lock else 'none (boost clock)',
                e(plat.get('hostname') or '?'), e(plat.get('cpu_model') or '?'),
                e(str(plat.get('cpu_cores') or '?')), e(str(plat.get('ram_gb') or '?'))))
    table = table_html('p-t', [
        ('Tier', 1), ('Suite', 0), ('Benchmark', 0), ('Profiled / attempted', 1), ('Runs', 1),
        ('Fastest config', 1), ('Slowest config', 1), ('Median spread', 1), ('Kernels timed', None),
        ('Wall time', 1), ('Failure', None)], trs)
    return head + tiles_html(tiles) + '<p class="muted">%s</p>' % note + \
        '<section><h2>Per benchmark</h2>%s%s</section>' % (tier_filter('p-t', len(benches)), table)


def simulation_tab(sims, sim_runs, version, index_ok, gt):
    rows = [s for s in sims if s['sim_version'] == version]
    ok = [s for s in rows if s['status'] == 'ok']
    st = {}
    for s in rows:
        st[s['status']] = st.get(s['status'], 0) + 1
    sim_sec = sum(s['sim_sec'] or 0 for s in rows)
    conv = sum(s['convert_sec'] or 0 for s in rows)
    insts = sum(s['num_insts'] or 0 for s in ok)
    okt = sum(s['sim_sec'] or 0 for s in ok)
    freq = next((s['sim_freq_mhz'] for s in ok if s['sim_freq_mhz']), None)
    runs = [r for r in sim_runs if r['sim_version'] == version]
    t0 = min((r['started_at'] for r in runs if r['started_at']), default='')
    t1 = max((r['finished_at'] or '' for r in runs), default='')
    benches = {}
    for s in rows:
        benches.setdefault((s['tier'], s['benchmark']), []).append(s)
    tried = set(s['trace_id'] for s in rows)
    not_tried = len([1 for tid in index_ok if tid not in tried])
    trs = []
    for (tier, b), rs in sorted(benches.items()):
        o = [s for s in rs if s['status'] == 'ok']
        ranks = tc.scaling_ranks(REPO, tier, b)
        big = max(o, key=lambda s: (ranks.get(s['scaling_value'], -1), s['trace_s0'] or 0)) if o else None
        c = lambda x: sum(1 for s in rs if s['status'] == x)
        bi = sum(s['num_insts'] or 0 for s in o)
        bt = sum(s['sim_sec'] or 0 for s in o)
        ntot = sum(1 for t in index_ok.values() if t == b)
        chip = '<span class="chip good">all</span>' if len(o) == ntot and ntot else \
            ('<span class="chip bad">none</span>' if not o else '')
        params = ''
        if big:
            p = json.loads(big['non_scaling_params_json'] or '{}')
            params = ', '.join('%s=%s' % kv for kv in p.items())
        err = next((s['error_message'] for s in rs if s['status'] == 'error'), '')
        trs.append(
            '<tr data-tier="%d"><td class="n">%d</td><td><b class="bname">%s</b> %s</td>'
            '<td class="n" data-v="%f">%d / %d<div class="bar"><span style="width:%.1f%%"></span></div></td>'
            '<td class="n">%d</td><td class="n">%d</td><td class="n">%d</td>'
            '<td class="n" data-v="%d">%s</td><td class="n" data-v="%f">%s</td>'
            '<td class="n" data-v="%f">%s</td><td class="n" data-v="%f">%s</td><td>%s</td>'
            '<td class="n" data-v="%f">%s</td><td class="err">%s</td></tr>' % (
                tier, tier, e(b), chip, len(o) / ntot if ntot else 0, len(o), ntot,
                100.0 * len(o) / ntot if ntot else 0, c('timeout'), c('skipped_after_timeout'),
                c('error'), bi, num(bi), bt, secs(bt), bi / bt if bt else -1,
                num(bi / bt) if bt else '-', max((s['peak_rss_mb'] or 0) for s in rs),
                ('%.1f GB' % (max((s['peak_rss_mb'] or 0) for s in rs) / 1024)),
                ('<code>%s=%s</code><div class="muted">%s</div>' % (
                    e(big['scaling_param']), e(big['scaling_value']), e(params))) if big else '-',
                (big['sim_sec'] or 0) if big else -1, secs(big['sim_sec']) if big else '-',
                e(tc.one_line(err or '', 120))))
    head = ('<p class="headline"><b>%s</b> of the <b>%s</b> collected traces simulated successfully</p>'
            % (num(len(ok)), num(len(index_ok))))
    tiles = [
        ('Simulated', num(len(ok)), 'of %s collected traces' % num(len(index_ok))),
        ('Not simulated', num(len(index_ok) - len(ok)),
         '%d timeout, %d skipped after a timeout, %d error%s' % (
             st.get('timeout', 0), st.get('skipped_after_timeout', 0), st.get('error', 0),
             (', %d not attempted' % not_tried) if not_tried else '')),
        ('Simulator time', '%.1f h' % (sim_sec / 3600), '%.1f h more expanding .tracez' % (conv / 3600)),
        ('Simulated instructions', num(insts), '%s warp instructions/s per simulation' %
         (num(insts / okt) if okt else '-')),
        ('Peak memory', '%.1f GB' % (max([s['peak_rss_mb'] or 0 for s in rows] or [0]) / 1024),
         'largest single simulation'),
    ]
    note = ('MGPUSim NVIDIA, <code>%s</code> @ <code>%s</code>, device %s at %s MHz. Collected %s to %s. '
            'Traces are expanded from .tracez to .traceg with Accel-Sim traceDsm before each simulation; '
            'the timeout applies to the simulator only.' % (
                e(next((s['mgpusim_branch'] for s in rows if s['mgpusim_branch']), '?')), e(version),
                e(next((s['device'] for s in ok if s['device']), 'H100')),
                ('%.0f' % freq) if freq else '?', e(t0), e(t1)))
    table = table_html('s-t', [
        ('Tier', 1), ('Benchmark', 0), ('Simulated / traced', 1), ('Timeout', None), ('Skipped', None),
        ('Error', None), ('Instructions', 1), ('Simulator time', 1), ('Instr/s', 1), ('Peak memory', 1),
        ('Largest simulated', None), ('Its time', 1), ('Error message', None)], trs)
    return head + tiles_html(tiles) + '<p class="muted">%s</p>' % note + \
        '<section><h2>Per benchmark</h2>%s%s</section>' % (tier_filter('s-t', len(benches)), table)


def report_data(gt, sims, version, prof='event'):
    """Matched configurations grouped suite -> benchmark -> non-scaling combination.

    Hardware cycles: ncu's measured cycles; otherwise the median time x the simulator clock.
    """
    rows = [s for s in sims if s['sim_version'] == version and s['status'] == 'ok' and s['sim_cycles']]
    freq = next((s['sim_freq_mhz'] for s in rows if s['sim_freq_mhz']), 1755.0)
    benches = {}
    unmatched = 0
    for s in rows:
        g = gt.get(s['trace_id'])
        if not g or not g['median_ms']:
            unmatched += 1
            continue
        if prof == 'ncu':
            if not g['median_cycles']:
                unmatched += 1
                continue
            hw = g['median_cycles']
        else:
            hw = g['median_ms'] * 1e-3 * freq * 1e6
        prof, unprof = kernel_split(json.loads(s['kernels_json'] or '[]'), g['kernels'])
        sim, excl = compared_cycles(s, unprof)
        b = benches.setdefault(s['benchmark'], {
            'suite': g['suite'], 'tier': s['tier'], 'sp': s['scaling_param'], 'points': []})
        b['points'].append({
            'tid': s['trace_id'], 'sv': s['scaling_value'], 'ns': s['non_scaling_params_json'],
            'sim': sim, 'hw': hw, 'hw_ms': g['median_ms'], 'reps': len(g['times']),
            'err': (sim - hw) / hw, 'kp': len(prof), 'ku': len(unprof),
            'unprof': unprof[:6], 'excl': excl})
    out = []
    for name, b in benches.items():
        ranks = tc.scaling_ranks(REPO, b['tier'], name)
        pts = b['points']
        numeric = True
        for p in pts:
            try:
                p['x'] = float(p['sv'])
            except ValueError:
                numeric = False
        for p in pts:
            p['rank'] = ranks.get(p['sv'], 1 << 20)
            if not numeric:
                p['x'] = p['rank']
        combos = {}
        for p in pts:
            combos.setdefault(p['ns'], []).append(p)
        clist = []
        for ns, ps in combos.items():
            ps.sort(key=lambda p: (p['rank'], p['x']))
            d = json.loads(ns or '{}')
            label = ', '.join('%s=%s' % kv for kv in sorted(d.items())) or '(no non-scaling parameters)'
            extra = [p for p in ps if p['ku']]
            c = {'label': label, 'points': ps,
                 'note': ({'kp': extra[0]['kp'], 'ku': extra[0]['ku'], 'names': extra[0]['unprof'],
                           'n': len(extra), 'of': len(ps),
                           'excl': sum(1 for p in extra if p['excl'])} if extra else None)}
            c['traj'] = {mode: traj_metrics(ps, mode == 'anc') for mode in MODES}
            for mode in MODES:
                c[mode] = agg([[c['traj'][mode]]])
            clist.append(c)
        clist.sort(key=lambda c: (-len(c['points']), c['label']))
        suite = b['suite']
        if b['tier'] == 5:                         # "inference" alone would not say which model
            short = name
        elif name.startswith(suite + '_'):
            short = name[len(suite) + 1:]
        elif b['tier'] >= 2 and '_' in name:      # e.g. cuda_sdk: cuda_nbody -> nbody
            short = name.split('_', 1)[1]
        else:                                      # tier1 microbenchmarks keep their names
            short = name
        xs = [p['x'] for p in pts]
        bd = {'name': name, 'short': short, 'suite': suite, 'tier': b['tier'], 'sp': b['sp'],
              'numeric': numeric, 'logx': numeric and min(xs) > 0 and max(xs) / min(xs) >= 8,
              'n': len(pts), 'combos': clist}
        for mode in MODES:
            bd[mode] = agg([[c['traj'][mode] for c in clist]])
        out.append(bd)
    # Tier first (tier1 microbenchmarks, tier2 suites, tier3 libraries), then by name.
    stier = {}
    for b in out:
        stier[b['suite']] = min(stier.get(b['suite'], b['tier']), b['tier'])
    out.sort(key=lambda b: (stier[b['suite']], b['suite'], b['short']))
    suites = {}
    for b in out:
        suites.setdefault(b['suite'], []).append(b)
    slist = []
    for sname, bs in sorted(suites.items(), key=lambda kv: (stier[kv[0]], kv[0])):
        d = {'name': sname, 'tier': stier[sname], 'nb': len(bs), 'nc': sum(b['n'] for b in bs)}
        for mode in MODES:
            d[mode] = agg([[c['traj'][mode] for c in b['combos']] for b in bs])
        slist.append(d)
    overall = {mode: agg([[c['traj'][mode] for c in b['combos']] for b in out]) for mode in MODES}
    pooled = {}
    for mode in MODES:     # every configuration that enters the error metrics, for the overview charts
        pts = []
        for bi, b in enumerate(out):
            nb_pts = sum(len(c['traj'][mode]['pairs']) for c in b['combos'])
            for c in b['combos']:
                t = c['traj'][mode]
                for (sv, hv), k in zip(t['pairs'], t['idx']):
                    lab = '%s · %s=%s' % (b['short'], b['sp'], c['points'][k]['sv'])
                    if len(b['combos']) > 1:
                        lab += ' · ' + c['label']
                    pts.append({'sim': sv, 'hw': hv, 'ratio': sv / hv, 'sym': sym_err(sv, hv), 'label': lab,
                                'w': 1.0 / nb_pts, 'b': bi})
        pooled[mode] = {'points': pts, 'stats': pooled_stats(pts)}
    return {'freq': freq, 'benches': out, 'suites': slist, 'overall': overall, 'pooled': pooled,
            'unmatched': unmatched, 'n': sum(b['n'] for b in out)}


# key, short name, full name; +1 = higher is better, -1 = lower is better, 0 = signed
METRICS = [('msym', 'MeanSE', 'Mean Symmetric Error', -1), ('medsym', 'MedSE', 'Median Symmetric Error', -1),
           ('maxsym', 'MaxSE', 'Maximum Symmetric Error', -1), ('le50', '≤50%', 'Within 50% Symmetric Error', 1),
           ('mean', 'MRE', 'Mean Relative Error', 0), ('mae', 'MARE', 'Mean Absolute Relative Error', -1),
           ('pcc', 'PCC', 'Pearson Correlation Coefficient', 1),
           ('malge', 'MALGE', 'Mean Absolute Log-Growth Error', -1)]
# value range of each metric, shown on its tile
METRIC_RANGE = {'msym': '[0, +∞)', 'medsym': '[0, +∞)', 'maxsym': '[0, +∞)', 'le50': '[0%, 100%]',
                'mean': '[−100%, +∞)', 'mae': '[0, +∞)', 'pcc': '[−1, 1]', 'malge': '[0, +∞)'}
TRAJ_KEYS = ('pcc', 'malge')          # per trajectory; every other metric is per configuration
MODES = ('raw', 'anc')  # raw simulation / first-point anchored (additive offset per trajectory)
PCC_MIN_POINTS = 3      # Pearson of 2 points is always +-1
MALGE_MIN_POINTS = 2    # one growth step is enough
SUITE_ROWS_SHOWN = 30
SYM_EDGES = (0.05, 0.10, 0.20, 0.50, 1.0, 2.0, 5.0, 10.0)   # error-bucket boundaries (5% ... 1000%)
PERCENTILES = (0.50, 0.75, 0.90, 0.95)


def mean_or_none(vals):
    v = [x for x in vals if x is not None]
    return statistics.mean(v) if v else None


def pearson(a, b):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if va <= 1e-24 or vb <= 1e-24:          # a constant series: undefined
        return None
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (va * vb) ** 0.5


def sym_err(sim, hw):
    """Symmetric relative error: 2x too slow and 2x too fast are both 100%."""
    return abs(sim - hw) / min(sim, hw)


def nearest_rank(sorted_vals, q):
    """Nearest-rank percentile (no interpolation): the smallest value with >= q of the data at or below it."""
    if not sorted_vals:
        return None
    return sorted_vals[max(1, math.ceil(q * len(sorted_vals))) - 1]


def traj_metrics(ps, anchored=False):
    """One trajectory (points sorted by scaling value).

    pairs: (shown simulation, hardware) of the configurations that enter the error metrics,
    idx: their positions in ps. anchored: the simulation is shifted by the constant hw - sim
    of the first point, so the first point matches exactly and is left out of the error
    metrics. A shifted value that is not positive cannot be shown on a log axis and is dropped.
    """
    off = (ps[0]['hw'] - ps[0]['sim']) if anchored else 0.0
    sims = [p['sim'] + off for p in ps]
    use = [k for k, (sv, p) in enumerate(zip(sims, ps)) if sv > 0 and p['hw'] > 0 and not (anchored and k == 0)]
    valid = [(sv, p['hw']) for sv, p in zip(sims, ps) if sv > 0 and p['hw'] > 0]
    ls = [math.log(sv) for sv, _ in valid]
    lh = [math.log(h) for _, h in valid]
    pcc = pearson([sv for sv, _ in valid], [h for _, h in valid]) if len(valid) >= PCC_MIN_POINTS else None
    malge = None
    if len(ls) >= MALGE_MIN_POINTS:     # natural log; growth between neighbouring scaling values
        malge = statistics.mean(abs((ls[i + 1] - ls[i]) - (lh[i + 1] - lh[i])) for i in range(len(ls) - 1))
    return {'pairs': [(sims[k], ps[k]['hw']) for k in use], 'idx': use, 'pcc': pcc, 'malge': malge,
            'n_pcc': len(valid) if pcc is not None else 0, 'n_malge': len(ls) if malge is not None else 0,
            'dropped': sum(1 for sv in sims if sv <= 0), 'off': off}


def weighted_rank(vals_w, q):
    """Weighted nearest-rank percentile of (value, weight) pairs: the smallest value with at
    least q of the total weight at or below it (equal weights give nearest_rank)."""
    if not vals_w:
        return None
    vw = sorted(vals_w)
    tot = sum(w for _, w in vw)
    cum = 0.0
    for v, w in vw:
        cum += w
        if cum >= q * tot - 1e-9 * tot:
            return v
    return vw[-1][0]


def agg(groups):
    """Metrics of a set of benchmarks (one combination, a benchmark, a suite or the page).

    groups: one list of trajectories per benchmark. Every benchmark weighs the same: each of
    its configurations has weight 1 / (its number of configurations), so MeanSE, ≤50%, MRE and
    MARE are the averages of the benchmark values, MedSE is the weighted median and MaxSE the
    maximum. PCC / MALGE average the trajectories of a benchmark, then the benchmarks. With
    one group this is plain pooling over its configurations.
    """
    wp = []            # (simulation, hardware, weight)
    nb = 0
    for trajs in groups:
        pairs = [q for t in trajs for q in t['pairs']]
        if pairs:
            nb += 1
            wp += [(sv, h, 1.0 / len(pairs)) for sv, h in pairs]
    n = len(wp)
    W = float(nb)
    rel = [((sv - h) / h, w) for sv, h, w in wp]
    sym = [(sym_err(sv, h), w) for sv, h, w in wp]
    wmean = lambda xs: sum(x * w for x, w in xs) / W if n else None
    within = [(x, w) for x, w in sym if x <= 0.5 + 1e-12]
    d = {'msym': wmean(sym), 'medsym': weighted_rank(sym, 0.5),
         'maxsym': max(x for x, _ in sym) if n else None,
         'le50': sum(w for _, w in within) / W if n else None, 'n_le50': len(within),
         'mean': wmean(rel), 'mae': wmean([(abs(x), w) for x, w in rel]), 'n_rel': n, 'nb': nb,
         'dropped': sum(t['dropped'] for trajs in groups for t in trajs)}
    for k in TRAJ_KEYS:
        per_b = []
        ntraj = ncfg = 0
        for trajs in groups:
            have = [t for t in trajs if t[k] is not None]
            if have:
                per_b.append(statistics.mean(t[k] for t in have))
                ntraj += len(have)
                ncfg += sum(t['n_' + k] for t in have)
        d[k] = statistics.mean(per_b) if per_b else None
        d['nb_' + k] = len(per_b)
        d['nt_' + k] = ntraj
        d['n_' + k] = ncfg
    return d


def kendall(x, y, w=None):
    """Kendall's tau-b of y against x, and (concordant, pairs with distinct x), each pair
    weighted by w[i] * w[j] (w=None: every pair counts 1)."""
    n = len(x)
    w = w or [1.0] * n
    con = dis = tx = ty = 0.0
    for i in range(n):
        xi, yi, wi = x[i], y[i], w[i]
        for j in range(i + 1, n):
            dx, dy, ww = x[j] - xi, y[j] - yi, wi * w[j]
            if dx == 0:
                if dy != 0:
                    tx += ww
            elif dy == 0:
                ty += ww
            elif (dx > 0) == (dy > 0):
                con += ww
            else:
                dis += ww
    den = math.sqrt((con + dis + tx) * (con + dis + ty))
    return ((con - dis) / den if den else None), con, con + dis + ty


def wpearson(a, b, w):
    tw = sum(w)
    ma = sum(x * v for x, v in zip(a, w)) / tw
    mb = sum(y * v for y, v in zip(b, w)) / tw
    va = sum(v * (x - ma) ** 2 for x, v in zip(a, w))
    vb = sum(v * (y - mb) ** 2 for y, v in zip(b, w))
    if va <= 1e-24 * tw or vb <= 1e-24 * tw:
        return None
    return sum(v * (x - ma) * (y - mb) for x, y, v in zip(a, b, w)) / (va * vb) ** 0.5


def pooled_stats(pts):
    """Overview statistics; each configuration weighs 1 / (its benchmark's configurations).
    Counts are plain configuration counts, shares (w_*) are weighted."""
    n = len(pts)
    W = sum(p['w'] for p in pts) or 1.0
    sym = [(p['sym'], p['w']) for p in pts]
    edges = (0.0,) + SYM_EDGES + (float('inf'),)
    buckets = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        inb = [w for x, w in sym if (x > lo + 1e-12 or lo == 0) and x <= hi + 1e-12]
        buckets.append((lo, hi, len(inb), sum(inb) / W))
    ws = [p['w'] for p in pts]
    tau, con, distinct = kendall([p['hw'] for p in pts], [p['sim'] for p in pts], ws) if n > 1 else (None, 0, 0)
    pcc = wpearson([p['sim'] for p in pts], [p['hw'] for p in pts], ws) if n >= 3 else None
    share = lambda f: (sum(1 for p in pts if f(p)), sum(p['w'] for p in pts if f(p)) / W)
    return {'n': n, 'nb': round(W), 'buckets': buckets, 'pcts': [(q, weighted_rank(sym, q)) for q in PERCENTILES],
            'zero': share(lambda p: p['sym'] == 0), 'tau': tau, 'con': con, 'distinct': distinct,
            'pcc': pcc, 'over': share(lambda p: p['ratio'] > 1), 'under': share(lambda p: p['ratio'] < 1)}


def fmt_metric(k, v, d=None):
    """d: the metric dict, for the count behind ≤50% (shown on hover)."""
    if v is None:
        return '–'
    if k == 'mean':
        return pct(v)
    if k == 'le50' and d is not None:
        if d.get('nb', 1) > 1:
            return ('<span title="%s of %s configurations; share with each of the %d benchmarks weighted '
                    'equally">%s</span>' % (num(d['n_le50']), num(d['n_rel']), d['nb'], pct(v, False)))
        return '<span title="%s of %s configurations">%s</span>' % (num(d['n_le50']), num(d['n_rel']),
                                                                    pct(v, False))
    if k in TRAJ_KEYS:
        return ('−' if v < 0 else '') + '%.4f' % abs(v)
    return pct(v, False)


def dual(raw, anc):
    """Both modes in the page; CSS shows the one that is selected."""
    return '<span class="mr">%s</span><span class="ma">%s</span>' % (raw, anc)


def signed(k, v, text):
    if k == 'mean' and v is not None:
        return '<span class="%s">%s</span>' % ('pos' if v >= 0 else 'neg', text)
    return text


def metric_cells(d, plain=False):
    """Table cells for both modes; plain rows (benchmarks) are grey with no sign colours."""
    out = []
    for k, _, _, _ in METRICS:
        parts = []
        for mode in MODES:
            v = d[mode][k]
            t = fmt_metric(k, v, d[mode])
            parts.append(t if plain else signed(k, v, t))
        out.append('<td class="n">%s</td>' % dual(*parts))
    return ''.join(out)


def metric_stats(d, used_note=None):
    parts = []
    for mode in MODES:
        spans = []
        for k, sh, _, _ in METRICS:
            v = d[mode][k]
            cls = 'stat'
            if k == 'mean' and v is not None:
                cls += ' pos' if v >= 0 else ' neg'
            spans.append('<span class="%s">%s %s</span>' % (cls, sh, fmt_metric(k, v, d[mode])))
        if mode == 'anc' and used_note:
            spans.append('<span class="muted used">%s</span>' % used_note)
        parts.append(''.join(spans))
    return '<div class="metrics">%s</div>' % dual(*parts)


def metric_head(sh, better):
    if better > 0:
        return '%s <span class="better up">(↑)</span>' % sh
    if better < 0:
        return '%s <span class="better down">(↓)</span>' % sh
    return sh


def better_mark(better):
    """Which way is better, for the metric tiles."""
    if better > 0:
        return '<span class="better up" title="higher is better">(↑)</span>'
    if better < 0:
        return '<span class="better down" title="lower is better">(↓)</span>'
    return '<span class="better zero" title="closer to 0 is better">(close to 0)</span>'


def anc_used_note(n_rel, n_total, dropped):
    s = 'error metrics on %s of %s configurations (first of each trajectory excluded' % (num(n_rel), num(n_total))
    if dropped:
        s += '; %d dropped: shifted value ≤ 0' % dropped
    return s + ')'


def prefix_ids(body, pfx):
    """Give every element id (and every reference to one) in a ground-truth view its own prefix,
    so the three views can sit in one page."""
    return re.sub(r'(?<![\w-])(id|data-target|data-table)="', lambda m: '%s="%s' % (m.group(1), pfx), body)


def report_tab(data, version, n_sim_ok, prof='event', unmodeled=()):
    if not data['benches']:
        return ('<p class="headline">No simulated configuration matches a <b>%s</b> hardware measurement.</p>'
                % e(GT_LABEL[prof])), '[]', '{}'
    nb = len(data['benches'])
    head = ('<p class="headline"><b class="sname">%d</b> suites · <b class="bname">%d</b> benchmarks · '
            '<b>%s</b> configurations compared (simulation vs hardware)</p>'
            % (len(data['suites']), nb, num(data['n'])))
    us = lambda cycles: '%s µs' % ('%.3g' % (cycles / data['freq']))
    conv = ('<br><span class="conv" title="at %.0f MHz">10K cycles ≈ %s · 100K ≈ %s · 1M ≈ %s</span>'
            % (data['freq'], us(1e4), us(1e5), us(1e6)))
    tiles1 = [
        ('Suites', '<span class="sname">%d</span>' % len(data['suites']), ''),
        ('Benchmarks', '<span class="bname">%d</span>' % nb, ''),
        ('Configurations', num(data['n']), 'of %s simulated' % num(n_sim_ok)),
        (('Hardware cycles', 'ncu', 'measured directly (gpc__cycles_elapsed.max)' + conv) if prof == 'ncu' else
         ('Clock for cycles', '%.0f MHz' % data['freq'], '%s time × simulated H100 core clock' % GT_LABEL[prof] + conv)),
    ]
    tiles2 = []
    for k, sh, full, better in METRICS:
        vals, subs = [], []
        for mode in MODES:
            o = data['overall'][mode]
            vals.append(signed(k, o[k], fmt_metric(k, o[k])))
            if k in TRAJ_KEYS:
                subs.append('average of %d benchmarks · %d trajectories' % (o['nb_' + k], o['nt_' + k]))
            elif k == 'le50':
                subs.append('average of %d benchmarks · %s of %s configurations'
                            % (o['nb'], num(o['n_le50']), num(o['n_rel'])))
            elif k == 'maxsym':
                subs.append('over %s configurations' % num(o['n_rel']))
            elif k == 'medsym':
                subs.append('weighted median · %d benchmarks · %s configurations' % (o['nb'], num(o['n_rel'])))
            else:
                subs.append('average of %d benchmarks · %s configurations' % (o['nb'], num(o['n_rel'])))
        tiles2.append(('%s (%s)' % (full, sh), dual(*vals), dual(*subs), better_mark(better),
                       '<span class="rng" title="value range">%s</span>' % METRIC_RANGE[k]))
    notes = [
        'Each point is one configuration. <span class="key sim">Simulation</span> = MGPUSim simulated '
        'cycles (<code>%s</code>); <span class="key hw">hardware</span> = %s. '
        'A trajectory is one line on a chart: the configurations of a benchmark that share the same '
        'non-scaling parameters, ordered by the scaling value; a benchmark with several of them has a menu to '
        'switch. Suites are those of the benchmark files, except that tier 3 is grouped by library (cublas, '
        'cufft, ...) and every tier 5 model is a suite of its own. '
        '<b>Every benchmark weighs the same.</b> Benchmarks have different numbers of configurations, so a '
        'benchmark value pools its own configurations, and a suite or the page then averages its benchmarks: '
        'each configuration weighs 1 / (the number of configurations of its benchmark). MeanSE, ≤50%%, MRE '
        'and MARE of a suite or the page are therefore the averages of the benchmark values, MedSE is the '
        'median with these weights, and MaxSE is the largest error of any configuration (weights do not '
        'change a maximum). PCC and MALGE belong to a trajectory: a benchmark averages its trajectories, and '
        'a suite or the page averages the benchmarks. '
        '<span class="warn-inline">!</span> marks a benchmark whose trace contains kernels that the '
        'hardware timing does not include; hover it for details. It is grey when those launches are excluded from the simulated cycles in every '
        'configuration, so the comparison is already exact.' % (
            e(version), ('median ncu-measured cycles over the repetitions (%s)' % e(GT_DESC['ncu'])) if prof == 'ncu'
            else 'median %s time over the repetitions × %.0f MHz (%s)' % (
                e(GT_LABEL[prof]), data['freq'], e(GT_DESC[prof]))),
        '<b>Ground truth</b> (switch at the top left): the page holds one complete report per hardware '
        'profiler. <b>ncu</b> (Nsight Compute) measures the cycles of each timed kernel directly; <b>nsys</b> '
        '(Nsight Systems) and <b>event</b> (the benchmark\'s CUDA events) measure time, converted at the '
        'simulated clock. Every repetition of a configuration runs once under each of them, one after the other. '
        'The clock is not locked: ncu also measures it, and a run more than 2% away from the simulated clock gets '
        'a warning in the profiling log but is kept. Where the hardware ran slower than that clock, the nsys and '
        'event cycles come out too high and ncu is the better reference. ncu '
        'does not profile memory copies, so a benchmark that only copies memory would be missing from its '
        'report; compare the configuration counts before comparing the metrics across ground truths.',
        '<b>First-point anchored</b> (switch at the top right): within each trajectory the simulation is shifted '
        'by one constant number of cycles, hardware − simulation at the first (smallest) scaling value, so '
        'the first point matches hardware exactly and every later point moves by the same amount. This '
        'removes a fixed per-run overhead difference. Every metric and chart on this page then uses the '
        'shifted simulation: the error metrics and the overview charts leave out the first point of '
        'each trajectory (its error is 0 by construction), and a shifted value that is not positive is '
        'dropped. Benchmark charts show the anchored simulation, with the raw simulation as a faint dashed '
        'line. Grey frames turn light blue in this mode.',
        '<b>Symmetric error</b> = |simulation − hardware| / min(simulation, hardware) for each '
        'configuration, so an overestimate and an underestimate by the same factor count the same: 2× too '
        'slow and 2× too fast are both 100%%, 10× either way is 900%%. <b>MeanSE</b>, <b>MedSE</b> and '
        '<b>MaxSE</b> are its mean, median and maximum over the configurations (weighted as above); the median is the '
        'nearest-rank median (the smallest value with at least half of the weight at or below it; for one '
        'benchmark, the lower middle value for an even count). <b>≤50%%</b> is the weighted share of '
        'configurations whose symmetric error is at most 50%% (hover it for the count); higher is better.',
        '<b>MRE</b> (mean relative error) = (simulation − hardware) / hardware for each configuration, '
        'averaged over the configurations (weighted as above). It is signed, so over- and underestimates cancel.',
        '<b>MARE</b> (mean absolute relative error) = the average of |simulation − hardware| / hardware '
        'over the configurations (weighted as above). It does not cancel; lower is better. An underestimate '
        'counts at most 100%%.',
        '<b>PCC</b> (Pearson correlation coefficient) = the Pearson correlation between simulated cycles '
        'and hardware cycles along a trajectory (linear values, no log): does the simulation rise and fall '
        'with the hardware? Range −1 to 1, higher is better. Large configurations weigh the most, since '
        'the values are not log-scaled. Adding a constant does not change it, so raw and anchored differ '
        'only in which configurations are drawable. Computed for trajectories with at least %d '
        'configurations and left out where the simulated or the hardware cycles do not change.'
        % PCC_MIN_POINTS,
        '<b>MALGE</b> (mean absolute log-growth error) = (1 / (N − 1)) Σ |Δln S<sub>i</sub> − '
        'Δln H<sub>i</sub>| along a trajectory of N configurations, where Δln S<sub>i</sub> and '
        'Δln H<sub>i</sub> are the changes of the natural log of simulated and hardware cycles from one '
        'scaling value to the next: does each step grow by the right amount? A constant factor does not '
        'count (simulation = 2 × hardware everywhere gives 0). 0.10 is about a 10%% error in each '
        "step's growth factor; lower is better. Computed for trajectories with at least %d "
        'configurations.' % MALGE_MIN_POINTS,
        '<b>Overview charts</b> (all configurations of the page together, each weighted 1 / (the '
        'configurations of its benchmark), so every benchmark weighs the same). <i>Simulated / hardware '
        'time</i>: every configuration sorted by simulated ÷ hardware cycles on a log<sub>2</sub> axis, red '
        'above 1× (simulation slower than hardware), blue below; each dot takes horizontal space in '
        'proportion to its weight, so a benchmark with many configurations has densely packed dots. The '
        'caption gives configuration counts with the weighted shares in parentheses. <i>Symmetric error '
        'distribution</i>: the weighted share of configurations at or below each error (log axis), with the '
        'configuration count and the weighted share per error range and the weighted nearest-rank '
        'percentiles; P90 means configurations holding at least 90%% of the weight have that error or less. '
        '<i>Hardware time bands</i> (thin lines in the first two charts, and <i>Symmetric error by hardware '
        'time</i>): the configurations split by how long they run on the hardware. Within a band every benchmark '
        'again weighs the same. Point at a band in a legend to single it out, click to keep it. '
        'In the charts with one dot per configuration, point near a dot to see its values. '
        '<i>Hardware vs simulated cycles</i>: one dot per configuration on log axes, dashed line = equal. The '
        'grey bands are symmetric errors of at most 100%%, 200%% and 300%%, i.e. within a factor of 2, 3 and 4. '
        '<i>Rank</i>: the same configurations by their position in the order of hardware and of simulated '
        'cycles; equal values share their average rank. '
        '<i>Symmetric error of every benchmark</i>: one column per benchmark, sorted by MeanSE. The error axes of '
        'this chart and of <i>Symmetric error by hardware time</i> start at 0.1%; smaller errors are drawn there. '
        "Kendall's τ-b is the rank correlation of the two, each pair of configurations weighted by the "
        'product of their weights; pairs ordered correctly = the weighted share of pairs with different '
        'hardware times whose simulated times are ordered the same way; pooled PCC = the weighted Pearson '
        'correlation of the cycles (linear) over all these configurations together (unlike PCC above, which '
        'is per trajectory); the largest configurations dominate it.',
        '<b>Axis scale</b>: the Log / Linear switch at the top right of every benchmark chart redraws that chart. '
        'Log, the default, makes the cycles axis logarithmic, and the scaling axis too when its values span a '
        'factor of 8 or more; values at or below zero cannot be drawn on it. Linear makes both axes linear. The '
        'switch changes only the drawing: the data and every metric stay the same.',
    ]
    notes = [n.replace('%%', '%') for n in notes]      # only some of them went through the % operator
    if unmodeled:
        notes.insert(1, '<b>Not modeled yet:</b> tensor-core instructions (HMMA, HGMMA, DMMA) and TMA copies '
                        'take one cycle in the simulator, and TMA copies cause no memory traffic. The '
                        'benchmarks that use them may look accurate only because errors cancel: %s.'
                     % ', '.join('<code>%s</code>' % e(b) for b in unmodeled))
    note = '<div class="notes">%s</div>' % ''.join('<p>%s</p>' % n for n in notes)
    rows = []
    for s in data['suites']:
        rows.append('<tr class="srow"><td class="tier">tier%d</td><td><button type="button" class="link s" '
                    'data-target="suite-%s">%s</button></td><td>%d</td><td class="n">%s</td>%s</tr>' % (
                        s['tier'], e(s['name']), e(s['name']), s['nb'], num(s['nc']), metric_cells(s)))
        for b in data['benches']:
            if b['suite'] != s['name']:
                continue
            rows.append('<tr class="brow"><td></td><td></td><td><button type="button" class="link b" '
                        'data-target="bench-%d">%s</button></td><td class="n">%s</td>%s</tr>' % (
                            data['benches'].index(b), e(b['short']), num(b['n']),
                            metric_cells(b, plain=True)))
    for i in range(SUITE_ROWS_SHOWN, len(rows)):
        rows[i] = rows[i].replace('<tr class="', '<tr data-extra="1" hidden class="', 1)
    more = ''
    if len(rows) > SUITE_ROWS_SHOWN:
        more = ('<button type="button" class="expand" id="suite-expand" aria-expanded="false" '
                'data-total="%d" data-shown="%d"><span class="label">Show all %d rows</span>'
                '<svg class="chev" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 6l4 4 4-4" '
                'fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
                'stroke-linejoin="round"/></svg></button>' % (len(rows), SUITE_ROWS_SHOWN, len(rows)))
    mhead = ''.join('<th class="r" data-col="%s" data-full="%s">%s</th>' % (e(sh), e(full), metric_head(sh, better))
                    for _, sh, full, better in METRICS)
    stable = ('<section><h2>Suites and benchmarks</h2><div class="tablewrap mid"><table class="plain" '
              'id="suite-table"><thead><tr><th>Tier</th><th>Suite</th><th>Benchmarks</th>'
              '<th class="r">Configurations</th>%s</tr></thead><tbody>%s</tbody></table>%s</div></section>'
              % (mhead, ''.join(rows), more))
    panels = []
    for s in data['suites']:
        cards = []
        for b in [b for b in data['benches'] if b['suite'] == s['name']]:
            idx = data['benches'].index(b)
            sel = ''
            if len(b['combos']) > 1:
                opts = ''.join('<option value="%d">%s (%d)</option>' % (j, e(c['label']), len(c['points']))
                               for j, c in enumerate(b['combos']))
                sel = ('<label class="combo"><span class="muted">Non-scaling parameters</span>'
                       '<select id="combo-%d" data-b="%d">%s</select></label>' % (idx, idx, opts))
            elif b['combos']:
                sel = '<p class="muted combo-one">%s</p>' % e(b['combos'][0]['label'])
            used = anc_used_note(b['anc']['n_rel'], b['n'], b['anc']['dropped'])
            cards.append(
                '<article class="card bench" id="bench-%d"><header><span class="tag b">benchmark</span>'
                '<span class="warn" id="warn-%d" tabindex="0" hidden aria-label="kernel note">!'
                '<span class="tip" role="tooltip" id="tip-%d"></span></span>'
                '<h3>%s</h3><span class="muted">%d configurations</span></header>%s%s'
                '<div class="chart" id="chart-%d"></div>'
                '<p class="muted combo-err" id="cerr-%d"></p></article>' % (
                    idx, idx, idx, e(b['short']), b['n'], metric_stats(b, used), sel, idx, idx))
        s_used = anc_used_note(sum(b['anc']['n_rel'] for b in data['benches'] if b['suite'] == s['name']),
                               s['nc'], s['anc']['dropped'])
        panels.append(
            '<section class="suite" id="suite-%s"><header class="suite-head"><span class="tag s">suite</span>'
            '<h2>%s</h2><span class="muted">%d benchmarks · %s configurations</span></header>%s'
            '<div class="cards">%s</div></section>' % (
                e(s['name']), e(s['name']), s['nb'], num(s['nc']), metric_stats(s, s_used), ''.join(cards)))
    keys = [m[0] for m in METRICS] + ['n_rel', 'n_le50', 'dropped']
    js = json.dumps([{
        'sp': b['sp'], 'numeric': b['numeric'], 'logx': b['logx'],
        'combos': [{'raw': {k: c['raw'][k] for k in keys}, 'anc': {k: c['anc'][k] for k in keys},
                    'note': c['note'],
                    'p': [[p['x'], p['sv'], p['sim'], round(p['hw']), p['err'], p['hw_ms'], p['reps']]
                          for p in c['points']]} for c in b['combos']]} for b in data['benches']],
        separators=(',', ':'))
    gcaps = {}
    for mode in MODES:
        st = data['pooled'][mode]['stats']
        share = lambda cw: '%s (%s)' % (num(cw[0]), pct(cw[1], False))
        gcaps.setdefault('scurve', []).append(
            '%s configurations of %d benchmarks · <span class="pos">slower than hardware: %s</span> · '
            '<span class="neg">faster: %s</span>' % (num(st['n']), st['nb'], share(st['over']), share(st['under'])))
        rows_b = []
        for lo, hi, c, wc in st['buckets']:
            lab = ('≤%s' % pct(hi, False)) if lo == 0 else (
                '>%s' % pct(lo, False) if hi == float('inf') else '%s–%s' % (pct(lo, False), pct(hi, False)))
            rows_b.append('<tr><td>%s</td><td class="n">%s</td><td class="n">%s</td></tr>'
                          % (lab.replace('.00%', '%'), num(c), pct(wc, False)))
        gcaps.setdefault('cdf', []).append(
            '<table class="buckets"><tbody>%s</tbody></table><p class="pcts">%s</p><p>Exact zero error: %s</p>'
            % (''.join(rows_b), ' · '.join('P%d %s' % (round(q * 100), pct(v, False) if v is not None else '–')
                                            for q, v in st['pcts']), share(st['zero'])))
        gcaps.setdefault('scatter', []).append('pooled PCC = %s' % fmt_metric('pcc', st['pcc']))
        gcaps.setdefault('rank', []).append(
            "Kendall's τ-b = %s · pairs ordered correctly: %s" % (
                fmt_metric('pcc', st['tau']), pct(st['con'] / st['distinct'], False) if st['distinct'] else '–'))
    fig = ('<figure class="gchart"><figcaption>%s</figcaption><div class="gplot" id="g-%s"></div>'
           '<div class="glegend" id="g-%s-legend"></div><div class="gcap">%s</div></figure>')
    chart = lambda title, name, cap: fig % (title, name, name, cap)
    overview = ('<section><h2>All configurations</h2><div class="gcharts">%s%s%s</div>'
                '<div class="gcharts two">%s%s</div>'
                '<figure class="gchart wide"><figcaption>Symmetric error of every benchmark, largest mean first'
                '</figcaption><div class="bwrap" id="g-bench"></div><div class="gcap">%s</div></figure></section>' % (
        chart('Simulated / hardware time, sorted', 'scurve', dual(*gcaps['scurve'])),
        chart('Symmetric error distribution (CDF)', 'cdf', dual(*gcaps['cdf'])),
        chart('Hardware vs simulated cycles', 'scatter', dual(*gcaps['scatter'])),
        chart('Rank: hardware vs simulated', 'rank', dual(*gcaps['rank']) +
              '<p>Rank 1 is the shortest configuration. On the dashed line both ranks are equal.</p>'),
        chart('Symmetric error by hardware time', 'timebox',
              '<p>Box: middle half of the configurations and their median. Diamond: mean. Whiskers: furthest '
              'value within 1.5 × the box height. Circles: values beyond them.</p>'),
        '<p>One column per benchmark; scroll sideways for the rest, click a column to open its benchmark. '
        '<b>Diamond</b>: MeanSE. Box: middle half of its configurations and their median. Whiskers: furthest value '
        'within 1.5 × the box height. Every configuration is a dot, <span class="pos">slower</span> or '
        '<span class="neg">faster</span> than hardware; open circles are outliers beyond the whiskers. The sideways '
        'position of a dot means nothing, it only keeps dots apart. Dashed line: MeanSE of the page.</p>'))
    gjs = json.dumps(dict({mode: [[p['ratio'], p['sym'], round(p['hw']), round(p['sim']), p['label'], round(p['w'], 6),
                                   p['b']] for p in data['pooled'][mode]['points']] for mode in MODES},
                          freq=data['freq'], names=[b['name'] for b in data['benches']],
                          msym={mode: data['overall'][mode]['msym'] for mode in MODES}),
                     separators=(',', ':'))
    body = (head + tiles_html(tiles1) + tiles_html(tiles2, 'metric-tiles') + overview + stable +
            ''.join(panels) + '<section><h2>How to read this page</h2>%s</section>' % note)
    return prefix_ids(body, prof + '-'), js, gjs


# ── html helpers ─────────────────────────────────────────────────────────
def tiles_html(tiles, extra=''):
    """Tiles of (title, value, subtitle[, right of the title[, right of the subtitle]])."""
    out = []
    for t in tiles:
        k, v, s, kr, sr = (tuple(t) + ('', ''))[:5]
        kc, sc = ('k', 's')
        if kr:
            k, kc = '<span class="kl">%s</span>%s' % (k, kr), 'k split'
        if sr:
            s, sc = '<span class="sl">%s</span>%s' % (s, sr), 's split'
        out.append('<div class="tile"><span class="%s">%s</span><span class="v">%s</span>'
                   '<span class="%s">%s</span></div>' % (kc, k, v, sc, s))
    return '<div class="tiles %s">%s</div>' % (extra, ''.join(out))


def tier_filter(tid, n):
    return ('<div class="tierbar" role="group" aria-label="Filter by tier" data-table="%s">'
            '<span class="muted">Show</span>'
            '<button type="button" data-tier="" aria-pressed="true">All %d</button>'
            '<button type="button" data-tier="1" aria-pressed="false">Tier 1</button>'
            '<button type="button" data-tier="2" aria-pressed="false">Tier 2</button>'
            '<span class="muted">click a column header to sort</span></div>' % (tid, n))


def table_html(tid, cols, trs):
    th = []
    for i, (label, numeric) in enumerate(cols):
        if numeric is None:
            th.append('<th>%s</th>' % label)
        else:
            th.append('<th%s><button type="button" data-col="%d"%s aria-sort="none">%s</button></th>' % (
                ' class="r"' if numeric else '', i, ' data-num="1"' if numeric else '', label))
    return ('<div class="tablewrap"><table class="sortable" id="%s"><thead><tr>%s</tr></thead>'
            '<tbody>%s</tbody></table></div>' % (tid, ''.join(th), '\n'.join(trs)))


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Simulation vs Hardware Report</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
{{trace_style}}
/* report additions: tab bar on top, one panel per tab; red = simulation, blue = hardware */
:root { --anchor: #8ec3ee; --anchor-strong: #2f7fc4; --sim: #c4382b; --hw: #1f5fae; --suite: #6c3fc4; --bench: #1e7a4c; --warn: #e8930c; --warn-on: #3d2400; --warn-bg: #fff3dc; --warn-ink: #6b3f00; }
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) { --anchor: #3f77a8; --anchor-strong: #4f95d4; --sim: #f0806f; --hw: #6ea4ea; --suite: #b79cf2; --bench: #6fcf97; --warn: #f0a530; --warn-on: #2a1900; --warn-bg: #3a2a10; --warn-ink: #ffd89a; }
}
:root[data-theme="dark"] { --anchor: #3f77a8; --anchor-strong: #4f95d4; --sim: #f0806f; --hw: #6ea4ea; --suite: #b79cf2; --bench: #6fcf97; --warn: #f0a530; --warn-on: #2a1900; --warn-bg: #3a2a10; --warn-ink: #ffd89a; }
/* suite = purple, benchmark = green, wherever they appear */
.tag { display: inline-block; font-size: 10.5px; font-weight: 600; letter-spacing: .02em; line-height: 1.5;
       padding: 0 6px; border: 1px solid currentColor; border-radius: 4px; align-self: center; }
.tag.s, .sname { color: var(--suite); }
.tag.b, .bname { color: var(--bench); }
.suite-head h2 { color: var(--suite); }
.bench h3 { color: var(--bench); }
#panel-trace #t td b { color: var(--bench); }
.tabs { position: sticky; top: 0; z-index: 5; background: var(--bg); border-bottom: 1px solid var(--line); }
.tabs nav { max-width: 1480px; margin: 0 auto; padding: 10px 20px 0; display: flex; gap: 4px; flex-wrap: wrap; align-items: end; }
.tabs a { color: var(--muted); text-decoration: none; padding: 8px 14px 10px; border-bottom: 2px solid transparent; font-weight: 500; }
.tabs a[aria-current="page"] { color: var(--ink); border-bottom-color: var(--accent); }
.tabs a:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.panel[hidden] { display: none; }
.headline { font-size: 18px; margin: 0; max-width: none; }
.tierbar { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
.tierbar button, button.jump { font: inherit; font-size: 13px; padding: 4px 12px; border-radius: 999px; border: 1px solid var(--line); background: var(--surface); color: var(--ink); cursor: pointer; }
.tierbar button[aria-pressed="true"] { border-color: var(--accent); color: var(--accent); }
button.jump { border-radius: 6px; padding: 1px 8px; color: var(--suite); border-color: currentColor; font-weight: 500; }
table.sortable, table.plain { border-collapse: collapse; width: 100%; font-size: 13.5px; }
table.sortable { min-width: 1080px; }
table.plain { min-width: 0; }
table.plain th, table.plain td { padding: 8px 10px; border-bottom: 1px solid var(--line); text-align: left; }
table.plain th { font-weight: 600; font-size: 12.5px; color: var(--muted); }
th.r, td.n, table.plain th.r, table.plain td.n { text-align: right; }
.tablewrap.narrow { max-width: 720px; }
td.err { color: var(--muted); font-size: 12px; max-width: 280px; }
.stat { font-variant-numeric: tabular-nums; font-size: 13px; padding: 1px 8px; border-radius: 999px; border: 1px solid var(--line); }
.pos { color: var(--sim); }
.neg { color: var(--hw); }
.suite { display: grid; gap: 14px; background: var(--surface); border: 1px solid var(--line); border-left: 4px solid var(--suite); border-radius: 10px; padding: 18px; }
.suite-head, .bench header { display: flex; gap: 10px; flex-wrap: wrap; align-items: baseline; }
.suite-head h2 { font-size: 20px; }
.cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 460px), 1fr)); gap: 14px; }
.bench { background: var(--bg); gap: 8px; border-left: 3px solid var(--bench); }
.bench h3 { margin: 0; font-size: 16px; font-weight: 600; }
.combo { display: grid; gap: 2px; }
.combo select { font: inherit; font-size: 13px; padding: 4px 6px; border-radius: 6px; border: 1px solid var(--line); background: var(--surface); color: var(--ink); max-width: 100%; }
.combo select:focus-visible { outline: 2px solid var(--accent); }
.combo-one, .combo-err { margin: 0; }
#panel-report .tiles { grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); }
.warn, .warn-inline { display: inline-flex; align-items: center; justify-content: center; width: 17px; height: 17px;
  border-radius: 4px; border: 1px solid currentColor; color: var(--warn); font-weight: 700; font-size: 11.5px; line-height: 1; }
.warn { position: relative; cursor: help; align-self: center; }
.warn[hidden] { display: none; }
.warn:focus-visible { outline: 2px solid var(--warn); outline-offset: 2px; }
.warn .tip { display: none; position: absolute; left: calc(100% + 8px); top: 50%; transform: translateY(-50%);
  z-index: 10; width: max-content; max-width: 340px; padding: 8px 10px; border-radius: 6px; font-weight: 400;
  font-size: 12.5px; line-height: 1.45; text-align: left; white-space: normal;
  background: var(--warn-bg); color: var(--warn-ink); border: 1px solid var(--warn); box-shadow: 0 4px 14px rgba(0,0,0,.12); }
.warn:hover .tip, .warn:focus .tip { display: block; }
.warn-inline { vertical-align: -3px; margin: 0 2px; }
.warn.ok { color: var(--muted); }
.warn.ok:focus-visible { outline-color: var(--muted); }
.warn.ok .tip { background: var(--surface); color: var(--ink); border-color: var(--line); }
#suite-table tr.srow td { font-weight: 500; border-top: 1px solid var(--line); }
#suite-table tr.srow td:first-child { white-space: nowrap; }
#suite-table tr.brow td { font-size: 13px; padding-top: 5px; padding-bottom: 5px; color: var(--muted); }
button.link { all: unset; cursor: pointer; }
button.link.b { color: var(--bench); }
button.link.s { color: var(--suite); font-weight: 600; }
button.link:hover { text-decoration: underline; }
button.link:focus-visible { outline: 2px solid var(--bench); outline-offset: 2px; }
.better { font-weight: 600; }
.better.up { color: var(--sim); }
.better.down { color: var(--hw); }
.tablewrap.mid { width: fit-content; max-width: 100%; }
#suite-table { width: auto; }
#suite-table th, #suite-table td { white-space: nowrap; }
#suite-table th + th, #suite-table td + td { padding-left: 18px; }
.notes { display: grid; gap: 6px; }
.notes p { margin: 0; max-width: 118ch; color: var(--muted); font-size: 13px; }
.notes b { color: var(--ink); font-weight: 600; }
.metrics { display: flex; gap: 8px; flex-wrap: wrap; }
.tiles.metric-tiles { margin-top: -14px; }
#panel-report .tiles.metric-tiles .tile { grid-template-rows: auto 1fr auto; }
.tile .split { display: flex; justify-content: space-between; align-items: baseline; gap: 10px; }
.tile .s.split { align-items: flex-end; }
.tile .k .better { font-size: 12px; white-space: nowrap; }
.better.zero { color: var(--muted); }
.tile .s .rng { font-size: 12px; white-space: nowrap; font-variant-numeric: tabular-nums; }
#panel-report .tiles.metric-tiles { grid-template-columns: repeat(4, minmax(0, 1fr)); }
@media (max-width: 900px) { #panel-report .tiles.metric-tiles { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.gcharts { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 330px), 1fr)); gap: 14px; }
.gchart { margin: 0; background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 14px 14px 12px; display: grid; gap: 6px; align-content: start; }
.gchart figcaption { font-weight: 600; font-size: 14px; }
.gcap { font-size: 12.5px; color: var(--muted); font-variant-numeric: tabular-nums; }
.gcap p { margin: 4px 0 0; }
.gcap .pcts { color: var(--ink); }
table.buckets { border-collapse: collapse; width: 100%; min-width: 0; font-size: 12px; }
table.buckets td { padding: 1px 4px; border-bottom: 1px dotted var(--line); }
table.buckets td.n { text-align: right; }
body.anchored #panel-report .gchart { border-color: var(--anchor); }
.gplot svg { display: block; width: 100%; height: auto; }
.gchart { min-width: 0; }
.gplot svg .grid.faint { opacity: .5; }
.gplot svg .grid { stroke: var(--line); stroke-width: 1; }
.gplot svg .ax { fill: var(--muted); font: 10.5px var(--font-body); }
.gplot svg .eq { stroke: var(--muted); stroke-width: 1; stroke-dasharray: 4 3; fill: none; }
.gplot svg .over { fill: var(--sim); }
.gplot svg .under { fill: var(--hw); }
.gplot svg .same { fill: var(--muted); }
.gplot svg .lcdf { stroke: var(--ink); stroke-width: 1.8; fill: none; }
/* hardware time bands: an ordered ramp, short (light) to long (dark; reversed in dark mode) */
:root { --b0: #6cc5b4; --b1: #45a999; --b2: #2a8c7f; --b3: #1c7066; --b4: #12554d; --b5: #093b35; --shade: 27, 35, 48; }
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) { --b0: #1f6f66; --b1: #2f8a7f; --b2: #46a598; --b3: #66bfb2; --b4: #8ed8cc; --b5: #bdf0e7; --shade: 229, 233, 239; }
}
:root[data-theme="dark"] { --b0: #1f6f66; --b1: #2f8a7f; --b2: #46a598; --b3: #66bfb2; --b4: #8ed8cc; --b5: #bdf0e7; --shade: 229, 233, 239; }
.gcharts.two { grid-template-columns: repeat(auto-fit, minmax(min(100%, 420px), 1fr)); margin-top: 14px; }
.gchart.wide { margin-top: 14px; }
.tile .conv { font-size: 12px; font-variant-numeric: tabular-nums; }
.gplot svg .band { fill: none; stroke-width: 1.3; }
.gplot svg .shade { fill: rgba(var(--shade), .09); }
.gplot svg .rk { fill: var(--ink); fill-opacity: .45; }
.gplot svg .hot { stroke: var(--ink); stroke-width: 2; pointer-events: none; }
.gplot svg .box, .bwrap svg .box { fill: rgba(var(--shade), .10); stroke: var(--muted); stroke-width: 1; }
.gplot svg .med, .bwrap svg .med { stroke: var(--ink); stroke-width: 2; }
.gplot svg .wh, .bwrap svg .wh { stroke: var(--muted); stroke-width: 1; }
.gplot svg .mean, .bwrap svg .mean { fill: var(--ink); stroke: var(--surface); stroke-width: 1.5; }
.gplot svg .out { fill: none; stroke: var(--muted); }
.glegend { display: flex; flex-wrap: wrap; gap: 2px 4px; font-size: 12px; color: var(--muted); }
.glegend:empty { display: none; }
.glegend button, .glegend span.li { font: inherit; color: inherit; background: none; border: 1px solid transparent; border-radius: 6px; padding: 1px 6px; display: inline-flex; gap: 6px; align-items: center; }
.glegend button { cursor: pointer; }
.glegend button:hover, .glegend button[aria-pressed="true"] { border-color: var(--line); color: var(--ink); }
.glegend button:focus-visible { outline: 2px solid var(--accent); }
.glegend i { width: 14px; height: 4px; border-radius: 2px; display: inline-block; }
.glegend i.sq { height: 11px; border: 1px solid var(--line); }
.gcharts.hl [data-band]:not(.on), .gcharts.hl .lcdf { opacity: .12; }
.gcharts.hl .band.on { stroke-width: 2.6; }
/* one column per benchmark: the y axis stays, the columns scroll */
.bwrap { display: flex; min-width: 0; }
.bwrap .bscroll { overflow-x: auto; flex: 1 1 auto; min-width: 0; }
.bwrap .bscroll:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.bwrap svg { display: block; flex: none; }
.bwrap .bscroll::-webkit-scrollbar { height: 10px; }
.bwrap .bscroll::-webkit-scrollbar-track { background: rgba(var(--shade), .06); border-radius: 5px; }
.bwrap .bscroll::-webkit-scrollbar-thumb { background: rgba(var(--shade), .35); border-radius: 5px; }
.gchart.wide .gcap p { max-width: none; }
.bwrap svg .grid { stroke: var(--line); stroke-width: 1; }
.bwrap svg .ax { fill: var(--muted); font: 11px var(--font-body); }
.bwrap svg .eq { stroke: var(--muted); stroke-width: 1.2; stroke-dasharray: 5 4; }
.bwrap svg .over { fill: var(--sim); stroke: var(--sim); }
.bwrap svg .under { fill: var(--hw); stroke: var(--hw); }
.bwrap svg .same { fill: var(--muted); stroke: var(--muted); }
.bwrap svg circle { stroke-width: 0; }
.bwrap svg circle.ol { fill: var(--surface); stroke-width: 1.4; }
.bwrap svg .col { cursor: pointer; }
.bwrap svg .col .hit { fill: transparent; }
.bwrap svg .col:hover .hit, .bwrap svg .col:focus-visible .hit { fill: rgba(var(--shade), .06); }
.bwrap svg .col:hover .ax, .bwrap svg .col:focus-visible .ax { fill: var(--ink); }
.bwrap svg .col:focus { outline: none; }
/* raw / first-point anchored: both versions are in the page, one is shown */
body:not(.anchored) .ma, body.anchored .mr { display: none !important; }
.metrics > .mr, .metrics > .ma { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
.metrics .used { font-size: 12px; }
.report-head { display: grid; gap: 14px; }
.report-head h1 { margin-bottom: 4px; }
.switchrow { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px 28px; flex-wrap: wrap; }
.gtbox { display: grid; gap: 6px; justify-items: start; max-width: 380px; }
.gtsw { display: inline-flex; border: 1px solid var(--line); border-radius: 8px; overflow: hidden; background: var(--surface); }
.gtsw button { font: inherit; font-size: 13px; font-weight: 500; padding: 6px 14px; border: 0; background: transparent; color: var(--muted); cursor: pointer; }
.gtsw button + button { border-left: 1px solid var(--line); }
.gtsw button[aria-pressed="true"] { background: var(--muted); color: var(--surface); }
.gtsw button:focus-visible { outline: 2px solid var(--accent); outline-offset: -2px; }
.gt-desc { margin: 0; font-size: 12.5px; color: var(--muted); }
/* one view per ground truth; the switch picks which is shown */
body[data-gt="ncu"] .gtv:not([data-gt="ncu"]), body[data-gt="nsys"] .gtv:not([data-gt="nsys"]),
body[data-gt="event"] .gtv:not([data-gt="event"]) { display: none !important; }
/* a view wraps the sections of a tab: keep main's spacing between them */
.gtv { display: grid; gap: 28px; min-width: 0; }
/* 16:9 screens: a wider page */
main.panel { max-width: 1480px; }
.modebox { display: grid; gap: 6px; justify-items: end; max-width: 380px; }
.modesw { display: inline-flex; border: 1px solid var(--line); border-radius: 8px; overflow: hidden; background: var(--surface); }
.modesw button { font: inherit; font-size: 13px; font-weight: 500; padding: 6px 14px; border: 0; background: transparent; color: var(--muted); cursor: pointer; }
.modesw button + button { border-left: 1px solid var(--line); }
.modesw button[aria-pressed="true"] { background: var(--ink); color: var(--surface); }
body.anchored .modesw button[aria-pressed="true"] { background: var(--anchor-strong); color: #fff; }
.modesw button:focus-visible { outline: 2px solid var(--accent); outline-offset: -2px; }
.mode-desc { margin: 0; font-size: 12.5px; color: var(--muted); text-align: right; }
body.anchored .modesw { border-color: var(--anchor); }
body.anchored #panel-report .tile, body.anchored #panel-report .tablewrap { border-color: var(--anchor); }
body.anchored #panel-report .suite, body.anchored #panel-report .bench {
  border-top-color: var(--anchor); border-right-color: var(--anchor); border-bottom-color: var(--anchor); }
.chart svg .lraw { stroke: var(--sim); fill: none; stroke-width: 1.5; stroke-dasharray: 4 3; opacity: .4; }
.legend2 i.dash { background: repeating-linear-gradient(90deg, var(--sim) 0 4px, transparent 4px 7px) !important; opacity: .55; }
.expand { display: flex; align-items: center; justify-content: center; gap: 6px; width: 100%; padding: 9px;
  font: inherit; font-size: 13px; color: var(--muted); background: var(--surface); border: 0;
  border-top: 1px solid var(--line); cursor: pointer; }
.expand:hover { color: var(--ink); }
.expand:focus-visible { outline: 2px solid var(--accent); outline-offset: -2px; }
.expand .chev { width: 14px; height: 14px; transition: transform .2s ease; }
.expand[aria-expanded="true"] .chev { transform: rotate(180deg); }
@media (prefers-reduced-motion: reduce) { .expand .chev { transition: none; } }
.chart svg .grid { stroke: var(--line); stroke-width: 1; }
.chart svg .ax { fill: var(--muted); font: 11px var(--font-body); }
.chart svg .lsim { stroke: var(--sim); fill: none; stroke-width: 2; }
.chart svg .lhw { stroke: var(--hw); fill: none; stroke-width: 2; }
.chart svg .psim { fill: var(--sim); }
.chart svg .phw { fill: var(--hw); }
.chart svg circle[data-k] { cursor: default; }
.chart svg circle[data-k]:hover, .chart svg circle[data-k]:focus { stroke: var(--ink); stroke-width: 1.5; outline: none; }
.ptip { position: fixed; z-index: 30; pointer-events: none; background: var(--surface); color: var(--ink);
  border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px; font-size: 12.5px; line-height: 1.45;
  box-shadow: 0 6px 18px rgba(0,0,0,.14); font-variant-numeric: tabular-nums; min-width: 220px; }
.ptip[hidden] { display: none; }
.ptip-h { font-weight: 600; margin-bottom: 4px; }
.ptip-r { display: grid; grid-template-columns: 14px auto 1fr; gap: 6px; align-items: center; }
.ptip-r i { display: inline-block; width: 14px; height: 3px; border-radius: 2px; }
.ptip-r i.dash { background: repeating-linear-gradient(90deg, var(--sim) 0 4px, transparent 4px 7px); opacity: .55; }
.ptip-r b { font-weight: 500; text-align: right; padding-left: 12px; }
.ptip-f { color: var(--muted); font-size: 12px; }
.ptip-r + .ptip-f { margin-top: 4px; border-top: 1px solid var(--line); padding-top: 4px; }
.key { font-weight: 600; }
.key.sim { color: var(--sim); }
.key.hw { color: var(--hw); }
.legend2 { display: flex; gap: 14px; font-size: 12px; color: var(--muted); }
.chart-top { display: flex; align-items: center; gap: 10px; }
.chart-top .legend2 { flex: 1; flex-wrap: wrap; }
.scalesw { display: inline-flex; align-items: center; gap: 6px; flex: none; font-size: 11.5px; color: var(--muted); font-weight: 400; }
.scalesw .seg { display: inline-flex; border: 1px solid var(--line); border-radius: 6px; overflow: hidden; }
.scalesw button { font: inherit; font-size: 11.5px; padding: 2px 9px; border: 0; background: var(--surface); color: var(--muted); cursor: pointer; }
.scalesw button + button { border-left: 1px solid var(--line); }
.scalesw button[aria-pressed="true"] { background: var(--ink); color: var(--surface); }
.scalesw button:focus-visible { outline: 2px solid var(--accent); outline-offset: -2px; }
.legend2 i { display: inline-block; width: 14px; height: 3px; vertical-align: middle; margin-right: 5px; border-radius: 2px; }
{{accel_css}}</style>
</head>
<body class="anchored" data-gt="{{gt_default}}">
<div class="tabs"><nav aria-label="Report sections">
  <a href="#report" data-tab="report">Report</a>
{{accel_link}}  <a href="#trace" data-tab="trace">Trace</a>
  <a href="#profile" data-tab="profile">Profile</a>
  <a href="#simulation" data-tab="simulation">Simulation</a>
</nav></div>
<main class="panel" id="panel-report">
  <header class="report-head">
    <div><h1>MGPUSim NVIDIA vs H100 hardware</h1>
    <p class="muted">Generated {{generated}} from {{sources}}</p></div>
{{switches}}  </header>
  {{report}}
</main>
{{accel_panel}}<main class="panel" id="panel-trace" hidden>
<p class="headline"><b>{{n_traced}}</b> configurations collected as traces</p>
{{trace_main}}
</main>
<main class="panel" id="panel-profile" hidden>
<header><h1>Hardware ground truth</h1><p class="muted">Ground truth selected on the Report tab:
<span class="gt-desc">{{gt_desc}}</span></p></header>
{{profile}}
</main>
<main class="panel" id="panel-simulation" hidden>
<header><h1>Simulation runs</h1></header>
{{simulation}}
</main>
<script>
{{trace_script}}
</script>
<script>
(function () {
  var GTS = {{gt_list}};
  var READY = false;
  // tabs on the URL hash
  var tabs = {{tab_names}};
  function show(name) {
    var t = typeof name === 'string' ? name : (location.hash || '#report').slice(1);
    if (tabs.indexOf(t) < 0) t = 'report';
    tabs.forEach(function (n) {
      document.getElementById('panel-' + n).hidden = n !== t;
      document.querySelector('.tabs a[data-tab="' + n + '"]').setAttribute('aria-current', n === t ? 'page' : 'false');
    });
    if (READY) drawAccel();
  }
  // switch on click too: the hash may not change where the page is shown (e.g. a file preview)
  document.querySelectorAll('.tabs a').forEach(function (a) {
    a.addEventListener('click', function (ev) {
      ev.preventDefault();
      show(a.dataset.tab);
      try { history.replaceState(null, '', '#' + a.dataset.tab); } catch (err) {}
      window.scrollTo(0, 0);
    });
  });
  window.addEventListener('hashchange', show); show();

  // sortable tables and tier filters (profile / simulation tabs)
  document.querySelectorAll('table.sortable').forEach(function (t) {
    var tbody = t.tBodies[0], heads = t.querySelectorAll('th button');
    heads.forEach(function (b) {
      b.addEventListener('click', function () {
        var col = +b.dataset.col, isNum = !!b.dataset.num;
        var dir = b.getAttribute('aria-sort') === 'ascending' ? 'descending' : 'ascending';
        heads.forEach(function (h) { h.setAttribute('aria-sort', 'none'); });
        b.setAttribute('aria-sort', dir);
        var rows = Array.prototype.slice.call(tbody.rows);
        rows.sort(function (x, y) {
          var a = x.cells[col], c = y.cells[col], r;
          if (isNum) r = parseFloat(a.dataset.v !== undefined ? a.dataset.v : a.textContent) -
                         parseFloat(c.dataset.v !== undefined ? c.dataset.v : c.textContent);
          else r = a.textContent.localeCompare(c.textContent);
          return dir === 'ascending' ? r : -r;
        });
        rows.forEach(function (r) { tbody.appendChild(r); });
      });
    });
  });
  document.querySelectorAll('.tierbar').forEach(function (bar) {
    var t = document.getElementById(bar.dataset.table), bs = bar.querySelectorAll('button');
    bs.forEach(function (b) {
      b.addEventListener('click', function () {
        bs.forEach(function (o) { o.setAttribute('aria-pressed', o === b ? 'true' : 'false'); });
        Array.prototype.forEach.call(t.tBodies[0].rows, function (r) {
          r.hidden = !!b.dataset.tier && r.dataset.tier !== b.dataset.tier;
        });
      });
    });
  });
  GTS.forEach(function (g) {
    var ex = document.getElementById(g + '-suite-expand');
    if (ex) ex.addEventListener('click', function () {
      var open = ex.getAttribute('aria-expanded') !== 'true';
      ex.setAttribute('aria-expanded', open ? 'true' : 'false');
      document.querySelectorAll('#' + g + '-suite-table tr[data-extra]').forEach(function (r) { r.hidden = !open; });
      ex.querySelector('.label').textContent = open ? 'Show first ' + ex.dataset.shown + ' rows'
                                                    : 'Show all ' + ex.dataset.total + ' rows';
    });
  });
  document.querySelectorAll('button.jump, button.link').forEach(function (b) {
    b.addEventListener('click', function () {
      document.getElementById(b.dataset.target).scrollIntoView({behavior: 'smooth', block: 'start'});
    });
  });

  // charts: one data set per ground truth; GT is the one shown, element ids carry it as a prefix
  var DATA = {{data}}, GT = GTS[0], B = DATA[GT] || [];
  function $id(s) { return document.getElementById(GT + '-' + s); }
  var NS = 'http://www.w3.org/2000/svg';
  function el(n, a, txt) {
    var x = document.createElementNS(NS, n);
    for (var k in a) x.setAttribute(k, a[k]);
    if (txt !== undefined) x.textContent = txt;
    return x;
  }
  function fmtC(v) {
    if (v >= 1e9) return +(v / 1e9).toPrecision(3) + 'G';
    if (v >= 1e6) return +(v / 1e6).toPrecision(3) + 'M';
    if (v >= 1e3) return +(v / 1e3).toPrecision(3) + 'k';
    return String(Math.round(v));
  }
  function fmtP(x) {
    var v = x * 100, a = Math.abs(v);
    return (v >= 0 ? '+' : '−') + a.toLocaleString('en-US', {minimumFractionDigits: 2, maximumFractionDigits: 2}) + '%';
  }
  // per-chart axis scale ('log' or 'lin'); display only, the metrics never change
  var SCALE = {};
  function isLin(id) { return SCALE[id] === 'lin'; }
  function scaleSwitch(id, redraw) {
    var w = document.createElement('span');
    w.className = 'scalesw';
    w.innerHTML = '<span>Axis scale</span><span class="seg" role="group" aria-label="Axis scale">' +
      '<button type="button" data-s="log" title="Logarithmic axes">Log</button>' +
      '<button type="button" data-s="lin" title="Linear axes">Linear</button></span>';
    w.querySelectorAll('button').forEach(function (b) {
      b.setAttribute('aria-pressed', (b.dataset.s === 'lin') === isLin(id) ? 'true' : 'false');
      b.addEventListener('click', function () {
        if ((b.dataset.s === 'lin') === isLin(id)) return;
        SCALE[id] = b.dataset.s;
        w.querySelectorAll('button').forEach(function (o) {
          o.setAttribute('aria-pressed', o === b ? 'true' : 'false');
        });
        redraw();
        var f = document.querySelector('[data-scale-for="' + id + '"] button[data-s="' + b.dataset.s + '"]');
        if (f) f.focus();
      });
    });
    w.setAttribute('data-scale-for', id);
    return w;
  }
  function linTicks(lo, hi, n) {      // round tick values covering [lo, hi]
    if (!(hi > lo)) hi = lo + 1;
    var raw = (hi - lo) / (n || 5), mag = Math.pow(10, Math.floor(Math.log10(raw)));
    var step = [1, 2, 2.5, 5, 10].map(function (m) { return m * mag; }).filter(function (v) { return v >= raw; })[0];
    var out = [];
    for (var v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toPrecision(12));
    return {ticks: out, lo: Math.min(lo, out[0]), hi: Math.max(hi, out[out.length - 1])};
  }
  function fmtS(v) { return v < 0 ? '−' + fmtC(-v) : fmtC(v); }
  function fmtN(v) { return (v < 0 ? '−' : '') + Math.round(Math.abs(v)).toLocaleString('en-US'); }
  // one floating tooltip for every chart point: a small legend with the values of that configuration
  var TIP = null;
  function tipBox() {
    if (!TIP) { TIP = document.createElement('div'); TIP.className = 'ptip'; TIP.hidden = true; document.body.appendChild(TIP); }
    return TIP;
  }
  function placeTip(x, y) {
    var t = tipBox(), w = t.offsetWidth, h = t.offsetHeight, vw = window.innerWidth, vh = window.innerHeight;
    var left = x + 14, top = y + 14;
    if (left + w > vw - 8) left = x - w - 14;
    if (top + h > vh - 8) top = y - h - 14;
    t.style.left = Math.max(8, left) + 'px'; t.style.top = Math.max(8, top) + 'px';
  }
  // the suite table is long: a cell names its column and its row next to the pointer
  (function () {
    var esc = function (v) { return String(v).replace(/&/g, '&amp;').replace(/</g, '&lt;'); };
    var cellOf = function (ev) {
      return ev.target.closest ? ev.target.closest('table[id$="suite-table"] tbody td') : null;
    };
    document.addEventListener('mouseover', function (ev) {
      var td = cellOf(ev);
      if (!td) return;
      var th = td.closest('table').tHead.rows[0].cells[td.cellIndex], tr = td.parentNode;
      if (!th || !td.textContent.trim()) { tipBox().hidden = true; return; }
      var name = tr.querySelector('button.link'), full = th.getAttribute('data-full');
      // the count behind a value is a native title: show it here instead of in a second bubble
      Array.prototype.forEach.call(td.querySelectorAll('[title]'), function (x) {
        x.setAttribute('data-note', x.title); x.removeAttribute('title');
      });
      var note = td.querySelector((MODE === 'anc' ? '.ma' : '.mr') + ' [data-note]');
      tipBox().innerHTML = '<div class="ptip-h">' + esc(th.getAttribute('data-col') || th.textContent.trim()) + '</div>' +
        (full ? '<div class="ptip-f">' + esc(full) + '</div>' : '') +
        (full && name ? '<div class="ptip-f">' + esc(name.textContent) + '</div>' : '') +
        (note ? '<div class="ptip-f">' + esc(note.getAttribute('data-note')) + '</div>' : '');
      tipBox().hidden = false; placeTip(ev.clientX, ev.clientY);
    });
    document.addEventListener('mousemove', function (ev) {
      if (cellOf(ev) && !tipBox().hidden) placeTip(ev.clientX, ev.clientY);
    });
    document.addEventListener('mouseout', function (ev) {
      var td = cellOf(ev);
      if (td && !td.contains(ev.relatedTarget)) tipBox().hidden = true;
    });
  })();
  function bindTip(svg, rowsOf) {
    var esc = function (v) { return String(v).replace(/&/g, '&amp;').replace(/</g, '&lt;'); };
    var open = function (c, x, y) {
      var d = rowsOf(+c.getAttribute('data-k')), t = tipBox();
      t.innerHTML = '<div class="ptip-h">' + esc(d.head) + '</div>' + d.rows.map(function (r) {
        return '<div class="ptip-r"><i' + (r[1] ? ' class="' + r[1] + '"' : ' style="background:' + r[0] + '"') +
          '></i><span>' + esc(r[2]) + '</span><b>' + esc(r[3]) + '</b></div>';
      }).join('') + d.foot.map(function (f) { return '<div class="ptip-f">' + esc(f) + '</div>'; }).join('');
      t.hidden = false; placeTip(x, y);
    };
    var close = function () { tipBox().hidden = true; };
    svg.addEventListener('mouseover', function (ev) { var c = ev.target.closest('circle[data-k]'); if (c) open(c, ev.clientX, ev.clientY); });
    svg.addEventListener('mousemove', function (ev) { if (ev.target.closest('circle[data-k]')) placeTip(ev.clientX, ev.clientY); });
    svg.addEventListener('mouseout', function (ev) { if (ev.target.closest('circle[data-k]')) close(); });
    svg.addEventListener('focusin', function (ev) {
      var c = ev.target.closest('circle[data-k]'); if (!c) return;
      var r = c.getBoundingClientRect(); open(c, r.right, r.bottom);
    });
    svg.addEventListener('focusout', close);
  }
  var MODE = 'anc';
  function draw(i) {
    var b = B[i], sel = $id('combo-' + i);
    var c = b.combos[sel ? +sel.value : 0], P = c.p, anc = MODE === 'anc', M = c[MODE];
    var off = anc ? P[0][3] - P[0][2] : 0;
    var S = P.map(function (p) { return p[2] + off; });       // simulation shown (anchored or raw)
    var W = 560, H = 250, L = 56, R = 14, T = 12, Bm = 40;
    var xs = P.map(function (p) { return p[0]; });
    var lin = isLin(GT + '-chart-' + i);
    var ys = []; P.forEach(function (p, k) { ys.push(p[3]); if (S[k] > 0 || lin) ys.push(S[k]); if (anc) ys.push(p[2]); });
    var ylo = Math.min.apply(null, ys), yhi = Math.max.apply(null, ys);
    var lgy = !lin && ylo > 0, yt = null;
    if (!lgy) { yt = linTicks(Math.min(0, ylo), yhi, 5); ylo = yt.lo; yhi = yt.hi; }
    var y0 = lgy ? Math.floor(Math.log10(ylo)) : 0, y1 = lgy ? Math.ceil(Math.log10(yhi)) : yhi;
    if (lgy && y1 === y0) y1 = y0 + 1;
    var fy = function (v) {
      var t = lgy ? (Math.log10(v) - y0) / (y1 - y0) : (v - ylo) / (yhi - ylo);
      return T + (H - T - Bm) * (1 - t);
    };
    var xlo = Math.min.apply(null, xs), xhi = Math.max.apply(null, xs), lgx = b.logx && !lin;
    var fx = function (v) {
      if (xhi === xlo) return (L + W - R) / 2;
      var t = lgx ? (Math.log(v) - Math.log(xlo)) / (Math.log(xhi) - Math.log(xlo)) : (v - xlo) / (xhi - xlo);
      return L + 10 + (W - R - L - 20) * t;
    };
    var svg = el('svg', {viewBox: '0 0 ' + W + ' ' + H, role: 'img',
                         'aria-label': 'simulated and hardware cycles by ' + b.sp});
    if (lgy) {
      // decades, plus 2x and 5x when the range spans at most two decades
      var mults = (y1 - y0) <= 2 ? [1, 2, 5] : [1];
      for (var d = y0; d <= y1; d++) {
        mults.forEach(function (m) {
          var v = m * Math.pow(10, d);
          if (v > Math.pow(10, y1)) return;
          var yy = fy(v);
          svg.appendChild(el('line', {x1: L, x2: W - R, y1: yy, y2: yy, 'class': 'grid'}));
          svg.appendChild(el('text', {x: L - 6, y: yy + 4, 'class': 'ax', 'text-anchor': 'end'}, fmtC(v)));
        });
      }
    } else {
      yt.ticks.forEach(function (v) {
        var yy = fy(v);
        svg.appendChild(el('line', {x1: L, x2: W - R, y1: yy, y2: yy, 'class': 'grid'}));
        svg.appendChild(el('text', {x: L - 6, y: yy + 4, 'class': 'ax', 'text-anchor': 'end'}, fmtS(v)));
      });
    }
    // x labels at data points, dropping any that would collide (the last always stays)
    var keep = [], lastX = -1e9;
    P.forEach(function (p, k) {
      var x = fx(p[0]), w = 7 * String(p[1]).length + 10;
      if (x - lastX >= w) { keep.push(k); lastX = x; }
    });
    var lastK = P.length - 1;
    if (keep[keep.length - 1] !== lastK) {
      while (keep.length && fx(P[lastK][0]) - fx(P[keep[keep.length - 1]][0]) < 7 * String(P[lastK][1]).length + 10) keep.pop();
      keep.push(lastK);
    }
    keep.forEach(function (k) {
      svg.appendChild(el('text', {x: fx(P[k][0]), y: H - Bm + 16, 'class': 'ax', 'text-anchor': 'middle'}, P[k][1]));
    });
    svg.appendChild(el('text', {x: (L + W - R) / 2, y: H - 6, 'class': 'ax', 'text-anchor': 'middle'}, b.sp));
    svg.appendChild(el('text', {x: 12, y: (T + H - Bm) / 2, 'class': 'ax', 'text-anchor': 'middle',
                                transform: 'rotate(-90 12 ' + (T + H - Bm) / 2 + ')'}, 'cycles'));
    var drawable = function (v) { return lgy ? v > 0 : isFinite(v); };
    function line(vals, cls) {          // breaks where a value cannot be drawn (<= 0 on a log axis)
      var d = '', pen = false;
      vals.forEach(function (v, k) {
        if (!drawable(v)) { pen = false; return; }
        d += (pen ? 'L' : 'M') + fx(P[k][0]).toFixed(1) + ' ' + fy(v).toFixed(1) + ' ';
        pen = true;
      });
      if (d) svg.appendChild(el('path', {d: d, 'class': cls}));
    }
    if (anc) line(P.map(function (p) { return p[2]; }), 'lraw');
    line(P.map(function (p) { return p[3]; }), 'lhw'); line(S, 'lsim');
    // every point of a configuration opens the same tooltip: all of its values, in legend order
    var tipRows = function (k) {
      var p = P[k], rows = [];
      rows.push(['var(--sim)', '', anc ? 'simulation (anchored)' : 'simulation',
                 S[k] > 0 || lin ? fmtN(S[k]) + ' cycles' : '≤ 0']);
      rows.push(['var(--hw)', '', 'hardware', fmtN(p[3]) + ' cycles']);
      if (anc) rows.push(['', 'dash', 'raw simulation', fmtN(p[2]) + ' cycles']);
      var foot = [p[5].toPrecision(4) + ' ms on hardware (median of ' + p[6] + ')'];
      if (anc) foot.push('shift ' + (off >= 0 ? '+' : '−') + fmtN(Math.abs(off)) + ' cycles' + (k === 0 ? ' (anchor point)' : ''));
      if (S[k] > 0) foot.push('error ' + fmtP((S[k] - p[3]) / p[3]));
      return {head: b.sp + ' = ' + p[1], rows: rows, foot: foot};
    };
    P.forEach(function (p, k) {
      [[p[3], 'phw'], [S[k], 'psim']].forEach(function (q) {
        if (!drawable(q[0])) return;
        var g = el('circle', {cx: fx(p[0]), cy: fy(q[0]), r: 3.5, 'class': q[1], 'data-k': k});
        svg.appendChild(g);
      });
    });
    bindTip(svg, tipRows);
    var box = $id('chart-' + i);
    box.innerHTML = '';
    var lg = document.createElement('div');
    lg.className = 'legend2';
    lg.innerHTML = '<span><i style="background:var(--sim)"></i>' + (anc ? 'simulation (anchored)' : 'simulation') +
      '</span><span><i style="background:var(--hw)"></i>hardware</span>' +
      (anc ? '<span><i class="dash"></i>raw simulation</span>' : '');
    var top = document.createElement('div');
    top.className = 'chart-top';
    top.appendChild(lg); top.appendChild(scaleSwitch(GT + '-chart-' + i, function () { draw(i); }));
    box.appendChild(top); box.appendChild(svg);
    var fr = function (v) { return v === null ? '–' : (v < 0 ? '−' : '') + Math.abs(v).toFixed(4); };
    var fp = function (v, sg) { return v === null ? '–' : (sg ? fmtP(v) : fmtP(v).slice(1)); };
    $id('cerr-' + i).textContent = 'This combination: MeanSE ' + fp(M.msym, 0) +
      ', MedSE ' + fp(M.medsym, 0) + ', MaxSE ' + fp(M.maxsym, 0) + ', ≤50% ' + fp(M.le50, 0) +
      ' (' + M.n_le50 + ' of ' + M.n_rel + '), MRE ' + fp(M.mean, 1) + ', MARE ' + fp(M.mae, 0) +
      ', PCC ' + fr(M.pcc) + ', MALGE ' + fr(M.malge) + ', ' + P.length +
      ' configuration' + (P.length > 1 ? 's' : '') +
      (anc ? ' (error metrics on ' + M.n_rel + (M.dropped ? '; ' + M.dropped + ' dropped' : '') + ')' : '');
    var warn = $id('warn-' + i);
    if (c.note) {
      var allExcl = c.note.excl === c.note.n;
      warn.hidden = false;
      warn.classList.toggle('ok', allExcl);
      $id('tip-' + i).textContent = 'This benchmark trace contains ' + c.note.kp +
        ' (profiled) + ' + c.note.ku + ' (unprofiled) kernels, while the truth contains only ' + c.note.kp +
        ' profiled kernels' + (c.note.names.length ? ' (unprofiled: ' + c.note.names.join(', ') + ')' : '') +
        (c.note.n < c.note.of ? '; ' + c.note.n + ' of ' + c.note.of + ' configurations' : '') + '. ' +
        (allExcl ? 'Their launches are excluded from the simulated cycles in every configuration, ' +
            'so the comparison covers exactly the profiled kernels and nothing is missing or double-counted.'
          : c.note.excl === c.note.n ? 'Their launches are excluded from the simulated cycles.'
          : c.note.excl ? 'Their launches are excluded from the simulated cycles in ' + c.note.excl + ' of ' +
            c.note.n + ' configurations; the rest have no per-launch times and still include them.'
          : 'The simulated cycles still include them (no per-launch times from the simulator).');
    } else { warn.hidden = true; }
  }
  // overview charts over all configurations
  var GDATA = {{gdata}}, G = GDATA[GT] || {};
  var SYM_EDGES = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10];
  function fmtPc(e) { var v = e * 100; return (v < 10 ? +v.toFixed(1) : Math.round(v)).toLocaleString('en-US') + '%'; }
  function fmtR(r) { return (r >= 1 ? +r.toPrecision(3) + '× slower' : +(1 / r).toPrecision(3) + '× faster'); }
  function cls(r) { return r > 1 ? 'over' : (r < 1 ? 'under' : 'same'); }
  function put(id, svg) { var box = $id(id); if (box) { box.innerHTML = ''; box.appendChild(svg); } }
  function svgBox(W, H, label) { return el('svg', {viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': label}); }
  function labels(svg, items, minGap, horiz) {   // items: [pos, text, attrs]; drops labels that would collide
    var kept = [];
    items.sort(function (a, b) { return a[3] - b[3]; });       // priority: lower first
    items.forEach(function (it) {
      if (kept.some(function (k) { return Math.abs(k - it[0]) < minGap; })) return;
      kept.push(it[0]); svg.appendChild(el('text', it[2], it[1]));
    });
  }
  // hardware time bands: fixed edges in µs, so that every band has enough configurations
  var BANDS = [[0, 3, '< 3 µs'], [3, 10, '3–10 µs'], [10, 30, '10–30 µs'], [30, 100, '30–100 µs'],
               [100, 1000, '100 µs–1 ms'], [1000, Infinity, '≥ 1 ms']];
  function bandOf(p) {
    var us = p[2] / G.freq, k = 0;
    while (us >= BANDS[k][1]) k++;
    return k;
  }
  function byBand(P) {        // per band: [point, weight]; each benchmark of a band weighs the same
    return BANDS.map(function (b, k) {
      var q = P.filter(function (p) { return bandOf(p) === k; }), n = {};
      q.forEach(function (p) { n[p[6]] = (n[p[6]] || 0) + 1; });
      return q.map(function (p) { return [p, 1 / n[p[6]]]; });
    });
  }
  var PIN = -1;               // band kept by a click
  function showBand(k) {
    document.querySelectorAll('.gcharts').forEach(function (c) { c.classList.toggle('hl', k >= 0); });
    document.querySelectorAll('.gcharts [data-band]').forEach(function (x) {
      x.classList.toggle('on', +x.getAttribute('data-band') === k);
    });
    document.querySelectorAll('.glegend button').forEach(function (b) {
      b.setAttribute('aria-pressed', +b.dataset.k === PIN ? 'true' : 'false');
    });
  }
  function bandLegend(id, groups) {
    var box = $id(id);
    if (!box) return;
    box.innerHTML = '';
    BANDS.forEach(function (b, k) {
      var t = document.createElement('button');
      t.type = 'button'; t.dataset.k = k; t.disabled = !groups[k].length;
      t.innerHTML = '<i style="background:var(--b' + k + ')"></i>' + b[2].replace('<', '&lt;');
      t.title = groups[k].length + ' configurations';
      t.addEventListener('mouseenter', function () { showBand(k); });
      t.addEventListener('mouseleave', function () { showBand(PIN); });
      t.addEventListener('click', function () { PIN = PIN === k ? -1 : k; showBand(PIN); });
      box.appendChild(t);
    });
  }
  function quantile(vw, q) {   // weighted nearest rank, as in the metrics; vw = [value, weight] sorted
    var tw = vw.reduce(function (t, x) { return t + x[1]; }, 0), c = 0;
    for (var i = 0; i < vw.length; i++) { c += vw[i][1]; if (c >= q * tw * (1 - 1e-9)) return vw[i][0]; }
    return vw[vw.length - 1][0];
  }
  function boxStats(vw) {
    vw = vw.slice().sort(function (a, b) { return a[0] - b[0]; });
    var tw = 0, sum = 0;
    vw.forEach(function (x) { tw += x[1]; sum += x[0] * x[1]; });
    var s = {n: vw.length, q1: quantile(vw, 0.25), med: quantile(vw, 0.5), q3: quantile(vw, 0.75), mean: sum / tw,
             max: vw[vw.length - 1][0]};
    var r = 1.5 * (s.q3 - s.q1), ins = vw.filter(function (x) { return x[0] >= s.q1 - r && x[0] <= s.q3 + r; });
    s.lo = ins[0][0]; s.hi = ins[ins.length - 1][0];
    s.out = vw.filter(function (x) { return x[0] < s.lo || x[0] > s.hi; }).map(function (x) { return x[0]; });
    return s;
  }
  function fmtPcAx(e) { return e * 100 >= 1e5 ? fmtC(e * 100) + '%' : fmtPc(e); }
  var ERR_LO = 0.001;          // the error axes start at 0.1%; smaller errors are drawn on the axis
  function errAxis(max, T, H) {       // log axis from 0.1% to the decade above max
    var lo = Math.log10(ERR_LO), hi = Math.max(0, Math.ceil(Math.log10(Math.max(max, ERR_LO)) - 1e-9)), ticks = [];
    for (var d = lo; d <= hi + 1e-9; d++) ticks.push(Math.pow(10, d));
    return {ticks: ticks, y: function (v) { return T + H * (1 - (Math.log10(Math.max(v, ERR_LO)) - lo) / (hi - lo)); }};
  }
  function drawBox(g, s, cx, w, fy) {
    g.appendChild(el('line', {x1: cx, x2: cx, y1: fy(s.lo), y2: fy(s.q1), 'class': 'wh'}));
    g.appendChild(el('line', {x1: cx, x2: cx, y1: fy(s.q3), y2: fy(s.hi), 'class': 'wh'}));
    [s.lo, s.hi].forEach(function (v) {
      g.appendChild(el('line', {x1: cx - w / 4, x2: cx + w / 4, y1: fy(v), y2: fy(v), 'class': 'wh'}));
    });
    var r = el('rect', {x: cx - w / 2, width: w, y: fy(s.q3), height: Math.max(1, fy(s.q1) - fy(s.q3)), rx: 2, 'class': 'box'});
    g.appendChild(r);
    g.appendChild(el('line', {x1: cx - w / 2, x2: cx + w / 2, y1: fy(s.med), y2: fy(s.med), 'class': 'med'}));
    return r;
  }
  function diamond(cx, cy, r) {
    return el('path', {d: 'M' + cx + ' ' + (cy - r) + 'l' + r + ' ' + r + 'l' + (-r) + ' ' + r + 'l' + (-r) + ' ' + (-r) + 'z', 'class': 'mean'});
  }
  function statTip(node, head, s) {
    node.addEventListener('mousemove', function (ev) {
      tipBox().innerHTML = '<div class="ptip-h"></div>' +
        [['mean (MeanSE)', fmtPc(s.mean)], ['median', fmtPc(s.med)], ['middle half', fmtPc(s.q1) + ' – ' + fmtPc(s.q3)],
         ['maximum', fmtPc(s.max)], ['configurations', s.n]].map(function (r) {
          return '<div class="ptip-r"><i></i><span>' + r[0] + '</span><b>' + r[1] + '</b></div>';
        }).join('');
      tipBox().firstChild.textContent = head;
      tipBox().hidden = false; placeTip(ev.clientX, ev.clientY);
    });
    node.addEventListener('mouseleave', function () { tipBox().hidden = true; });
  }
  // point charts: the point nearest to the pointer grows and opens a tooltip with its values
  function hoverPoints(svg, dots) {        // dots: {x, y, p, ranks}; x, y in viewBox units
    var hot = null, last = null;
    var off = function () { if (hot) hot.remove(); hot = last = null; tipBox().hidden = true; };
    var us = function (c) { var t = c / G.freq; return t >= 1000 ? +(t / 1000).toPrecision(3) + ' ms' : +t.toPrecision(3) + ' µs'; };
    var move = function (ev) {
      var m = svg.getScreenCTM();
      if (!m) return;
      var q = new DOMPoint(ev.clientX, ev.clientY).matrixTransform(m.inverse()), best = null, bd = 12 * 12;
      dots.forEach(function (d) {
        if (PIN >= 0 && bandOf(d.p) !== PIN) return;        // a kept time band: only its points
        var r = (d.x - q.x) * (d.x - q.x) + (d.y - q.y) * (d.y - q.y);
        if (r < bd) { bd = r; best = d; }
      });
      if (!best) { off(); return; }
      if (best !== last) {
        if (hot) hot.remove();
        hot = el('circle', {cx: best.x, cy: best.y, r: 5.5, 'class': 'hot ' + cls(best.p[0])});
        svg.appendChild(hot); last = best;
        var p = best.p, rank = function (k) { return best.ranks ? ' · rank ' + best.ranks[k].toLocaleString('en-US') : ''; };
        tipBox().innerHTML = '<div class="ptip-h"></div>' +
          [['var(--hw)', 'hardware', fmtN(p[2]) + ' cycles' + rank(0)],
           ['var(--sim)', MODE === 'anc' ? 'simulation (anchored)' : 'simulation', fmtN(p[3]) + ' cycles' + rank(1)]].map(function (r) {
            return '<div class="ptip-r"><i style="background:' + r[0] + '"></i><span>' + r[1] + '</span><b>' + r[2] + '</b></div>';
          }).join('') + '<div class="ptip-f">' + us(p[2]) + ' on hardware, ' + us(p[3]) + ' simulated</div>' +
          '<div class="ptip-f">' + (p[0] === 1 ? 'equal' : 'simulation ' + fmtR(p[0])) + ' · symmetric error ' + fmtPc(p[1]) + '</div>';
        tipBox().firstChild.textContent = G.names[p[6]] + ' · ' + p[4].split(' · ').slice(1).join(' · ');
      }
      tipBox().hidden = false; placeTip(ev.clientX, ev.clientY);
    };
    svg.addEventListener('mousemove', move);
    svg.addEventListener('click', move);                    // touch screens
    svg.addEventListener('mouseleave', off);
  }
  function drawScurve(P) {
    var W = 420, H = 290, L = 74, R = 8, T = 10, Bm = 36;
    var svg = svgBox(W, H, 'simulated / hardware time of every configuration, sorted');
    var pts = P.slice().sort(function (a, b) { return a[0] - b[0]; }), n = pts.length;
    if (!n) { put('g-scurve', svg); return; }
    var lr = pts.map(function (p) { return Math.log2(p[0]); });
    var ylo = Math.min(lr[0], -1), yhi = Math.max(lr[n - 1], 1), pad = (yhi - ylo) * 0.04;
    ylo -= pad; yhi += pad;
    var fy = function (v) { return T + (H - T - Bm) * (1 - (v - ylo) / (yhi - ylo)); };
    // x = the middle of each configuration's share of the weight (every benchmark weighs the same)
    var tw = 0, mid = pts.map(function (p) { var m = tw + p[5] / 2; tw += p[5]; return m; });
    var fx = function (k) { return L + 4 + (W - L - R - 8) * (k < 0 ? 0 : k >= n ? 1 : mid[k] / tw); };
    var items = [[fy(0), '1× (equal)', {x: L - 6, y: fy(0) + 4, 'class': 'ax', 'text-anchor': 'end'}, 0]];
    svg.appendChild(el('line', {x1: L, x2: W - R, y1: fy(0), y2: fy(0), 'class': 'eq'}));
    // 2x, 5x, 10x, then every decade, both ways
    [2, 5, 10, 100, 1000, 1e4, 1e5, 1e6].forEach(function (r) {
        [[Math.log2(r), r + '× slower'], [-Math.log2(r), r + '× faster']].forEach(function (g) {
          if (g[0] < ylo || g[0] > yhi) return;
          var yy = fy(g[0]);
          svg.appendChild(el('line', {x1: L, x2: W - R, y1: yy, y2: yy, 'class': 'grid'}));
          items.push([yy, g[1], {x: L - 6, y: yy + 4, 'class': 'ax', 'text-anchor': 'end'}, Math.abs(g[0])]);
        });
    });
    labels(svg, items, 12);
    var groups = byBand(P);
    groups.forEach(function (q, k) {
      if (!q.length) return;
      q.sort(function (a, b) { return a[0][0] - b[0][0]; });
      var t = q.reduce(function (x, y) { return x + y[1]; }, 0), c = 0, d = '';
      q.forEach(function (x) {
        var xx = L + 4 + (W - L - R - 8) * (c + x[1] / 2) / t;
        c += x[1]; d += (d ? 'L' : 'M') + xx.toFixed(1) + ' ' + fy(Math.log2(x[0][0])).toFixed(1);
      });
      svg.appendChild(el('path', {d: d, 'class': 'band', 'data-band': k, style: 'stroke:var(--b' + k + ')'}));
    });
    bandLegend('g-scurve-legend', groups);
    pts.forEach(function (p, k) {
      var c = el('circle', {cx: fx(k), cy: fy(lr[k]), r: 2.3, 'class': cls(p[0]), 'data-band': bandOf(p)});
      svg.appendChild(c);
    });
    hoverPoints(svg, pts.map(function (p, k) { return {x: fx(k), y: fy(lr[k]), p: p}; }));
    svg.appendChild(el('text', {x: fx(-1), y: H - Bm + 15, 'class': 'ax', 'text-anchor': 'start'}, '0'));
    svg.appendChild(el('text', {x: fx(n), y: H - Bm + 15, 'class': 'ax', 'text-anchor': 'end'}, '1'));
    svg.appendChild(el('text', {x: (L + W - R) / 2, y: H - 5, 'class': 'ax', 'text-anchor': 'middle'},
                       'share of benchmarks, sorted (faster → slower)'));
    put('g-scurve', svg);
  }
  function drawCDF(P) {
    var W = 420, H = 290, L = 40, R = 24, T = 10, Bm = 36;
    var svg = svgBox(W, H, 'cumulative distribution of the symmetric error');
    var vw = P.map(function (p) { return [p[1], p[5]]; }).sort(function (a, b) { return a[0] - b[0]; });
    var v = vw.map(function (q) { return q[0]; }), n = v.length;
    var tw = vw.reduce(function (t, q) { return t + q[1]; }, 0), cw = 0;
    if (!n) { put('g-cdf', svg); return; }
    var pos = v.filter(function (x) { return x > 0; });
    var lo = Math.pow(10, Math.floor(Math.log10(Math.min(pos.length ? pos[0] : 0.01, 0.05))));
    var hi = Math.pow(10, Math.ceil(Math.log10(Math.max(v[n - 1], 1))));
    var fx = function (e) { return L + (W - L - R) * (Math.log10(Math.max(e, lo)) - Math.log10(lo)) / (Math.log10(hi) - Math.log10(lo)); };
    var fy = function (f) { return T + (H - T - Bm) * (1 - f); };
    [0, 0.25, 0.5, 0.75, 1].forEach(function (f) {
      svg.appendChild(el('line', {x1: L, x2: W - R, y1: fy(f), y2: fy(f), 'class': 'grid'}));
      svg.appendChild(el('text', {x: L - 6, y: fy(f) + 4, 'class': 'ax', 'text-anchor': 'end'}, String(f)));
    });
    var marks = SYM_EDGES.slice();
    for (var d = 100; d <= hi; d *= 10) marks.push(d);      // 10000% ... beyond the last edge
    var items = [];
    marks.forEach(function (e, k) {
      if (e < lo || e > hi) return;
      svg.appendChild(el('line', {x1: fx(e), x2: fx(e), y1: T, y2: H - Bm, 'class': 'grid' + (e === 0.5 ? '' : ' faint')}));
      items.push([fx(e), fmtPc(e), {x: fx(e), y: H - Bm + 15, 'class': 'ax', 'text-anchor': 'middle'},
                  [0.5, 1, 10].indexOf(e) >= 0 ? 0 : 1 + k]);
    });
    labels(svg, items, 30);
    var d = 'M' + fx(lo).toFixed(1) + ' ' + fy(0).toFixed(1);
    vw.forEach(function (q) { cw += q[1]; d += ' H' + fx(q[0]).toFixed(1) + ' V' + fy(cw / tw).toFixed(1); });
    d += ' H' + fx(hi).toFixed(1);
    var groups = byBand(P);
    groups.forEach(function (q, k) {
      if (!q.length) return;
      q.sort(function (a, b) { return a[0][1] - b[0][1]; });
      var t = q.reduce(function (x, y) { return x + y[1]; }, 0), c = 0, bd = 'M' + fx(lo).toFixed(1) + ' ' + fy(0).toFixed(1);
      q.forEach(function (x) { c += x[1]; bd += ' H' + fx(x[0][1]).toFixed(1) + ' V' + fy(c / t).toFixed(1); });
      svg.appendChild(el('path', {d: bd + ' H' + fx(hi).toFixed(1), 'class': 'band', 'data-band': k, style: 'stroke:var(--b' + k + ')'}));
    });
    bandLegend('g-cdf-legend', groups);
    svg.appendChild(el('path', {d: d, 'class': 'lcdf'}));
    svg.appendChild(el('text', {x: (L + W - R) / 2, y: H - 5, 'class': 'ax', 'text-anchor': 'middle'},
                       'symmetric error (log scale)'));
    svg.appendChild(el('text', {x: 10, y: (T + H - Bm) / 2, 'class': 'ax', 'text-anchor': 'middle',
                                transform: 'rotate(-90 10 ' + (T + H - Bm) / 2 + ')'}, 'share of benchmarks'));
    put('g-cdf', svg);
  }
  function drawScatter(P) {
    var W = 420, H = 290, L = 52, R = 12, T = 10, Bm = 36;
    var svg = svgBox(W, H, 'hardware against simulated cycles, one dot per configuration');
    if (!P.length) { put('g-scatter', svg); return; }
    var all = []; P.forEach(function (p) { all.push(p[2], p[3]); });
    var a = Math.floor(Math.log10(Math.min.apply(null, all))), b = Math.ceil(Math.log10(Math.max.apply(null, all)));
    if (b === a) b = a + 1;
    var fx = function (x) { return L + (W - L - R) * (Math.log10(x) - a) / (b - a); };
    var fy = function (y) { return T + (H - T - Bm) * (1 - (Math.log10(y) - a) / (b - a)); };
    var step = Math.max(1, Math.ceil((b - a) / 6));
    for (var d = a; d <= b; d += step) {
      var v = Math.pow(10, d);
      svg.appendChild(el('line', {x1: fx(v), x2: fx(v), y1: T, y2: H - Bm, 'class': 'grid'}));
      svg.appendChild(el('line', {x1: L, x2: W - R, y1: fy(v), y2: fy(v), 'class': 'grid'}));
      svg.appendChild(el('text', {x: fx(v), y: H - Bm + 15, 'class': 'ax', 'text-anchor': 'middle'}, fmtC(v)));
      svg.appendChild(el('text', {x: L - 6, y: fy(v) + 4, 'class': 'ax', 'text-anchor': 'end'}, fmtC(v)));
    }
    // symmetric error <= 100%, 200%, 300% = within a factor of 2, 3, 4: parallel bands on log axes
    var cid = GT + '-g-scatter-clip', clip = el('clipPath', {id: cid}), tw = 0, leg = $id('g-scatter-legend');
    clip.appendChild(el('rect', {x: L, y: T, width: W - L - R, height: H - T - Bm})); svg.appendChild(clip);
    P.forEach(function (p) { tw += p[5]; });
    if (leg) leg.innerHTML = '';
    [4, 3, 2].forEach(function (f) {
      var x0 = Math.pow(10, a), x1 = Math.pow(10, b);
      svg.appendChild(el('path', {'class': 'shade', 'clip-path': 'url(#' + cid + ')',
        d: 'M' + fx(x0) + ' ' + fy(x0 * f) + 'L' + fx(x1) + ' ' + fy(x1 * f) + 'L' + fx(x1) + ' ' + fy(x1 / f) + 'L' + fx(x0) + ' ' + fy(x0 / f) + 'z'}));
      var c = 0, w = 0;
      P.forEach(function (p) { if (p[1] <= f - 1 + 1e-12) { c++; w += p[5]; } });
      if (leg) {
        var li = document.createElement('span'); li.className = 'li';
        li.innerHTML = '<i class="sq" style="background:rgba(var(--shade),' + [0.25, 0.17, 0.09][f - 2] + ')"></i>≤' + (f - 1) * 100 +
          '% error: ' + c.toLocaleString('en-US') + ' (' + (100 * w / tw).toFixed(1) + '%)';
        li.title = 'within a factor of ' + f + '; share with every benchmark weighted equally';
        leg.insertBefore(li, leg.firstChild);
      }
    });
    svg.appendChild(el('line', {x1: fx(Math.pow(10, a)), y1: fy(Math.pow(10, a)), x2: fx(Math.pow(10, b)),
                                y2: fy(Math.pow(10, b)), 'class': 'eq'}));
    P.forEach(function (p) {
      var c = el('circle', {cx: fx(p[2]), cy: fy(p[3]), r: 2.4, 'class': cls(p[0]), 'fill-opacity': 0.75, 'data-band': bandOf(p)});
      svg.appendChild(c);
    });
    hoverPoints(svg, P.map(function (p) { return {x: fx(p[2]), y: fy(p[3]), p: p}; }));
    svg.appendChild(el('text', {x: (L + W - R) / 2, y: H - 5, 'class': 'ax', 'text-anchor': 'middle'}, 'hardware cycles'));
    svg.appendChild(el('text', {x: 10, y: (T + H - Bm) / 2, 'class': 'ax', 'text-anchor': 'middle',
                                transform: 'rotate(-90 10 ' + (T + H - Bm) / 2 + ')'}, 'simulated cycles'));
    put('g-scatter', svg);
  }
  function ranks(v) {          // 1 = smallest; equal values share their average rank
    var o = v.map(function (x, i) { return i; }).sort(function (a, b) { return v[a] - v[b]; }), r = [];
    for (var i = 0; i < o.length;) {
      var j = i;
      while (j < o.length && v[o[j]] === v[o[i]]) j++;
      for (var k = i; k < j; k++) r[o[k]] = (i + 1 + j) / 2;
      i = j;
    }
    return r;
  }
  function drawRank(P) {
    var W = 640, H = 330, L = 52, R = 14, T = 10, Bm = 36, n = P.length;
    var svg = svgBox(W, H, 'rank of every configuration by hardware and by simulated cycles');
    if (!n) { put('g-rank', svg); return; }
    var rh = ranks(P.map(function (p) { return p[2]; })), rs = ranks(P.map(function (p) { return p[3]; }));
    var span = Math.max(1, n - 1);
    var fx = function (x) { return L + (W - L - R) * (x - 1) / span; };
    var fy = function (y) { return T + (H - T - Bm) * (1 - (y - 1) / span); };
    var tk = [1].concat(linTicks(0, n, 4).ticks.filter(function (v) { return v > 0 && v < n * 0.93 && v % 1 === 0; }), n > 1 ? [n] : []);
    tk.forEach(function (v) {
      svg.appendChild(el('line', {x1: fx(v), x2: fx(v), y1: T, y2: H - Bm, 'class': 'grid'}));
      svg.appendChild(el('line', {x1: L, x2: W - R, y1: fy(v), y2: fy(v), 'class': 'grid'}));
      svg.appendChild(el('text', {x: fx(v), y: H - Bm + 15, 'class': 'ax', 'text-anchor': 'middle'}, v.toLocaleString('en-US')));
      svg.appendChild(el('text', {x: L - 6, y: fy(v) + 4, 'class': 'ax', 'text-anchor': 'end'}, v.toLocaleString('en-US')));
    });
    svg.appendChild(el('line', {x1: fx(1), y1: fy(1), x2: fx(n), y2: fy(n), 'class': 'eq'}));
    P.forEach(function (p, i) {
      var c = el('circle', {cx: fx(rh[i]), cy: fy(rs[i]), r: 2.4, 'class': 'rk', 'data-band': bandOf(p)});
      svg.appendChild(c);
    });
    hoverPoints(svg, P.map(function (p, i) { return {x: fx(rh[i]), y: fy(rs[i]), p: p, ranks: [rh[i], rs[i]]}; }));
    svg.appendChild(el('text', {x: (L + W - R) / 2, y: H - 5, 'class': 'ax', 'text-anchor': 'middle'}, 'hardware rank'));
    svg.appendChild(el('text', {x: 10, y: (T + H - Bm) / 2, 'class': 'ax', 'text-anchor': 'middle',
                                transform: 'rotate(-90 10 ' + (T + H - Bm) / 2 + ')'}, 'simulated rank'));
    put('g-rank', svg);
  }
  function drawTimeBox(P) {
    var W = 640, H = 330, L = 58, R = 8, T = 10, Bm = 48;
    var svg = svgBox(W, H, 'symmetric error by hardware time'), groups = byBand(P);
    if (!P.length) { put('g-timebox', svg); return; }
    var ax = errAxis(Math.max.apply(null, P.map(function (p) { return p[1]; })), T, H - T - Bm);
    ax.ticks.forEach(function (v) {
      svg.appendChild(el('line', {x1: L, x2: W - R, y1: ax.y(v), y2: ax.y(v), 'class': 'grid'}));
      svg.appendChild(el('text', {x: L - 6, y: ax.y(v) + 4, 'class': 'ax', 'text-anchor': 'end'}, fmtPcAx(v)));
    });
    var cw = (W - L - R) / BANDS.length;
    groups.forEach(function (q, k) {
      var cx = L + cw * (k + 0.5), g = el('g', {'data-band': k});
      svg.appendChild(el('text', {x: cx, y: H - Bm + 15, 'class': 'ax', 'text-anchor': 'middle'}, BANDS[k][2]));
      svg.appendChild(el('text', {x: cx, y: H - Bm + 28, 'class': 'ax', 'text-anchor': 'middle'}, 'n = ' + q.length));
      if (!q.length) return;
      var s = boxStats(q.map(function (x) { return [x[0][1], x[1]]; }));
      drawBox(g, s, cx, 40, ax.y).setAttribute('style', 'fill:var(--b' + k + ');fill-opacity:.35;stroke:var(--b' + k + ')');
      s.out.forEach(function (v) { g.appendChild(el('circle', {cx: cx, cy: ax.y(v), r: 2.4, 'class': 'out'})); });
      g.appendChild(diamond(cx, ax.y(s.mean), 5));
      g.appendChild(el('rect', {x: cx - cw / 2, width: cw, y: T, height: H - T - Bm, fill: 'transparent'}));
      statTip(g, BANDS[k][2] + ' on hardware', s);
      svg.appendChild(g);
    });
    svg.appendChild(el('text', {x: (L + W - R) / 2, y: H - 5, 'class': 'ax', 'text-anchor': 'middle'}, 'hardware time'));
    put('g-timebox', svg);
  }
  function drawBenches(P) {
    var box = $id('g-bench');
    if (!box) return;
    var old = box.querySelector('.bscroll'), keep = old ? old.scrollLeft : 0;
    box.innerHTML = '';
    if (!P.length) return;
    var rows = {}, H = 440, T = 12, Bm = 138, L = 62, PADL = 78, PADR = 12;
    P.forEach(function (p) { (rows[p[6]] = rows[p[6]] || []).push(p); });
    var list = Object.keys(rows).map(function (i) {
      return {i: +i, p: rows[i], s: boxStats(rows[i].map(function (p) { return [p[1], 1]; }))};
    }).sort(function (a, b) { return b.s.mean - a.s.mean; });
    var cw = Math.max(30, (box.clientWidth - L - PADL - PADR - 2) / list.length), W = PADL + PADR + cw * list.length;
    var ax = errAxis(Math.max.apply(null, P.map(function (p) { return p[1]; })), T, H - T - Bm);
    var px = function (w) { return 'width:' + w + 'px;height:' + H + 'px'; };     // the page scales svg to its container
    var yax = el('svg', {style: px(L), 'aria-hidden': 'true'});
    var svg = el('svg', {style: px(W), role: 'group', 'aria-label': 'symmetric error of every benchmark, largest mean first'});
    ax.ticks.forEach(function (v) {
      yax.appendChild(el('text', {x: L - 6, y: ax.y(v) + 4, 'class': 'ax', 'text-anchor': 'end'}, fmtPcAx(v)));
      svg.appendChild(el('line', {x1: 0, x2: W, y1: ax.y(v), y2: ax.y(v), 'class': 'grid'}));
    });
    list.forEach(function (b, k) {
      var cx = PADL + cw * (k + 0.5), name = G.names[b.i], g = el('g', {'class': 'col', tabindex: 0, role: 'link',
        'aria-label': name + ', mean symmetric error ' + fmtPc(b.s.mean) + ', median ' + fmtPc(b.s.med)});
      g.appendChild(el('rect', {x: cx - cw / 2, width: cw, y: T, height: H - T, 'class': 'hit'}));
      drawBox(g, b.s, cx, 18, ax.y);
      b.p.forEach(function (p, j) {     // spread sideways, so that equal errors stay visible
        var out = p[1] < b.s.lo || p[1] > b.s.hi;      // beyond the whiskers: an open circle
        g.appendChild(el('circle', {cx: cx + ((j * 5) % 11 - 5), cy: ax.y(p[1]), r: out ? 2.8 : 1.7,
                                    'class': cls(p[0]) + (out ? ' ol' : ''), 'fill-opacity': out ? 1 : 0.8}));
      });
      g.appendChild(diamond(cx, ax.y(b.s.mean), 5.5));
      g.appendChild(el('text', {x: cx + 4, y: H - Bm + 14, 'class': 'ax', 'text-anchor': 'end',
                                transform: 'rotate(-55 ' + (cx + 4) + ' ' + (H - Bm + 14) + ')'},
                       name.length > 24 ? name.slice(0, 23) + '…' : name));
      statTip(g, name, b.s);
      var go = function () {
        tipBox().hidden = true;
        $id('bench-' + b.i).scrollIntoView({behavior: 'smooth', block: 'start'});
      };
      g.addEventListener('click', go);
      g.addEventListener('keydown', function (ev) { if (ev.key === 'Enter') go(); });
      svg.appendChild(g);
    });
    var m = G.msym[MODE];
    if (m > 0) {
      svg.appendChild(el('line', {x1: 0, x2: W, y1: ax.y(m), y2: ax.y(m), 'class': 'eq', 'pointer-events': 'none'}));
      svg.appendChild(el('text', {x: 4, y: ax.y(m) - 5, 'class': 'ax'}, 'all: ' + fmtPc(m)));
    }
    var sc = document.createElement('div');
    sc.className = 'bscroll'; sc.tabIndex = 0; sc.setAttribute('role', 'region');
    sc.setAttribute('aria-label', 'one column per benchmark, scrolls sideways');
    sc.appendChild(svg); box.appendChild(yax); box.appendChild(sc); sc.scrollLeft = keep;
  }
  var RESIZE = 0;
  window.addEventListener('resize', function () {
    clearTimeout(RESIZE); RESIZE = setTimeout(function () { drawBenches(G[MODE] || []); }, 150);
  });
  function drawOverview() {
    var P = G[MODE] || [];
    drawScurve(P); drawCDF(P); drawScatter(P); drawRank(P); drawTimeBox(P); drawBenches(P); showBand(PIN);
  }
  function setMode(m) {
    MODE = m === 'anc' ? 'anc' : 'raw';
    drawOverview();
    document.body.classList.toggle('anchored', MODE === 'anc');
    document.querySelectorAll('.modesw button').forEach(function (b) {
      b.setAttribute('aria-pressed', b.dataset.mode === MODE ? 'true' : 'false');
    });
    B.forEach(function (b, i) { draw(i); });
    drawAccel();
  }
  document.querySelectorAll('.modesw button').forEach(function (b) {
    b.addEventListener('click', function () { setMode(b.dataset.mode); });
  });
  function setGT(g) {
    if (GTS.indexOf(g) < 0) return;
    GT = g; B = DATA[GT] || []; G = GDATA[GT] || {};
    document.body.dataset.gt = GT;
    document.querySelectorAll('.gtsw button').forEach(function (b) {
      b.setAttribute('aria-pressed', b.dataset.gt === GT ? 'true' : 'false');
    });
    document.querySelectorAll('.gt-desc').forEach(function (p) { p.textContent = GT_DESC[GT]; });
    drawOverview();
    B.forEach(function (b, i) { draw(i); });
    drawAccel();
  }
{{accel_js}}
  var GT_DESC = {{gt_descs}};
  document.querySelectorAll('.gtsw button').forEach(function (b) {
    b.addEventListener('click', function () { setGT(b.dataset.gt); });
  });
  GTS.forEach(function (g) {
    (DATA[g] || []).forEach(function (b, i) {
      var s = document.getElementById(g + '-combo-' + i);
      if (s) s.addEventListener('change', function () { if (GT === g) draw(i); });
    });
  });
  GT = document.body.dataset.gt; B = DATA[GT] || []; G = GDATA[GT] || {};
  READY = true; setMode('anc');
})();
</script>
</body>
</html>
"""


# hardware and raw / anchored switches, on both report tabs (buttons are found by class)
SWITCHES = """    <div class="switchrow">
    <div class="gtbox">
      <div class="gtsw" role="group" aria-label="Hardware ground truth">{{gt_buttons}}</div>
      <p class="gt-desc">{{gt_desc}}</p>
    </div>
    <div class="modebox">
      <div class="modesw" role="group" aria-label="Simulation values">
        <button type="button" data-mode="raw" aria-pressed="false">Raw</button>
        <button type="button" data-mode="anc" aria-pressed="true">First-point anchored</button>
      </div>
      <p class="mode-desc"><span class="mr">Simulated cycles as the simulator reports them.</span><span class="ma">Each
      trajectory's simulation is shifted by one constant so its first configuration matches hardware; the
      error metrics and overview charts leave that first point out.</span></p>
    </div>
    </div>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split('\n', 2)[2])
    ap.add_argument('--gt-db', default=DEFAULT_GT, help='ground truth (default: %(default)s)')
    ap.add_argument('--trace-db', default=DEFAULT_INDEX, help='trace index.db (default: %(default)s)')
    ap.add_argument('--sim-db', default=None,
                    help='simulation snapshot (default: newest scripts/logs_simulation/<stamp>.db)')
    ap.add_argument('--sim-version', default=None,
                    help='which sim_version in the db (default: the one with most ok rows)')
    ap.add_argument('--accelsim-db', default=None,
                    help='Accel-Sim snapshot to compare with (default: newest scripts/logs_accelsim/<stamp>_pcie.db; '
                         '"none" leaves the tab out)')
    ap.add_argument('--accelsim-stock-db', default=None,
                    help='Accel-Sim snapshot of its shipped configuration, a reference (default: newest <stamp>_stock.db)')
    ap.add_argument('--out', default=None, help='output file (default: scripts/logs_report/report_<stamp>.html)')
    a = ap.parse_args()
    t_start = time.time()
    a.sim_db = a.sim_db or newest_snapshot()
    a.accelsim_db = a.accelsim_db or ra.newest('pcie')
    a.accelsim_stock_db = a.accelsim_stock_db or ra.newest('stock')
    if a.accelsim_db == 'none' or not a.accelsim_db:
        a.accelsim_db = a.accelsim_stock_db = None
    if a.accelsim_stock_db == 'none':
        a.accelsim_stock_db = None
    for p in (a.accelsim_db, a.accelsim_stock_db):
        if p and not os.path.isfile(p):
            sys.exit('Accel-Sim database not found: %s' % p)
    for name, p in (('ground truth', a.gt_db), ('trace index', a.trace_db), ('simulation', a.sim_db)):
        if not p or not os.path.isfile(p):
            sys.exit('%s database not found: %s' % (name, p))
    gts = {g: load_gt(a.gt_db, g) for g in GT_ORDER}
    if not any(gts[g][0] for g in GT_ORDER):
        sys.exit('%s has no profiler runs (gpubench run --profilers ncu,nsys,event); legacy runs without a '
                 'profiler are not used' % a.gt_db)
    index_rows = load_index(a.trace_db)
    sims, sim_runs, versions = load_sim(a.sim_db)
    if not versions:
        sys.exit('no simulation rows in %s' % a.sim_db)
    version = a.sim_version or max(versions, key=lambda v: sum(
        1 for s in sims if s['sim_version'] == v and s['status'] == 'ok'))
    index_ok = {r['trace_id']: r['benchmark'] for r in index_rows if r['status'] == 'ok'}
    t_style, t_main, t_script, t_tot = trace_tab(index_rows)
    n_sim_ok = sum(1 for s in sims if s['sim_version'] == version and s['status'] == 'ok')
    unmodeled = unmodeled_benchmarks(sims, version)
    datas, rep_parts, js_parts, gjs_parts, prof_parts = {}, [], [], [], []
    for g in GT_ORDER:
        gt, gt_runs, plat, span = gts[g]
        datas[g] = report_data(gt, sims, version, g)
        body, js, gjs = report_tab(datas[g], version, n_sim_ok, g, unmodeled)
        rep_parts.append('<div class="gtv" data-gt="%s">%s</div>' % (g, body))
        js_parts.append('%s:%s' % (json.dumps(g), js))
        gjs_parts.append('%s:%s' % (json.dumps(g), gjs))
        prof_parts.append('<div class="gtv" data-gt="%s">%s</div>' % (
            g, prefix_ids(profile_tab(gt, gt_runs, plat, span, g), g + '-')))
    default = next((g for g in GT_ORDER if datas[g]['benches']), GT_ORDER[0])
    buttons = ''.join('<button type="button" data-gt="%s" aria-pressed="%s"%s>%s</button>' % (
        g, 'true' if g == default else 'false',
        '' if datas[g]['benches'] else ' title="no matched configurations"', e(GT_LABEL[g])) for g in GT_ORDER)
    stamp = dt.datetime.now().strftime('%Y%m%d_%H%M%S')
    accel = {k: '' for k in ('accel_link', 'accel_panel', 'accel_css')}
    accel['accel_js'] = '  function drawAccel() {}'
    tab_names = ['report', 'trace', 'profile', 'simulation']
    if a.accelsim_db:
        cmp_ = ra.Comparison(sys.modules[__name__], sims, version, load_sim(a.accelsim_db)[0],
                             load_sim(a.accelsim_stock_db)[0] if a.accelsim_stock_db else None)
        parts, adata = [], {}
        for g in GT_ORDER:
            body, adata[g] = ra.tab(cmp_, gts[g][0], g)
            parts.append('<div class="gtv" data-gt="%s">%s</div>' % (g, body))
        accel = {
            'accel_link': '  <a href="#accelsim" data-tab="accelsim">Report (vs. Accel-Sim)</a>\n',
            'accel_panel': '<main class="panel" id="panel-accelsim" hidden>\n<header class="report-head">'
                           '<div><h1>MGPUSim and Accel-Sim 2.0 vs H100 hardware</h1><p class="muted">Accel-Sim results from '
                           '%s</p></div>{{switches}}</header>\n%s</main>\n' % (
                               ', '.join('<code>%s</code>' % e(os.path.basename(p))
                                         for p in (a.accelsim_db, a.accelsim_stock_db) if p), ''.join(parts)),
            'accel_css': ra.CSS,
            'accel_js': ra.JS.replace('{{accel_data}}', json.dumps(adata, separators=(',', ':')).replace('</', '<\\/'))}
        tab_names.insert(1, 'accelsim')
    vals = {
        **accel, 'switches': SWITCHES, 'tab_names': json.dumps(tab_names),
        'trace_style': t_style, 'trace_main': t_main, 'trace_script': t_script,
        'n_traced': num(t_tot['ok']), 'report': ''.join(rep_parts),
        'data': '{%s}' % ','.join(js_parts), 'gdata': '{%s}' % ','.join(gjs_parts),
        'gt_buttons': buttons, 'gt_default': default, 'gt_desc': e(GT_DESC[default]),
        'gt_list': json.dumps(list(GT_ORDER)), 'gt_descs': json.dumps(GT_DESC),
        'profile': ''.join(prof_parts),
        'simulation': simulation_tab(sims, sim_runs, version, index_ok, gts[default][0]),
        'generated': dt.datetime.now().strftime('%Y-%m-%d %H:%M'),
        'sources': ', '.join('<code>%s</code>' % e(os.path.basename(p))
                             for p in (a.gt_db, a.trace_db, a.sim_db)),
    }
    page = PAGE
    for k, v in vals.items():
        page = page.replace('{{%s}}' % k, v)
    out = a.out or os.path.join(OUT_DIR, 'report_%s.html' % stamp)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'w') as f:
        f.write(page)
    print('report: %s' % out)
    print('  sim_version %s (%s); default view: %s' % (version, os.path.basename(a.sim_db), default))
    for g in GT_ORDER:
        data = datas[g]
        print('  [%s] %d suites, %d benchmarks, %d configurations compared%s' % (
            g, len(data['suites']), len(data['benches']), data['n'],
            ('; %d simulated configurations have no %s measurement' % (data['unmatched'], g))
            if data['unmatched'] else ''))
        if not data['benches']:
            continue
        for mode, label in (('raw', 'raw'), ('anc', 'anchored')):
            o = data['overall'][mode]
            print('    %-8s %s' % (label, ', '.join('%s %s' % (m[1], re.sub('<[^>]+>', '', fmt_metric(m[0], o[m[0]])))
                                                   for m in METRICS)))
    print('Wall time: %s, finished %s' % (tc.hms(time.time() - t_start),
                                          dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')))
    return 0


if __name__ == '__main__':
    sys.exit(main())
