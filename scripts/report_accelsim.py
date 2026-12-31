"""The "Report (vs. Accel-Sim)" tab of report.py.

Compares MGPUSim and Accel-Sim (scripts/run_accelsim.py) with the same hardware
ground truth, on the configurations that both simulators finished. Metrics,
anchoring and kernel matching are those of the Report tab. Red = MGPUSim,
green = Accel-Sim, blue = hardware.
"""
import collections
import glob
import html
import json
import os
import re
import statistics

e = html.escape
HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, 'logs_accelsim')
MG, AC, ST = 'MGPUSim', 'Accel-Sim', 'Accel-Sim, shipped SXM config'
TIERS = {1: 'Micro', 2: 'Apps', 3: 'Libraries', 4: 'Triton', 5: 'LLM'}


def newest(config):
    """Newest full-run snapshot of a configuration (<stamp>_<config>.db)."""
    files = [p for p in glob.glob(os.path.join(LOGS, '*_%s.db' % config))
             if re.match(r'\d{8}_\d{6}_%s\.db$' % config, os.path.basename(p))]
    return max(files, key=os.path.basename) if files else None


def at_clock(row, mhz):
    """The row with its cycles converted to another core clock (same simulated time)."""
    f = mhz / (row['sim_freq_mhz'] or mhz)
    if f == 1 or not row['sim_cycles']:
        return row
    row = dict(row, sim_cycles=round(row['sim_cycles'] * f), sim_freq_mhz=mhz)
    times = json.loads(row.get('kernel_times_json') or 'null')
    if times:
        row['kernel_times_json'] = json.dumps([dict(t, start=t['start'] * f, end=t['end'] * f) for t in times])
    return row


class Comparison:
    def __init__(self, R, sims, version, acc_sims, stock_sims=None):
        self.R = R
        self.version = version
        self.mg_all = {s['trace_id']: s for s in sims if s['sim_version'] == version}
        mhz = next((s['sim_freq_mhz'] for s in self.mg_all.values() if s['sim_freq_mhz']), 1755.0)
        self.ac_all, self.ac_version = self.latest(acc_sims, mhz)
        self.st_all, self.st_version = self.latest(stock_sims, mhz) if stock_sims else ({}, None)
        ok = lambda d: {t for t, s in d.items() if s['status'] == 'ok' and s['sim_cycles']}
        both = ok(self.mg_all) & ok(self.ac_all)
        self.ids = (both & ok(self.st_all)) if self.st_all else both
        self.both = both

    @staticmethod
    def latest(sims, mhz):
        n = collections.Counter(s['sim_version'] for s in sims if s['status'] == 'ok')
        v = n.most_common(1)[0][0]
        return {s['trace_id']: at_clock(s, mhz) for s in sims if s['sim_version'] == v}, v

    def data(self, gt, prof):
        pick = lambda d, v: self.R.report_data(gt, [d[t] for t in sorted(self.ids)], v, prof)
        out = [pick(self.mg_all, self.version), pick(self.ac_all, self.ac_version)]
        out.append(pick(self.st_all, self.st_version) if self.st_all else None)
        return out

    # ── speed and completion do not depend on the ground truth ────────────
    @staticmethod
    def seconds(s):
        return (s['sim_sec'] or 0) + (s['convert_sec'] or 0)

    def speed(self, ids=None):
        rows = [(self.seconds(self.mg_all[t]), self.seconds(self.ac_all[t]))
                for t in sorted(self.both if ids is None else ids)]
        rows = [r for r in rows if r[0] > 0 and r[1] > 0]
        return {'n': len(rows), 'mg': sum(m for m, _ in rows), 'ac': sum(a for _, a in rows),
                'med': statistics.median(a / m for m, a in rows) if rows else None,
                'mg_faster': sum(m < a for m, a in rows)}

    def completion(self):
        out = []
        for name, d in ((MG, self.mg_all), (AC, self.ac_all), (ST, self.st_all)):
            if d:
                out.append((name, len(d), collections.Counter(s['status'] for s in d.values())))
        return out


def hours(sec):
    return '%.1f h' % (sec / 3600) if sec >= 3600 else '%.1f min' % (sec / 60) if sec >= 60 else '%.1f s' % sec


def tab(C, gt, prof):
    """(html, chart data) of one ground truth."""
    R = C.R
    M, A, S = C.data(gt, prof)
    if not M['benches'] or not A['benches']:
        return '<p class="headline">No configuration to compare for this ground truth.</p>', {'b': [], 'o': {}}
    assert [b['name'] for b in M['benches']] == [b['name'] for b in A['benches']]
    nb, sp = len(M['benches']), C.speed()
    better = {m[0]: m[3] for m in R.METRICS}

    def score(k, v):            # smaller is better
        return float('inf') if v is None else abs(v) if better[k] == 0 else -better[k] * v

    def closer(mode):
        return sum(1 for m, a in zip(M['benches'], A['benches'])
                   if m[mode]['msym'] is not None and a[mode]['msym'] is not None
                   and m[mode]['msym'] < a[mode]['msym']), sum(
                       1 for m, a in zip(M['benches'], A['benches'])
                       if m[mode]['msym'] is not None and a[mode]['msym'] is not None)

    def pair(k, m, a):
        w = (score(k, m) < score(k, a), score(k, a) < score(k, m))
        return ('<span class="vs"><span class="mg%s">%s</span><span class="ac%s">%s</span></span>' % (
            ' win' if w[0] else '', R.fmt_metric(k, m), ' win' if w[1] else '', R.fmt_metric(k, a)))

    head = ('<p class="headline"><b class="bname">%d</b> benchmarks · <b>%s</b> configurations that both simulators '
            'finished, compared with the same hardware measurements</p><p class="muted acc-key"><span class="key sim">MGPUSim</span> · '
            '<span class="key acck">Accel-Sim</span> · underlined: the better value</p>' % (nb, R.num(M['n'])))
    comp = C.completion()
    done = {n: (c['ok'], tot) for n, tot, c in comp}
    cl = {mode: closer(mode) for mode in R.MODES}
    tiles1 = [
        ('Configurations finished', '<span class="vs"><span class="mg">%s</span><span class="ac">%s</span></span>' % (
            R.num(done[MG][0]), R.num(done[AC][0])), 'of %s selected; Accel-Sim limited to 1 hour each' % R.num(done[MG][1])),
        ('Benchmarks where MGPUSim is closer', R.dual(*('%d of %d' % cl[m] for m in R.MODES)),
         'lower Mean Symmetric Error than Accel-Sim'),
        ('Speed: MGPUSim vs Accel-Sim', '%.1f× faster' % sp['med'] if sp['med'] >= 1 else '%.1f× slower' % (1 / sp['med']),
         'median of %s configurations (wall time) · faster in %s' % (R.num(sp['n']), R.num(sp['mg_faster']))),
        ('Total simulation time', '<span class="vs"><span class="mg">%s</span><span class="ac">%s</span></span>' % (
            hours(sp['mg']), hours(sp['ac'])), 'sum of wall times of the same %s configurations' % R.num(sp['n'])),
    ]
    tiles2 = [('%s (%s)' % (full, sh),
               R.dual(*(pair(k, M['overall'][m][k], A['overall'][m][k]) for m in R.MODES)), '', R.better_mark(bt),
               '<span class="rng" title="value range">%s</span>' % R.METRIC_RANGE[k])
              for k, sh, full, bt in R.METRICS]

    # error by tier, for the chart and its table
    tiers = sorted({b['tier'] for b in M['benches']})
    by_tier = {}
    for mode in R.MODES:
        by_tier[mode] = []
        for t in tiers:
            v = []
            for D in (M, A, S):
                if D is None:
                    continue
                bs = [b for b in D['benches'] if b['tier'] == t]
                v.append(R.agg([[c['traj'][mode] for c in b['combos']] for b in bs]))
            by_tier[mode].append((t, len([b for b in M['benches'] if b['tier'] == t]), v))
    names = [MG, AC] + ([ST] if S else [])

    def tier_table(mode):
        rows = []
        tot = [D['overall'][mode] for D in (M, A, S) if D is not None]
        for t, n, v in by_tier[mode] + [(None, nb, tot)]:
            cells = []
            for k in ('medsym', 'le50'):
                best = min(score(k, x[k]) for x in v[:2])
                cells += ['<td class="n%s">%s</td>' % (' best' if j < 2 and score(k, x[k]) == best else '',
                                                       R.fmt_metric(k, x[k])) for j, x in enumerate(v)]
            rows.append('<tr%s><td>%s</td><td class="n">%d</td>%s</tr>' % (
                ' class="tot"' if t is None else '', 'All' if t is None else 'Tier %d · %s' % (t, TIERS.get(t, '')),
                n, ''.join(cells)))
        hd = ''.join('<th class="r">%s</th>' % n for n in names)
        return ('<div class="tablewrap mid"><table class="plain acc-tier"><thead><tr><th rowspan="2">Tier</th>'
                '<th class="r" rowspan="2">Benchmarks</th><th colspan="%d">Median Symmetric Error</th>'
                '<th colspan="%d">Within 50%% Symmetric Error</th></tr><tr>%s%s</tr></thead><tbody>%s</tbody></table></div>'
                % (len(names), len(names), hd, hd, ''.join(rows)))

    fig = ('<figure class="gchart"><figcaption>%s</figcaption>' '<div class="legend2 acc-lg">%s</div>'
           '<div class="gplot" id="a-%s"></div><div class="gcap">%s</div></figure>')
    lg = '<span><i class="mgk"></i>MGPUSim</span><span><i class="ack"></i>Accel-Sim</span>'
    overview = (
        '<section><h2>All configurations</h2><div class="gcharts">%s%s%s</div>'
        '<figure class="gchart wide"><figcaption>Mean Symmetric Error of every benchmark, largest MGPUSim advantage first'
        '</figcaption><div class="legend2 acc-lg">%s</div><div class="bwrap" id="a-bench"></div>'
        '<div class="gcap"><p>Left: MGPUSim is closer to hardware. Right: Accel-Sim is closer. Lower is better; scroll '
        'sideways for the rest, click a column to open its benchmark.</p></div></figure></section>' % (
            fig % ('Symmetric error distribution (CDF)', lg, 'cdf',
                   '<p>Share of configurations with at most this error, every benchmark weighing the same. '
                   'Higher is better.</p>'),
            fig % ('Hardware vs simulated cycles', lg, 'scatter', '<p>On the dashed line simulation equals hardware.</p>'),
            fig % ('Simulation time per configuration', '<span>one dot per configuration</span>', 'speed',
                   '<p>Above the dashed line MGPUSim is faster. Wall time; MGPUSim includes expanding the trace.</p>'), lg))
    tier_sec = '<section><h2>By tier</h2>%s<p class="muted">Bold: the better of MGPUSim and Accel-Sim.</p></section>' % (
        '<div class="mr">%s</div><div class="ma">%s</div>' % (tier_table('raw'), tier_table('anc')))

    # one row per benchmark
    trs, bspeed = [], []
    for i, (m, a) in enumerate(zip(M['benches'], A['benches'])):
        s = C.speed([p['tid'] for c in m['combos'] for p in c['points']])
        bspeed.append(s)
        cells = []
        for k in ('msym', 'medsym'):
            for D in (m, a):
                o = m if D is a else a
                cells.append('<td class="n">%s</td>' % R.dual(*(
                    '<span%s>%s</span>' % (' class="best"' if score(k, D[md][k]) < score(k, o[md][k]) else '',
                                           R.fmt_metric(k, D[md][k])) for md in R.MODES)))
        trs.append('<tr><td>%d</td><td><button type="button" class="link b" data-target="a-card-%d">%s</button></td>'
                   '<td class="n">%d</td>%s<td class="n">%s</td><td class="n">%s</td><td class="n">%s</td></tr>' % (
                       m['tier'], i, e(m['name']), m['n'], ''.join(cells), hours(s['mg']), hours(s['ac']),
                       '%.1f×' % s['med'] if s['med'] else '–'))
    table = ('<section><h2>Per benchmark</h2><div class="tablewrap acc-scroll"><table class="plain" id="acc-table"><thead>'
             '<tr><th rowspan="2">Tier</th><th rowspan="2">Benchmark</th><th class="r" rowspan="2">Configurations</th>'
             '<th colspan="2">Mean Symmetric Error</th><th colspan="2">Median Symmetric Error</th>'
             '<th colspan="3">Simulation time (wall)</th></tr><tr>%s</tr></thead><tbody>%s</tbody></table></div></section>' % (
                 ('<th class="r">MGPUSim</th><th class="r">Accel-Sim</th>' * 3) + '<th class="r">Median speedup</th>',
                 ''.join(trs)))

    panels = []
    for s in M['suites']:
        cards = []
        for i, (m, a) in enumerate(zip(M['benches'], A['benches'])):
            if m['suite'] != s['name']:
                continue
            sel = ''
            if len(m['combos']) > 1:
                sel = ('<label class="combo"><span class="muted">Non-scaling parameters</span><select id="a-combo-%d" '
                       'data-acc="%d">%s</select></label>' % (i, i, ''.join(
                           '<option value="%d">%s (%d)</option>' % (j, e(c['label']), len(c['points']))
                           for j, c in enumerate(m['combos']))))
            else:
                sel = '<p class="muted combo-one">%s</p>' % e(m['combos'][0]['label'])
            stat = ''.join('<span class="stat acc-stat">%s %s</span>' % (
                sh, R.dual(*(pair(k, m[md][k], a[md][k]) for md in R.MODES)))
                for k, sh in (('msym', 'MeanSE'), ('medsym', 'MedSE'), ('le50', '≤50%')))
            sd = bspeed[i]
            if sd['med']:
                stat += '<span class="stat">MGPUSim %.1f× %s</span>' % (
                    (sd['med'], 'faster') if sd['med'] >= 1 else (1 / sd['med'], 'slower'))
            cards.append('<article class="card bench" id="a-card-%d"><header><span class="tag b">benchmark</span><h3>%s</h3>'
                         '<span class="muted">%d configurations</span></header><div class="metrics">%s</div>%s'
                         '<div class="chart" id="a-chart-%d"></div></article>' % (i, e(m['short']), m['n'], stat, sel, i))
        panels.append('<section class="suite"><header class="suite-head"><span class="tag s">suite</span><h2>%s</h2>'
                      '<span class="muted">%d benchmarks · %s configurations</span></header><div class="cards">%s</div></section>'
                      % (e(s['name']), s['nb'], R.num(s['nc']), ''.join(cards)))

    lab = (('timeout', 'Timed out'), ('skipped_after_timeout', 'Skipped'), ('error', 'Error'))
    ctab = ('<div class="tablewrap mid"><table class="plain"><thead><tr><th>Simulator</th><th class="r">Finished</th>%s'
            '</tr></thead><tbody>%s</tbody></table></div>' % (
                ''.join('<th class="r">%s</th>' % l for _, l in lab),
                ''.join('<tr><td>%s</td><td class="n">%d of %d</td>%s</tr>' % (
                    n, c['ok'], tot, ''.join('<td class="n">%d</td>' % c[k] for k, _ in lab)) for n, tot, c in comp)))
    miss = collections.OrderedDict()
    for t, r in sorted(C.ac_all.items(), key=lambda x: (x[1]['tier'], x[1]['benchmark'])):
        if r['status'] != 'ok':
            miss.setdefault(r['benchmark'], collections.Counter())[r['status']] += 1
    mtxt = ', '.join('%s (%s)' % (e(b), ', '.join('%d %s' % (c[k], l.lower()) for k, l in lab if c[k]))
                     for b, c in miss.items())
    finish = ('<section><h2>Configurations not finished</h2>%s<p class="muted">Accel-Sim stopped after 1 hour per '
              'configuration; larger sizes of the same combination are then skipped. Not finished by Accel-Sim: %s.</p></section>'
              % (ctab, mtxt or 'none'))
    notes = [
        '<b>Same input, same truth.</b> Both simulators read the same NVBit traces and are compared with the same '
        'hardware measurements. Metrics and anchoring are defined on the Report tab.',
        '<b>Versions.</b> MGPUSim <code>%s</code>; Accel-Sim 2.0 <code>%s</code>.' % (e(C.version), e(C.ac_version)),
        '<b>Accel-Sim configuration.</b> Its shipped SM90_H100 describes an SXM card. Accel-Sim here is that '
        'configuration adapted to our H100 PCIe: 114 SMs, 1755 MHz, DRAM clock scaled to 2.04 TB/s; latencies are '
        'unchanged.' + (' The unmodified configuration (<code>%s</code>) is listed as a reference, its time converted '
                        'to cycles at 1755 MHz.' % e(C.st_version) if S else ''),
        '<b>Calibration.</b> MGPUSim was calibrated on some of these benchmarks; Accel-Sim was not tuned for this comparison.',
        '<b>Means and medians.</b> A few benchmarks have very large errors in either simulator and dominate MeanSE of the '
        'page (for example empty_kernel for Accel-Sim, altis_gups for MGPUSim), so read it together with MedSE.',
        '<b>Speed.</b> Wall time of each configuration, measured with up to 32 simulations at once on the same server but in '
        'separate runs. CPU time was not recorded, and MGPUSim may use more than one core, so this is not yet a '
        'controlled speed test.',
    ]
    foot = '<section><h2>How to read this page</h2><div class="notes">%s</div></section>' % ''.join(
        '<p>%s</p>' % n for n in notes)
    body = (head + R.tiles_html(tiles1, 'acc-tiles') + R.tiles_html(tiles2, 'metric-tiles acc-tiles') + overview +
            tier_sec + table + finish + ''.join(panels) + foot)

    js = {'b': [{'sp': m['sp'], 'logx': m['logx'], 'name': m['name'], 'n': m['n'],
                 'e': {md: [m[md]['msym'], a[md]['msym']] for md in R.MODES},
                 'c': [[[p['x'], p['sv'], round(p['sim']), round(q['sim']), round(p['hw'])]
                        for p, q in zip(cm['points'], ca['points'])] for cm, ca in zip(m['combos'], a['combos'])]}
                for m, a in zip(M['benches'], A['benches'])],
          'o': {md: [[[round(p['hw']), round(p['sim']), round(p['sym'], 5), round(p['w'], 6), p['label']]
                      for p in D['pooled'][md]['points']] for D in (M, A)] for md in R.MODES},
          't': [[round(C.seconds(C.mg_all[t]), 2), round(C.seconds(C.ac_all[t]), 2),
                 '%s · %s=%s' % (C.mg_all[t]['benchmark'], C.mg_all[t]['scaling_param'], C.mg_all[t]['scaling_value'])]
                for t in sorted(C.both)]}
    for m, a in zip(M['benches'], A['benches']):
        for cm, ca in zip(m['combos'], a['combos']):
            assert [p['tid'] for p in cm['points']] == [p['tid'] for p in ca['points']]
    return R.prefix_ids(body, prof + '-'), js


CSS = """
/* vs. Accel-Sim tab: red = MGPUSim, green = Accel-Sim (hollow markers), blue = hardware */
:root { --acc: #15803d; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --acc: #5fd08a; } }
:root[data-theme="dark"] { --acc: #5fd08a; }
#panel-accelsim .vs { display: inline-flex; gap: 14px; flex-wrap: wrap; }
#panel-accelsim .acc-key { margin: -20px 0 -8px; }
.key.acck { color: var(--acc); }
#panel-accelsim .vs .mg { color: var(--sim); }
#panel-accelsim .vs .ac { color: var(--acc); }
#panel-accelsim .vs .win { text-decoration: underline; text-decoration-thickness: 2px; text-underline-offset: 4px; }
#panel-accelsim .acc-stat .vs { gap: 8px; margin-left: 4px; }
#panel-accelsim .acc-stat .vs .win { text-underline-offset: 2px; text-decoration-thickness: 1px; }
#panel-accelsim .tiles.metric-tiles { grid-template-columns: repeat(4, minmax(0, 1fr)); }
@media (max-width: 1100px) { #panel-accelsim .tiles.metric-tiles { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
#panel-accelsim .tile .v { font-size: 21px; }
#panel-accelsim .best { font-weight: 600; color: var(--ink); }
#panel-accelsim .plain td.n { font-variant-numeric: tabular-nums; }
#panel-accelsim .plain tr.tot td { border-top: 2px solid var(--line); }
#panel-accelsim .plain thead th[colspan] { text-align: center; }
#panel-accelsim .acc-tier th, #panel-accelsim .acc-tier td { white-space: nowrap; }
#panel-accelsim .acc-scroll { max-height: 560px; overflow: auto; }
#panel-accelsim .acc-scroll thead { position: sticky; top: 0; background: var(--surface); z-index: 1; }
#panel-accelsim .metrics { align-items: center; }
#panel-accelsim .mgk { background: var(--sim); } #panel-accelsim .ack { background: var(--acc); }
.chart svg .lacc, .gplot svg .lacc { stroke: var(--acc); fill: none; stroke-width: 2; }
.gplot svg .lmg { stroke: var(--sim); fill: none; stroke-width: 2; }
.chart svg .pacc { fill: var(--surface); stroke: var(--acc); stroke-width: 2; }
.gplot svg .dmg { fill: var(--sim); fill-opacity: .5; } .gplot svg .dac { fill: none; stroke: var(--acc); stroke-width: 1.1; pointer-events: all; }
.gplot svg .dsp { fill: var(--ink); fill-opacity: .4; }
.bwrap svg .bmg { fill: var(--sim); } .bwrap svg circle.bac { fill: var(--surface); stroke: var(--acc); stroke-width: 2; }
.bwrap svg .bln { stroke: var(--muted); stroke-width: 1.5; opacity: .6; }
.gplot svg circle[data-k]:hover, .gplot svg circle[data-k]:focus { stroke: var(--ink); stroke-width: 1.5; }
"""

# Runs inside report.py's page script and uses its helpers (el, fmtC, linTicks, bindTip, ...).
JS = r"""
  var ACC = {{accel_data}};
  function accLegend(anc) {
    return '<span><i class="mgk"></i>MGPUSim</span><span><i class="ack"></i>Accel-Sim</span>' +
      '<span><i style="background:var(--hw)"></i>hardware</span>' + (anc ? '<span>simulations anchored at the first point</span>' : '');
  }
  function accAxes(svg, W, H, L, R, T, Bm, x, y, lx, ly) {
    y.t.forEach(function (v) {
      svg.appendChild(el('line', {x1: L, x2: W - R, y1: y.f(v), y2: y.f(v), 'class': 'grid'}));
      svg.appendChild(el('text', {x: L - 6, y: y.f(v) + 4, 'class': 'ax', 'text-anchor': 'end'}, y.l(v)));
    });
    x.t.forEach(function (v) {
      svg.appendChild(el('text', {x: x.f(v), y: H - Bm + 16, 'class': 'ax', 'text-anchor': 'middle'}, x.l(v)));
    });
    svg.appendChild(el('text', {x: (L + W - R) / 2, y: H - 5, 'class': 'ax', 'text-anchor': 'middle'}, lx));
    svg.appendChild(el('text', {x: 11, y: (T + H - Bm) / 2, 'class': 'ax', 'text-anchor': 'middle',
                                transform: 'rotate(-90 11 ' + (T + H - Bm) / 2 + ')'}, ly));
  }
  function logScale(vals, a, b) {       // decades covering vals, mapped to [a, b]
    var lo = Math.floor(Math.log10(Math.min.apply(null, vals))), hi = Math.ceil(Math.log10(Math.max.apply(null, vals)));
    if (hi === lo) hi = lo + 1;
    var t = [], st = Math.ceil((hi - lo) / 7);
    for (var d = lo; d <= hi; d += st) t.push(Math.pow(10, d));
    return {t: t, f: function (v) { return a + (b - a) * (Math.log10(v) - lo) / (hi - lo); }};
  }
  function accChart(i) {
    var b = ACC[GT].b[i], sel = $id('a-combo-' + i), P = b.c[sel ? +sel.value : 0], anc = MODE === 'anc';
    var id = GT + '-a-chart-' + i, lin = isLin(id), W = 560, H = 250, L = 56, R = 14, T = 12, Bm = 40;
    var om = anc ? P[0][4] - P[0][2] : 0, oa = anc ? P[0][4] - P[0][3] : 0;
    var M = P.map(function (p) { return p[2] + om; }), A = P.map(function (p) { return p[3] + oa; });
    var Hw = P.map(function (p) { return p[4]; }), xs = P.map(function (p) { return p[0]; });
    var all = M.concat(A, Hw), pos = all.filter(function (v) { return v > 0; }), y;
    if (lin) {
      var q = linTicks(Math.min(0, Math.min.apply(null, all)), Math.max.apply(null, all), 5);
      y = {t: q.ticks, l: fmtS, f: function (v) { return H - Bm - (H - T - Bm) * (v - q.lo) / (q.hi - q.lo); }};
    } else { y = logScale(pos, H - Bm, T); y.l = fmtC; }
    var xlo = Math.min.apply(null, xs), xhi = Math.max.apply(null, xs), lgx = b.logx && !lin;
    var fx = function (v) {
      if (xhi === xlo) return (L + W - R) / 2;
      return L + 10 + (W - R - L - 20) * (lgx ? Math.log(v / xlo) / Math.log(xhi / xlo) : (v - xlo) / (xhi - xlo));
    };
    var keep = [], end = 1e9;           // x labels from the right, dropping any that would collide
    for (var k = P.length - 1; k >= 0; k--) {
      var w = 7 * String(P[k][1]).length + 10;
      if (fx(P[k][0]) + w / 2 <= end) { keep.push(k); end = fx(P[k][0]) - w / 2; }
    }
    var svg = svgBox(W, H, 'MGPUSim, Accel-Sim and hardware cycles by ' + b.sp);
    accAxes(svg, W, H, L, R, T, Bm, {t: keep, f: function (k) { return fx(P[k][0]); }, l: function (k) { return P[k][1]; }}, y, b.sp, 'cycles');
    var ok = function (v) { return lin || v > 0; };
    [[Hw, 'lhw'], [A, 'lacc'], [M, 'lsim']].forEach(function (s) {
      var d = '', pen = false;
      s[0].forEach(function (v, k) {
        if (!ok(v)) { pen = false; return; }
        d += (pen ? 'L' : 'M') + fx(P[k][0]).toFixed(1) + ' ' + y.f(v).toFixed(1) + ' '; pen = true;
      });
      if (d) svg.appendChild(el('path', {d: d, 'class': s[1]}));
    });
    [[Hw, 'phw'], [A, 'pacc'], [M, 'psim']].forEach(function (s) {
      s[0].forEach(function (v, k) {
        if (ok(v)) svg.appendChild(el('circle', {cx: fx(P[k][0]), cy: y.f(v), r: 3.5, 'class': s[1], 'data-k': k}));
      });
    });
    bindTip(svg, function (k) {
      var er = function (v) { return v > 0 ? fmtN(v) + ' (' + fmtP((v - Hw[k]) / Hw[k]) + ')' : '≤ 0'; };
      return {head: b.sp + ' = ' + P[k][1], rows: [['var(--sim)', '', 'MGPUSim', er(M[k])], ['var(--acc)', '', 'Accel-Sim', er(A[k])],
              ['var(--hw)', '', 'hardware', fmtN(Hw[k]) + ' cycles']], foot: anc && k === 0 ? ['anchor point'] : []};
    });
    var box = $id('a-chart-' + i), top = document.createElement('div'), lg = document.createElement('div');
    box.innerHTML = ''; top.className = 'chart-top'; lg.className = 'legend2'; lg.innerHTML = accLegend(anc);
    top.appendChild(lg); top.appendChild(scaleSwitch(id, function () { accChart(i); }));
    box.appendChild(top); box.appendChild(svg);
  }
  function accCDF(O) {
    var W = 460, H = 330, L = 52, R = 12, T = 10, Bm = 42, svg = svgBox(W, H, 'cumulative symmetric error of both simulators');
    var lo = -3, hi = Math.max(1, Math.min(2, Math.ceil(Math.log10(Math.max.apply(null, O[0].concat(O[1]).map(function (p) { return p[2]; }))))));
    var fx = function (v) { return L + (W - L - R) * (Math.log10(Math.min(Math.pow(10, hi), Math.max(v, 1e-3))) - lo) / (hi - lo); };
    var fy = function (v) { return H - Bm - (H - T - Bm) * v; }, xt = [];
    for (var d = lo; d <= hi; d++) xt.push(Math.pow(10, d));
    accAxes(svg, W, H, L, R, T, Bm, {t: xt, f: fx, l: fmtPcAx}, {t: [0, .25, .5, .75, 1], f: fy, l: function (v) { return v * 100 + '%'; }},
            'symmetric error', 'share of configurations');
    svg.appendChild(el('line', {x1: fx(.5), x2: fx(.5), y1: T, y2: H - Bm, 'class': 'eq'}));
    svg.appendChild(el('text', {x: fx(.5) + 4, y: H - Bm - 6, 'class': 'ax'}, '50%'));
    [1, 0].forEach(function (s) {
      var q = O[s].slice().sort(function (a, b) { return a[2] - b[2]; }), t = q.reduce(function (x, p) { return x + p[3]; }, 0), c = 0, d = '';
      q.forEach(function (p) { var y0 = fy(c / t); c += p[3]; d += (d ? 'L' : 'M') + fx(p[2]).toFixed(1) + ' ' + y0.toFixed(1) + 'L' + fx(p[2]).toFixed(1) + ' ' + fy(c / t).toFixed(1); });
      svg.appendChild(el('path', {d: d, 'class': s ? 'lacc' : 'lmg'}));
    });
    put('a-cdf', svg);
  }
  function accScatter(O) {
    var W = 460, H = 330, L = 52, R = 12, T = 10, Bm = 42, svg = svgBox(W, H, 'hardware against simulated cycles'), all = [], flat = [];
    [1, 0].forEach(function (s) { O[s].forEach(function (p) { all.push(p[0], p[1]); flat.push([p, s]); }); });
    var x = logScale(all, L, W - R), y = logScale(all, H - Bm, T); x.l = y.l = fmtC;
    accAxes(svg, W, H, L, R, T, Bm, x, y, 'hardware cycles', 'simulated cycles');
    svg.appendChild(el('line', {x1: L, y1: H - Bm, x2: W - R, y2: T, 'class': 'eq'}));
    flat.forEach(function (q, k) {
      svg.appendChild(el('circle', {cx: x.f(q[0][0]), cy: y.f(q[0][1]), r: 2.4, 'class': q[1] ? 'dac' : 'dmg', 'data-k': k}));
    });
    bindTip(svg, function (k) {
      var p = flat[k][0], s = flat[k][1];
      return {head: p[4], rows: [[s ? 'var(--acc)' : 'var(--sim)', '', s ? 'Accel-Sim' : 'MGPUSim', fmtN(p[1]) + ' cycles'],
              ['var(--hw)', '', 'hardware', fmtN(p[0]) + ' cycles']], foot: ['symmetric error ' + fmtPc(p[2])]};
    });
    put('a-scatter', svg);
  }
  function accSpeed(S) {
    var W = 460, H = 330, L = 52, R = 12, T = 10, Bm = 42, svg = svgBox(W, H, 'simulation time of both simulators'), all = [];
    S = S.filter(function (p) { return p[0] > 0 && p[1] > 0; });
    S.forEach(function (p) { all.push(p[0], p[1]); });
    var x = logScale(all, L, W - R), y = logScale(all, H - Bm, T), sec = function (v) { return v >= 3600 ? +(v / 3600).toPrecision(2) + ' h' : v >= 60 ? +(v / 60).toPrecision(2) + ' min' : +v.toPrecision(2) + ' s'; };
    x.l = y.l = sec;
    accAxes(svg, W, H, L, R, T, Bm, x, y, 'MGPUSim wall time', 'Accel-Sim wall time');
    svg.appendChild(el('line', {x1: L, y1: H - Bm, x2: W - R, y2: T, 'class': 'eq'}));
    S.forEach(function (p, k) { svg.appendChild(el('circle', {cx: x.f(p[0]), cy: y.f(p[1]), r: 2.6, 'class': 'dsp', 'data-k': k})); });
    bindTip(svg, function (k) {
      var p = S[k], r = p[1] / p[0];
      return {head: p[2], rows: [['var(--sim)', '', 'MGPUSim', sec(p[0])], ['var(--acc)', '', 'Accel-Sim', sec(p[1])]],
              foot: ['MGPUSim ' + (r >= 1 ? r.toPrecision(2) + '× faster' : (1 / r).toPrecision(2) + '× slower')]};
    });
    put('a-speed', svg);
  }
  function accBenches(D) {
    var box = $id('a-bench'), list = [];
    box.innerHTML = '';
    D.forEach(function (b, i) { var v = b.e[MODE]; if (v[0] !== null && v[1] !== null) list.push({i: i, m: v[0], a: v[1], n: b.name}); });
    if (!list.length) return;
    var lr = function (b) { return Math.log(Math.max(b.a, 1e-3) / Math.max(b.m, 1e-3)); };
    list.sort(function (p, q) { return lr(q) - lr(p); });
    var H = 420, T = 12, Bm = 138, L = 62, PADL = 78, cw = Math.max(20, ((box.clientWidth || 1400) - L - PADL - 14) / list.length), W = PADL + 12 + cw * list.length;
    var ax = errAxis(Math.max.apply(null, list.map(function (b) { return Math.max(b.m, b.a); })), T, H - T - Bm);
    var px = function (w) { return 'width:' + w + 'px;height:' + H + 'px'; };
    var yax = el('svg', {style: px(L), 'aria-hidden': 'true'}), svg = el('svg', {style: px(W), role: 'group', 'aria-label': 'mean symmetric error of every benchmark in both simulators'});
    ax.ticks.forEach(function (v) {
      yax.appendChild(el('text', {x: L - 6, y: ax.y(v) + 4, 'class': 'ax', 'text-anchor': 'end'}, fmtPcAx(v)));
      svg.appendChild(el('line', {x1: 0, x2: W, y1: ax.y(v), y2: ax.y(v), 'class': 'grid'}));
    });
    list.forEach(function (b, k) {
      var cx = PADL + cw * (k + .5), g = el('g', {'class': 'col', tabindex: 0, role: 'link', 'aria-label': b.n + ', MGPUSim ' + fmtPc(b.m) + ', Accel-Sim ' + fmtPc(b.a)});
      g.appendChild(el('rect', {x: cx - cw / 2, width: cw, y: T, height: H - T, 'class': 'hit'}));
      g.appendChild(el('line', {x1: cx, x2: cx, y1: ax.y(b.m), y2: ax.y(b.a), 'class': 'bln'}));
      g.appendChild(el('circle', {cx: cx, cy: ax.y(b.a), r: 4, 'class': 'bac'}));
      g.appendChild(el('circle', {cx: cx, cy: ax.y(b.m), r: 4.5, 'class': 'bmg'}));
      g.appendChild(el('text', {x: cx + 4, y: H - Bm + 14, 'class': 'ax', 'text-anchor': 'end', transform: 'rotate(-55 ' + (cx + 4) + ' ' + (H - Bm + 14) + ')'},
                       b.n.length > 24 ? b.n.slice(0, 23) + '…' : b.n));
      g.addEventListener('mousemove', function (ev) {
        tipBox().innerHTML = '<div class="ptip-h">' + b.n + '</div><div class="ptip-r"><i style="background:var(--sim)"></i><span>MGPUSim</span><b>' + fmtPc(b.m) +
          '</b></div><div class="ptip-r"><i style="background:var(--acc)"></i><span>Accel-Sim</span><b>' + fmtPc(b.a) + '</b></div><div class="ptip-f">Mean Symmetric Error</div>';
        tipBox().hidden = false; placeTip(ev.clientX, ev.clientY);
      });
      g.addEventListener('mouseleave', function () { tipBox().hidden = true; });
      var go = function () { tipBox().hidden = true; $id('a-card-' + b.i).scrollIntoView({behavior: 'smooth', block: 'start'}); };
      g.addEventListener('click', go);
      g.addEventListener('keydown', function (ev) { if (ev.key === 'Enter') go(); });
      svg.appendChild(g);
    });
    var sc = document.createElement('div');
    sc.className = 'bscroll'; sc.tabIndex = 0; sc.setAttribute('role', 'region'); sc.setAttribute('aria-label', 'one column per benchmark, scrolls sideways');
    sc.appendChild(svg); box.appendChild(yax); box.appendChild(sc);
  }
  var ACC_SHOWN = '';
  function drawAccel() {                // only while its tab is open: it holds one chart per benchmark
    var D = ACC && ACC[GT], key = GT + MODE;
    if (!D || !D.b.length || document.getElementById('panel-accelsim').hidden || ACC_SHOWN === key) return;
    ACC_SHOWN = key;
    accCDF(D.o[MODE]); accScatter(D.o[MODE]); accSpeed(D.t); accBenches(D.b);
    D.b.forEach(function (b, i) { accChart(i); });
  }
  document.querySelectorAll('select[data-acc]').forEach(function (s) {
    s.addEventListener('change', function () { accChart(+s.dataset.acc); });
  });
  window.addEventListener('resize', function () {
    if (ACC_SHOWN && !document.getElementById('panel-accelsim').hidden) accBenches(ACC[GT].b);
  });
"""
