#!/usr/bin/env python3
"""Count, in the H100 traces, the edge cases of mgpusim issues #502 and #503.

Read-only: expands each selected .tracez into a temporary directory (one kernel
at a time), counts, and deletes it again. The trace store, the databases and
the simulator are not touched.

  python3 scripts/trace_edge_cases.py                 # traces up to 0.5 GB raw
  python3 scripts/trace_edge_cases.py --max-s0-gb 0   # every selected trace
  python3 scripts/trace_edge_cases.py --traceg DIR    # expanded traces in DIR

Needs g++ and the traceDsm that `simulation_run.py setup` built. Writes
scripts/logs_simulation/trace_edge_cases.csv (one row per configuration).

Columns, counted per LDG/STG warp instruction or per 128-byte line it touches:
  mem             LDG and STG instructions with an address
  mask0           ... with no active lane (the simulator still sends a request)
  far_delta       ... whose address list has a step beyond int32 (addresses lost)
  st_lines        cache lines written
  st_hole         ... with unused 32-byte sectors between used ones
  st_hole_full    ... that the simulator therefore writes as a full line
  ld_lines, ld_hole   the same for loads
  bar_blocks      thread blocks with a BAR.SYNC
  bar_uneven      ... whose warps do not all execute the same number of them
"""
import argparse
import collections
import concurrent.futures
import csv
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import simulation_run as sr  # noqa: E402
import trace_collect as tc  # noqa: E402

COLS = ['mem', 'mask0', 'far_delta', 'st_lines', 'st_hole', 'st_hole_full',
        'ld_lines', 'ld_hole', 'bar_blocks', 'bar_uneven', 'bad_lines']

COUNTER = r'''
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <vector>
using namespace std;
typedef unsigned long long u64;
static u64 mem_, mask0, far_, stl, sth, sthf, ldl, ldh, blocks, uneven, bad;
static map<string, u64> bars;
static vector<u64> warps;                 // BAR.SYNC count of each warp of the block

static void end_block() {
    u64 lo = ~0ull, hi = 0;
    for (u64 w : warps) { lo = min(lo, w); hi = max(hi, w); }
    if (hi) { blocks++; uneven += lo != hi; }
    warps.clear();
}
static bool num(const char *s, int base, u64 &v) {
    char *e; v = strtoull(s, &e, base); return *s && !*e;
}
static bool access(vector<char *> &f, size_t op) {
    u64 mask, ns, width, mode, a;
    if (!num(f[1], 16, mask) || op + 1 >= f.size() || !num(f[op + 1], 10, ns)) return false;
    size_t m = op + 2 + ns;
    if (m >= f.size() || !num(f[m], 10, width)) return false;
    if (!width) return true;              // no address: not a memory request
    mem_++;
    int n = __builtin_popcountll(mask);
    if (!n) { mask0++; return true; }
    if (m + 2 >= f.size() || !num(f[m + 1], 10, mode) || !num(f[m + 2], 16, a)) return false;
    vector<u64> ad(1, a);
    if (mode == 1) {
        if (m + 3 >= f.size()) return false;
        long long d = atoll(f[m + 3]);
        for (int i = 1; i < n; i++) ad.push_back(a + i * d);
    } else if (mode == 0 || mode == 2) {
        bool wide = false;
        for (int i = 1; i < n; i++) {
            if (m + 2 + i >= f.size()) return false;
            u64 v;
            if (mode == 0) { if (!num(f[m + 2 + i], 16, v)) return false; }
            else v = ad.back() + atoll(f[m + 2 + i]);
            long long d = (long long)(v - ad.back());
            wide |= d != (long long)(int32_t)d;
            ad.push_back(v);
        }
        far_ += mode == 0 && wide;
    } else return false;
    vector<pair<u64, int> > lines;
    for (u64 x : ad)
        for (u64 s = x / 32; s <= (x + width - 1) / 32; s++) {
            size_t i = 0;
            while (i < lines.size() && lines[i].first != s / 4) i++;
            if (i == lines.size()) lines.push_back(make_pair(s / 4, 0));
            lines[i].second |= 1 << (s % 4);
        }
    bool st = !strncmp(f[op], "STG", 3);
    for (auto &l : lines) {
        int k = l.second;
        bool hole = k == 5 || k == 9 || k == 10 || k == 11 || k == 13;
        if (st) { stl++; sth += hole; sthf += hole && (k & 9) == 9; }
        else { ldl++; ldh += hole; }
    }
    return true;
}
int main(int argc, char **argv) {
    FILE *fp = fopen(argv[1], "r");
    if (!fp) { perror(argv[1]); return 1; }
    char *line = nullptr; size_t cap = 0;
    while (getline(&line, &cap, fp) > 0) {
        if (!strncmp(line, "thread block", 12)) { end_block(); continue; }
        if (!strncmp(line, "warp", 4)) { warps.push_back(0); continue; }
        bool bar = strstr(line, " BAR."), glob = strstr(line, " LDG") || strstr(line, " STG");
        if ((!bar && !glob) || line[0] == '-' || line[0] == '#') continue;
        vector<char *> f;
        for (char *t = strtok(line, " \t\r\n"); t; t = strtok(nullptr, " \t\r\n")) f.push_back(t);
        u64 nd;
        if (f.size() < 5 || !num(f[2], 10, nd) || 3 + nd >= f.size()) { bad++; continue; }
        size_t op = 3 + nd;
        if (bar) {
            string s;
            for (size_t i = op; i < f.size(); i++) s += (i > op ? " " : "") + string(f[i]);
            bars[s]++;
            if (!strncmp(f[op], "BAR.SYNC", 8) && !warps.empty()) warps.back()++;
        } else if (!access(f, op)) bad++;
    }
    if (ferror(fp)) { perror(argv[1]); return 1; }
    end_block();
    printf("%llu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu\n",
           mem_, mask0, far_, stl, sth, sthf, ldl, ldh, blocks, uneven, bad);
    for (auto &b : bars) printf("%llu %s\n", b.second, b.first.c_str());
}
'''


def count_file(counter, path, total, bars):
    out = subprocess.run([counter, path], stdout=subprocess.PIPE, check=True,
                         universal_newlines=True).stdout.splitlines()
    total.update(dict(zip(COLS, map(int, out[0].split()))))
    for line in out[1:]:
        n, text = line.split(' ', 1)
        bars[text] += int(n)


def count_config(counter, dsm, src, tmp):
    """Count one trace directory, expanding one kernel at a time."""
    total, bars = collections.Counter(), collections.Counter()
    work = tempfile.mkdtemp(dir=tmp)
    try:
        for name in sorted(os.listdir(src)):
            path = os.path.join(src, name)
            if name.endswith('.traceg'):
                count_file(counter, path, total, bars)
            elif name.endswith('.tracez') and dsm:
                link = os.path.join(work, name)
                os.symlink(path, link)
                p = subprocess.run([dsm, link], cwd=work, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, universal_newlines=True)
                if p.returncode != 0:
                    raise RuntimeError('traceDsm failed on %s: %s' % (name, p.stdout[-300:]))
                text = link[:-len('.tracez')] + '.traceg'
                count_file(counter, text, total, bars)
                os.remove(text)
        return total, bars
    finally:
        shutil.rmtree(work, ignore_errors=True)


def selected(a, repo):
    """(benchmark, scaling value, trace directory, raw bytes) of the simulated configurations."""
    con = sqlite3.connect('file:%s?mode=ro' % os.path.join(a.trace_root, 'index.db'), uri=True)
    con.row_factory = sqlite3.Row
    jobs, sel = [], {}
    for r in con.execute("SELECT * FROM traces WHERE status='ok'"):
        key = (r['tier'], r['benchmark'])
        if key in sr.SIM_EXCLUDED or not tc.in_repo(repo, *key):
            continue
        if key not in sel:
            sel[key] = tc.load_selection(repo, *key)
        if tc.is_selected(sel[key], r['scaling_value'], json.loads(r['non_scaling_params_json'])):
            data = os.path.join(a.trace_root, r['data_path'] or os.path.join('data', r['trace_id']))
            jobs.append((r['benchmark'], r['scaling_value'], os.path.join(data, 'traces'),
                         r['size_s0'] or 0))
    con.close()
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--trace-root', default=tc.DEFAULT_TRACE_ROOT)
    ap.add_argument('--traceg', help='count the .traceg files below this directory instead')
    ap.add_argument('--max-s0-gb', type=float, default=0.5,
                    help='skip traces with more raw text than this; 0: no limit (default: %(default)s)')
    ap.add_argument('--jobs', type=int, default=16)
    a = ap.parse_args()
    repo = os.path.dirname(HERE)
    dsm = os.path.join(repo, 'scripts', '.build', 'accel-sim', 'util', 'tracer_nvbit', 'others',
                       'traceDsm_tool', 'traceDsm')

    if a.traceg:
        dsm = None
        jobs = [(os.path.basename(d.rstrip('/')), '', d, 0) for d, _, fs in os.walk(a.traceg)
                if any(f.endswith('.traceg') for f in fs)]
        skipped, tmp_root = [], None
    else:
        if not os.path.isfile(dsm):
            raise SystemExit('no traceDsm at %s; run `simulation_run.py setup` first' % dsm)
        jobs = selected(a, repo)
        skipped = [j for j in jobs if a.max_s0_gb and j[3] > a.max_s0_gb * 1e9]
        jobs = [j for j in jobs if j not in skipped]
        tmp_root = a.trace_root
    jobs.sort(key=lambda j: -j[3])
    print('%d configurations to count, %d skipped as too large' % (len(jobs), len(skipped)), flush=True)

    t0, rows, all_bars, errors = time.time(), [], collections.defaultdict(collections.Counter), []
    tmp = tempfile.mkdtemp(prefix='edge_cases_', dir=tmp_root)
    try:
        counter = os.path.join(tmp, 'counter')
        with open(counter + '.cpp', 'w') as f:
            f.write(COUNTER)
        subprocess.run(['c++', '-O2', '-std=c++11', '-o', counter, counter + '.cpp'], check=True)
        with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
            futs = {pool.submit(count_config, counter, dsm, j[2], tmp): j for j in jobs}
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                j = futs[fut]
                try:
                    total, bars = fut.result()
                    rows.append((j[0], j[1], total))
                    all_bars[j[0]].update(bars)
                except Exception as e:
                    errors.append('%s %s: %s' % (j[0], j[1], e))
                if i % 50 == 0 or i == len(jobs):
                    print('[%d/%d] %.0f s' % (i, len(jobs), time.time() - t0), flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    logs = os.path.join(repo, 'scripts', 'logs_simulation')
    os.makedirs(logs, exist_ok=True)
    out = os.path.join(logs, 'trace_edge_cases.csv')
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['benchmark', 'scaling_value'] + COLS)
        w.writerows([b, v] + [t[c] for c in COLS] for b, v, t in sorted(rows, key=lambda r: r[:2]))

    by, total = collections.defaultdict(collections.Counter), collections.Counter()
    for b, _, t in rows:
        by[b].update(t)
        total.update(t)
    print('\nTOTAL  ' + '  '.join('%s=%d' % (c, total[c]) for c in COLS))
    for col, base in (('mask0', 'mem'), ('far_delta', 'mem'), ('st_hole', 'st_lines'),
                      ('st_hole_full', 'st_lines'), ('ld_hole', 'ld_lines'),
                      ('bar_uneven', 'bar_blocks'), ('bad_lines', 'mem')):
        hit = sorted(((t[col] / max(t[base], 1), b, t[col]) for b, t in by.items() if t[col]), reverse=True)
        configs = sum(1 for r in rows if r[2][col])
        print('\n%s: %d benchmarks, %d configurations' % (col, len(hit), configs))
        for share, b, n in hit[:12]:
            print('  %-32s %12d  %6.2f%% of %s' % (b, n, 100 * share, base))
    print('\nBarrier instructions (opcode and operands as traced):')
    forms = collections.defaultdict(lambda: [0, set()])
    for b, c in all_bars.items():
        for text, n in c.items():
            forms[text][0] += n
            forms[text][1].add(b)
    for text, (n, bs) in sorted(forms.items(), key=lambda x: -x[1][0])[:30]:
        print('  %12d  %-45s %d benchmarks: %s' % (n, text[:45], len(bs), ', '.join(sorted(bs)[:4])))
    if skipped:
        print('\nskipped (raw trace too large): %s'
              % ', '.join(sorted(set('%s(%d)' % (b, sum(1 for s in skipped if s[0] == b))
                                     for b in set(s[0] for s in skipped)))))
    for e in errors:
        print('ERROR ' + e)
    print('\n%d counted, %d errors, %.0f s; per configuration: %s' % (len(rows), len(errors), time.time() - t0, out))
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
