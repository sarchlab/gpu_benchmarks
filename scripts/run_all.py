#!/usr/bin/env python3
"""Run the whole H100 pipeline: compile, profile, trace, simulate, report.

  python3 scripts/run_all.py check   # a few minutes: compile everything, run one small
                                     # configuration of every benchmark that has new ones
  python3 scripts/run_all.py run     # everything (hours; in tmux)
  python3 scripts/run_all.py run --from trace    # start at a later step

What runs is decided by each benchmark's params_selected.json (tiers 1-5). Every step
resumes: finished profiles and traces are kept, so only new configurations are measured;
a new mgpusim commit simulates everything again. After Ctrl-C or a crash run the same
command again. A step that reports failed configurations does not stop the next one; the
summary at the end lists the exit codes.

Steps of run:
  compile   gpubench and the benchmarks
  profile   event, nsys and ncu times, 3 repetitions, into the ground-truth database
            (a copy of it is made first)
  tensor    tensor_throughput over its full sweep with nsys, into tensor_h100.db; it is
            for calibration and is neither traced nor simulated
  trace     scripts/trace_collect.py run, 1800 s per configuration, timeouts retried
  simulate  scripts/simulation_run.py run
  report    scripts/report.py

Run it in the conda environment that has torch, triton and transformers (tiers 4 and 5).
Log: scripts/logs/run_all_<stamp>.log. Python 3.6+, stdlib only.
"""
import argparse
import datetime as dt
import glob
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import trace_collect as tc  # noqa: E402

GT_DB = os.path.join(REPO, tc.DEFAULT_GUIDANCE_DB)
TENSOR_DB = os.path.join(os.path.dirname(GT_DB), 'tensor_h100.db')
GPUBENCH = os.path.join(REPO, 'gpubench')
STEPS = ['compile', 'profile', 'tensor', 'trace', 'simulate', 'report']
TIERS = '1,2,3,4,5'


class Log:
    def __init__(self):
        os.makedirs(os.path.join(HERE, 'logs'), exist_ok=True)
        self.path = os.path.join(HERE, 'logs', 'run_all_%s.log' % dt.datetime.now().strftime('%Y%m%d_%H%M%S'))
        self.f = open(self.path, 'a')

    def say(self, text):
        line = '[%s] %s' % (tc.now_str(), text)
        print(line, flush=True)
        self.f.write(line + '\n')
        self.f.flush()

    def run(self, cmd, quiet=False):
        """Run cmd in the repository, copying its output to the log; returns (exit code, output)."""
        self.f.write('$ %s\n' % ' '.join(cmd))
        p = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             universal_newlines=True, errors='replace')
        tail = []
        try:
            for line in p.stdout:
                self.f.write(line)
                if not quiet:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                tail = (tail + [line])[-400:]
            return p.wait(), ''.join(tail)
        except KeyboardInterrupt:
            # Ctrl-C also reached the child, which finishes or saves its current work;
            # keep reading, or it would block on a full pipe.
            for line in p.stdout:
                self.f.write(line)
                sys.stdout.write(line)
            p.wait()
            raise
        finally:
            self.f.flush()


def selected():
    """[(tier, benchmark, scaling name, values in order)] of every selected benchmark."""
    out = []
    for path in sorted(glob.glob(os.path.join(REPO, 'tier[1-5]', '*', '**', tc.SELECTION_FILE), recursive=True)):
        with open(path) as f:
            doc = json.load(f)
        tier, bench = int(doc['tier']), doc['benchmark']
        if os.path.dirname(path) != tc.bench_dir(REPO, tier, bench):
            continue  # the hip/ variant
        with open(os.path.join(os.path.dirname(path), 'params.json')) as f:
            platforms = json.load(f).get('platforms')
        if platforms and tc.PLATFORM not in platforms:
            continue
        if tc.load_selection(REPO, tier, bench):
            out.append((tier, bench, doc['scaling_param']['name'],
                        [tc.fmt_value(v) for v in doc['scaling_param']['values']]))
    return out


def measured(warmup='false'):
    """{(benchmark, scaling value)} with a successful profiler run in the ground-truth database."""
    if not os.path.isfile(GT_DB):
        return set()
    con = sqlite3.connect('file:%s?mode=ro' % GT_DB, uri=True)
    rows = con.execute("SELECT DISTINCT tier, benchmark, scaling_param_name, scaling_param_value,"
                       " non_scaling_params_json FROM runs WHERE status IN ('ok', 'no_data')").fetchall()
    con.close()
    timing = tc.TimingFilter(GT_DB, warmup)
    return {(b, tc.fmt_value(v)) for t, b, sp, v, ns in rows
            if timing.accepts(tc.Config(t, b, sp, v, json.loads(ns or '{}')))}


def compile_all(log):
    rc, _ = log.run(['go', 'build', '-o', 'gpubench', './cmd/gpubench'])
    if rc:
        sys.exit('cannot build gpubench')
    failed = []
    todo = [(t, b) for t, b, _, _ in selected() if t <= 3 or b == 'babelstream'] + [(1, 'tensor_throughput')]
    for tier, bench in todo:
        rc, _ = log.run([GPUBENCH, 'compile', '--tier', str(tier), '--benchmark', bench,
                         '--platform', tc.PLATFORM], quiet=True)
        if rc:
            failed.append(bench)
            log.say('compile FAILED: tier%d/%s' % (tier, bench))
    log.say('compiled %d of %d benchmarks' % (len(todo) - len(failed), len(todo)))
    return failed


def check(log, warmup='false'):
    """Compile, then run one small configuration of every benchmark that has new ones."""
    failed = compile_all(log)
    done = measured(warmup)
    db = os.path.join(HERE, 'tmp', 'run_all_check.db')
    os.makedirs(os.path.dirname(db), exist_ok=True)
    if os.path.exists(db):
        os.remove(db)
    base = [GPUBENCH, 'run', '--platform', tc.PLATFORM, '--reps', '1', '--timeout', '300', '--db', db]
    base += ['--vector-add-warmup', warmup]
    runs = []
    for tier, bench, _, values in selected():
        new = [v for v in values if (bench, v) not in done]
        if new:
            log.say('new: tier%d %-28s %d of %d configurations' % (tier, bench, len(new), len(values)))
            runs.append((bench, ['--tier', str(tier), '--benchmark', bench, '--params-file', tc.SELECTION_FILE,
                                 '--scaling-values', new[0]]))
    with open(os.path.join(tc.bench_dir(REPO, 1, 'tensor_throughput'), 'params.json')) as f:
        ops = next(p['values'] for p in json.load(f)['non_scaling_params'] if p['name'] == 'op')
    for op in ops:
        runs.append(('tensor_throughput ' + op,
                     ['--tier', '1', '--benchmark', 'tensor_throughput', '--param', 'op=' + op,
                      '--param', 'threads_per_block=256', '--scaling-values', '256']))
    for name, args in runs:
        if name.split()[0] in failed:
            continue
        rc, out = log.run(base + args, quiet=True)
        log.say('%s %s' % ('ok    ' if rc == 0 else 'FAILED', name))
        if rc:
            failed.append(name)
            print(out[-1500:], flush=True)
    log.say('check: %s' % ('all passed' if not failed else 'FAILED: ' + ', '.join(failed)))
    log.say('log: %s' % log.path)
    return 1 if failed else 0


def commands(step, warmup='false'):
    timing = ['--vector-add-warmup', warmup]
    py = sys.executable or 'python3'
    return {
        'profile': [GPUBENCH, 'run', '--platform', tc.PLATFORM, '--params-file', tc.SELECTION_FILE, '--reps', '3',
                    '--profilers', 'event,nsys,ncu', '--timeout', '300', '--db', GT_DB, '--resume',
                    '--continue-on-error'] + timing,
        'tensor': [GPUBENCH, 'run', '--platform', tc.PLATFORM, '--tier', '1', '--benchmark', 'tensor_throughput',
                   '--reps', '3', '--profilers', 'nsys', '--db', TENSOR_DB, '--resume', '--continue-on-error'] + timing,
        'trace': [py, os.path.join('scripts', 'trace_collect.py'), 'run', '--tiers', TIERS, '--timeout', '1800',
                  '--retry-timeouts'] + timing,
        'simulate': [py, os.path.join('scripts', 'simulation_run.py'), 'run', '--tiers', TIERS],
        'report': [py, os.path.join('scripts', 'report.py')] + timing,
    }[step]


def run(log, first, warmup='false'):
    t0 = time.time()
    results = []
    try:
        for step in STEPS[STEPS.index(first):]:
            log.say('===== %s' % step)
            t = time.time()
            if step == 'compile':
                rc = 1 if compile_all(log) else 0
            else:
                if step == 'profile' and os.path.isfile(GT_DB):
                    shutil.copy2(GT_DB, GT_DB + '.before_' + dt.datetime.now().strftime('%Y%m%d_%H%M%S'))
                rc, _ = log.run(commands(step, warmup))
            results.append((step, rc, time.time() - t))
            log.say('===== %s finished, exit code %d, %s' % (step, rc, tc.hms(time.time() - t)))
    except KeyboardInterrupt:
        log.say('interrupted; run the same command again to resume')
        return 130
    for step, rc, sec in results:
        log.say('  %-9s %-28s %s' % (step, 'ok' if rc == 0 else 'exit code %d (see the log)' % rc, tc.hms(sec)))
    log.say('total %s, log: %s' % (tc.hms(time.time() - t0), log.path))
    return 1 if any(rc for _, rc, _ in results) else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split('\n', 2)[2])
    ap.add_argument('mode', choices=['check', 'run'])
    tc.add_warmup_argument(ap, default='false')
    ap.add_argument('--from', dest='first', choices=STEPS, default=STEPS[0], help='run: first step')
    a = ap.parse_args()
    log = Log()
    return check(log, a.vector_add_warmup) if a.mode == 'check' else run(log, a.first, a.vector_add_warmup)


if __name__ == '__main__':
    sys.exit(main())
