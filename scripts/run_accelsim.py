#!/usr/bin/env python3
"""Simulate the collected traces with Accel-Sim 2.0, for comparison with MGPUSim.

The counterpart of simulation_run.py: the same traces (index.db), the same
selected configurations (params_selected.json, SIM_EXCLUDED), the same time
limit, memory guard and resume rules. Accel-Sim reads the .tracez files as they
are, so nothing is expanded.

Accel-Sim lives in its own checkout (default ~/workspace/accel-sim-framework).
`setup` clones it if needed and pins three repositories, because Accel-Sim's own
setup script takes the newest GPGPU-Sim:
  accel-sim-framework           the commit that also collected the traces
  gpu-simulator/gpgpu-sim       GPGPU-Sim dev of the same day
  gpu-simulator/extern/pybind11 only so that cmake configures
It then builds accel-sim.out and copies it to scripts/.build/accelsim.out.

Hardware configurations (--config):
  pcie    default. Accel-Sim's SM90_H100 adapted to the H100 PCIe that the
          ground truth was measured on: see PCIE_CHANGES. Latencies and
          everything else stay as shipped.
  stock   SM90_H100 as shipped: an H100 SXM (132 SMs, 1980 MHz).
Both run with -gpgpu_runtime_stat 1000000000:0. The shipped value writes 11,000
counters to a file every 500 cycles; this only turns that sampling off and does
not change the simulated cycles.

Results: scripts/logs_accelsim/accelsim.db, table `sims` as in simulation.db
(num_insts counts warp instructions there too) plus thread_insts. One row per
(trace_id, sim_version); sim_version is
<accel-sim>+<gpgpu-sim>/<config>-<hash of the configuration files>, so a changed
configuration starts afresh. sim_cycles is the sum over the kernel launches and
sim_time_us uses the core clock of the configuration. sim_sec is the wall time
of the simulator including reading the trace; compare it with
convert_sec + sim_sec of simulation.db. Every run ends by exporting the rows of
its sim_version to scripts/logs_accelsim/<stamp>_<config>.db.

Usage (from the repo root on the server):
  python3 scripts/run_accelsim.py setup    # clone, pin and build (needs bison, flex)
  python3 scripts/run_accelsim.py demo     # smallest trace of every benchmark
  python3 scripts/run_accelsim.py run      # the selected configurations (in tmux)
  python3 scripts/run_accelsim.py run --config stock
  python3 scripts/run_accelsim.py stats

Python 3.6+, stdlib only.
"""
import argparse
import hashlib
import json
import os
import re
import resource
import shutil
import socket
import sqlite3
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import simulation_run as sr  # noqa: E402
import trace_collect as tc  # noqa: E402

DEFAULT_ACCELSIM = os.path.expanduser('~/workspace/accel-sim-framework')
# (path in the checkout, repository, commit)
PINS = (
    ('', tc.ACCEL_SIM_URL, tc.ACCEL_SIM_COMMIT),
    ('gpu-simulator/gpgpu-sim', 'https://github.com/accel-sim/gpgpu-sim_distribution.git',
     '4195dd4f229cbf03f4f38c49139ae94d01d23f03'),            # dev, 2026-10-27
    ('gpu-simulator/extern/pybind11', 'https://github.com/pybind/pybind11.git', 'v2.13.6'),
)
GPU_CFG = 'gpu-simulator/gpgpu-sim/configs/tested-cfgs/SM90_H100/gpgpusim.config'
ICNT_CFG = 'gpu-simulator/gpgpu-sim/configs/tested-cfgs/SM90_H100/config_hopper_islip.icnt'
TRACE_CFG = 'gpu-simulator/configs/tested-cfgs/SM90_H100/trace.config'
# H100 SXM -> H100 PCIe: (file, shipped line, new line)
PCIE_CHANGES = (
    (GPU_CFG, '-gpgpu_n_clusters 132', '-gpgpu_n_clusters 114'),
    # core 1755 MHz, interconnect and L2 at twice the core clock as shipped; DRAM
    # scaled by the ratio of the peak bandwidths, 2.04 / 3.35 TB/s
    (GPU_CFG, '-gpgpu_clock_domains 1980:3960:3960:3106',
     '-gpgpu_clock_domains 1755:3510:3510:1891'),
    # one network port per SM and per L2 slice: 114 + 40 x 2
    (ICNT_CFG, 'k = 212;', 'k = 194;'),
)
CONFIGS = {'pcie': ('H100-PCIe', PCIE_CHANGES), 'stock': ('H100-SXM', ())}
NO_SAMPLING = ['-gpgpu_runtime_stat', '1000000000:0']
KEEP_OUTPUT = 20000           # characters of simulator output kept per configuration


def limits():
    os.setpgrp()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))   # a failed assertion aborts


def parse_output(path):
    """Per-launch results from the simulator's output, read line by line."""
    pats = (
        ('name', re.compile(r'^launching kernel name: (.*) uid: \d+ cuda_stream_id: ')),
        ('cycles', re.compile(r'^gpu_sim_cycle = (\d+)')),
        ('total', re.compile(r'^gpu_tot_sim_cycle = (\d+)')),
        ('threads', re.compile(r'^gpu_tot_sim_insn = (\d+)')),
        ('warps', re.compile(r'^gpgpu_n_tot_w_icount = (\d+)')),
    )
    got = {'name': [], 'cycles': [], 'total': [], 'threads': [], 'warps': []}
    exited, stopped = False, False
    with open(path, errors='replace') as f:
        for line in f:
            if line.startswith(('launching kernel', 'gpu_', 'gpgpu_n_tot_w')):
                for key, pat in pats:
                    m = pat.match(line)
                    if m:
                        got[key].append(m.group(1) if key == 'name' else int(m.group(1)))
                        break
            elif line.startswith('GPGPU-Sim: '):
                exited |= '*** exit detected ***' in line
                stopped |= 'break due to reaching the maximum' in line
    return got, exited, stopped


def why_failed(text):
    """The lines that say what went wrong, from the end of the output."""
    pat = re.compile(r'assert|error|deadlock|abort|undefined|unsupported|terminate|cannot', re.I)
    hits = [x for x in text.splitlines() if pat.search(x) and '=' not in x[:40]]
    return sr.one_line('\n'.join(hits[-4:]) or text[-400:], 1200)


class AccelSim(sr.Simulator):
    schema = sr.SCHEMA.replace(
        '    PRIMARY KEY (trace_id, sim_version)',
        '    thread_insts            INTEGER,         -- instructions summed over active lanes\n'
        '    PRIMARY KEY (trace_id, sim_version)')

    def __init__(self, a, mode, config):
        self.a, self.mode, self.config = a, mode, config
        self.device, self.changes = CONFIGS[config]
        self.repo = a.repo
        self.logs = os.path.join(self.repo, 'scripts', 'logs_accelsim')
        os.makedirs(self.logs, exist_ok=True)
        self.build = os.path.join(self.repo, 'scripts', '.build')
        self.sim_bin = os.path.join(self.build, 'accelsim.out')
        self.stamp_path = os.path.join(self.build, 'accelsim.json')
        self.trace_root = os.path.abspath(a.trace_root)
        self.index_path = os.path.join(self.trace_root, 'index.db')
        self.db_path = os.path.join(self.logs, 'demo' if mode == 'demo' else '', 'accelsim.db')
        self.staging = os.path.join(self.trace_root, 'accelsim_staging_%s_%s' % (mode, config))
        self.stamp = sr.dt.datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + config
        tag = '%s_%s' % (self.stamp, mode)
        self.log_path = os.path.join(self.logs, tag + '.log')
        self.csv_path = os.path.join(self.logs, tag + '.csv')
        self.simlog_path = os.path.join(self.logs, tag + '.sim.log')
        self.snapshot_path = os.path.join(self.logs, self.stamp + ('_demo' if mode == 'demo' else '') + '.db')
        self.log_f = open(self.log_path, 'a')
        self.stop_event = threading.Event()
        self.version = None
        self.branch = 'accel-sim'
        self.host = socket.gethostname()

    def describe(self):
        return 'accel-sim %s, simulator %s, device %s' % (self.version, self.sim_bin, self.device)

    # ── setup ─────────────────────────────────────────────────────────────
    def step(self, cmd, cwd=None, env=None):
        self.say('$ ' + ' '.join(cmd))
        p = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True, errors='replace')
        self.log_f.write(p.stdout)
        self.log_f.flush()
        if p.returncode != 0:
            raise SystemExit('%s\nsetup failed (exit %d); full output in %s'
                             % (p.stdout[-4000:], p.returncode, self.log_path))
        return p.stdout

    def pin(self, path, url, commit):
        """Clone url into path if it is missing, then check out commit."""
        if not os.path.isdir(os.path.join(path, '.git')):
            if os.path.isdir(path) and os.listdir(path):
                raise SystemExit('%s exists but is not a git checkout' % path)
            self.step(['git', 'clone', '-q', url, path])
        head = self.head(path)
        rc, want = self.sh(['git', '-C', path, 'rev-parse', '-q', '--verify', commit + '^{commit}'])
        if rc == 0 and head == want.strip():
            return head
        if self.dirty(path):
            raise SystemExit('%s is not at %s and has local changes; not touching it' % (path, commit))
        if rc != 0:
            self.step(['git', '-C', path, 'fetch', '-q', '--tags', 'origin'])
        self.step(['git', '-C', path, 'checkout', '-q', commit])
        return self.head(path)

    def head(self, path):
        rc, out = self.sh(['git', '-C', path, 'rev-parse', 'HEAD'])
        if rc != 0:
            raise SystemExit('cannot read the git checkout at %s:\n%s' % (path, out))
        return out.strip()

    def dirty(self, path):
        return bool(self.sh(['git', '-C', path, 'status', '--porcelain', '--untracked-files=no'])[1].strip())

    def setup(self):
        root = self.a.accelsim
        missing = [t for t in ('git', 'g++', 'cmake', 'bison', 'flex') if shutil.which(t) is None]
        if missing:
            raise SystemExit('not installed: %s (sudo apt-get install bison flex)' % ', '.join(missing))
        cuda = os.environ.get('CUDA_INSTALL_PATH') or '/usr/local/cuda'
        if not os.path.isfile(os.path.join(cuda, 'bin', 'nvcc')):
            raise SystemExit('no nvcc under CUDA_INSTALL_PATH=%s' % cuda)
        heads = [self.pin(os.path.join(root, sub) if sub else root, url, commit)
                 for sub, url, commit in PINS]
        # cmake also looks for libraries next to the PATH entries. Without conda and
        # nsight there it finds the system python, zlib and zstd; bison and flex may
        # still come from conda.
        env = dict((k, v) for k, v in os.environ.items()
                   if not k.startswith(('GPGPUSIM_', 'ACCELSIM_', 'CONDA_')) and k != 'PS1')
        env['CUDA_INSTALL_PATH'] = cuda.rstrip('/')
        env['PATH'] = os.pathsep.join(p for p in os.environ['PATH'].split(os.pathsep)
                                      if p and 'conda' not in p and 'nsight' not in p)
        gs = os.path.join(root, 'gpu-simulator')
        out = os.path.join(gs, 'build')
        # The build asks for OpenGL and links -lGL, but calls it only with OPENGL_SUPPORT,
        # which is off. An empty archive satisfies both without a system libGL.so.
        stub = os.path.join(self.build, 'accelsim_stub')
        os.makedirs(stub, exist_ok=True)
        with open(os.path.join(stub, 'libGL.a'), 'wb') as f:
            f.write(b'!<arch>\n')
        env['LIBRARY_PATH'] = os.pathsep.join(p for p in (stub, env.get('LIBRARY_PATH')) if p)
        defs = ['-DBISON_EXECUTABLE=' + shutil.which('bison'), '-DFLEX_EXECUTABLE=' + shutil.which('flex'),
                '-DOPENGL_gl_LIBRARY=' + os.path.join(stub, 'libGL.a')]
        for var, lib in (('ZLIB_LIBRARY', 'libz.so'), ('ZSTD_LIB', 'libzstd.so')):
            path = self.sh(['g++', '-print-file-name=' + lib])[1].strip()
            if os.path.isabs(path):     # g++ prints the bare name when it has no such library
                defs.append('-D%s=%s' % (var, os.path.realpath(path)))
        cache = os.path.join(out, 'CMakeCache.txt')     # may hold paths of an earlier attempt
        if os.path.exists(cache):
            os.remove(cache)
        script = ('gs=$1 out=$2 jobs=$3; shift 3; defs=("$@"); set --\n'
                  'source "$gs/setup_environment.sh" || exit 1\n'
                  'cmake -S "$gs" -B "$out" "${defs[@]}" || exit 1\n'
                  'cmake --build "$out" --target accel-sim.out -j "$jobs"\n')
        self.step(['bash', '-c', script, 'build', gs, out, str(min(32, os.cpu_count() or 8))] + defs,
                  env=env)
        built = os.path.join(out, 'accel-sim.out')
        if not os.path.isfile(built):
            raise SystemExit('the build left no %s; full output in %s' % (built, self.log_path))
        os.makedirs(self.build, exist_ok=True)
        shutil.copy2(built, self.sim_bin + '.new')
        os.replace(self.sim_bin + '.new', self.sim_bin)     # a running copy keeps its file
        dirty = any(self.dirty(os.path.join(root, sub) if sub else root) for sub, _, _ in PINS[:2])
        with open(self.stamp_path, 'w') as f:
            json.dump({'accelsim': heads[0], 'gpgpusim': heads[1], 'dirty': dirty}, f)

    def load(self):
        """Read what setup built and write this configuration's files."""
        if not (os.path.isfile(self.sim_bin) and os.path.isfile(self.stamp_path)):
            raise SystemExit('Accel-Sim is not built; run `python3 scripts/run_accelsim.py setup` first')
        with open(self.stamp_path) as f:
            built = json.load(f)
        texts, digest = {}, hashlib.sha1()
        for name in (GPU_CFG, ICNT_CFG, TRACE_CFG):
            with open(os.path.join(self.a.accelsim, name)) as f:
                texts[name] = f.read()
        for name, old, new in self.changes:
            if texts[name].count(old) != 1:
                raise SystemExit('%s: expected one line %r' % (name, old))
            texts[name] = texts[name].replace(old, new)
        self.cfg_dir = os.path.join(self.build, 'accelsim_config', self.config)
        os.makedirs(self.cfg_dir, exist_ok=True)
        for name in sorted(texts):
            digest.update(texts[name].encode())
            with open(os.path.join(self.cfg_dir, os.path.basename(name)), 'w') as f:
                f.write(texts[name])
        clock = re.search(r'^-gpgpu_clock_domains ([\d.]+):', texts[GPU_CFG], re.M)
        self.core_mhz = float(clock.group(1))
        self.version = '%s+%s%s/%s-%s' % (built['accelsim'][:8], built['gpgpusim'][:8],
                                         '-dirty' if built['dirty'] else '', self.config,
                                         digest.hexdigest()[:6])
        self.gb_commit = self.head(self.repo)[:12]

    # ── one configuration (runs in a worker thread) ───────────────────────
    def simulate(self, job):
        src = os.path.join(self.trace_root, job.data_path, 'traces')
        work = os.path.join(self.staging, job.trace_id)
        shutil.rmtree(work, ignore_errors=True)
        try:
            klist = os.path.join(src, 'kernelslist.g')
            if not os.path.isfile(klist):
                return 'error', {}, 'no kernelslist.g in %s' % src, ''
            with open(klist) as f:
                names = [x.strip() for x in f if x.startswith('kernel')]
            launches = []
            for name in names:
                m = re.search(r'^-kernel name = (.+)$', sr.tracez_header(os.path.join(src, name)), re.M)
                launches.append(m.group(1).strip() if m else name)
            os.makedirs(work)
            # -inter_config_file is relative to the working directory
            for name in os.listdir(self.cfg_dir):
                shutil.copy(os.path.join(self.cfg_dir, name), work)
            cmd = [self.sim_bin, '-trace', klist, '-config', os.path.basename(GPU_CFG),
                   '-config', os.path.basename(TRACE_CFG)] + NO_SAMPLING
            out_path = os.path.join(work, 'sim.out')
            t0 = time.time()
            with open(out_path, 'w') as of:
                p = subprocess.Popen(cmd, cwd=work, stdout=of, stderr=subprocess.STDOUT, preexec_fn=limits)
                st, rc, rss = sr.wait_child(p, t0 + self.a.timeout, self.stop_event)
            sim_sec = round(time.time() - t0, 1)
            with open(out_path, 'rb') as of:
                of.seek(max(os.path.getsize(out_path) - KEEP_OUTPUT, 0))
                tail = of.read().decode('utf-8', 'replace')
            raw = '$ %s\n...\n%s' % (' '.join(cmd), tail)
            got, exited, stopped = parse_output(out_path)
            fields = {'device': self.device, 'sim_freq_mhz': self.core_mhz, 'convert_sec': 0.0,
                      'sim_sec': sim_sec, 'peak_rss_mb': round(rss, 1), 'stderr_tail': tail[-2000:],
                      'num_kernels': len(got['cycles'])}
            if st != 'done':
                return st, fields, ('timeout after %ds, %d of %d launches done'
                                    % (self.a.timeout, len(got['cycles']), len(launches))
                                    if st == 'timeout' else st), raw
            if rc != 0:
                return 'error', fields, 'simulator exit %d: %s' % (rc, why_failed(tail)), raw
            if stopped or not exited or len(got['cycles']) != len(launches) or \
                    len(got['name']) != len(launches) or not got['total']:
                return 'error', fields, 'incomplete: %d of %d launches in the output%s' % (
                    len(got['cycles']), len(launches), ', cycle limit reached' if stopped else ''), raw
            if sum(got['cycles']) != got['total'][-1]:
                return 'error', fields, 'launch cycles add up to %d, not to the total %d' % (
                    sum(got['cycles']), got['total'][-1]), raw
            times, at = [], 0
            for name, cycles in zip(launches, got['cycles']):
                times.append({'name': name, 'cycles': cycles, 'start_cycle': at, 'end_cycle': at + cycles})
                at += cycles
            fields.update(sim_cycles=at, sim_time_us=round(at / self.core_mhz, 3),
                          num_insts=got['warps'][-1] if got['warps'] else None,
                          thread_insts=got['threads'][-1] if got['threads'] else None,
                          launch_names=launches, kernel_times=times)
            return 'ok', fields, '', raw
        except Exception as e:  # keep the run going; the row says what broke
            return 'error', {}, '%s: %s' % (type(e).__name__, e), ''
        finally:
            shutil.rmtree(work, ignore_errors=True)


def main():
    t_start = time.time()
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split('\n', 2)[2])
    ap.add_argument('mode', choices=['setup', 'demo', 'run', 'stats'])
    ap.add_argument('--config', choices=sorted(CONFIGS), default='pcie',
                    help='hardware configuration (default: %(default)s)')
    ap.add_argument('--accelsim', default=DEFAULT_ACCELSIM, help='Accel-Sim checkout (default: %(default)s)')
    ap.add_argument('--trace-root', default=tc.DEFAULT_TRACE_ROOT,
                    help='holds index.db and data/ (default: %(default)s)')
    ap.add_argument('--jobs', type=int, default=None, help='simulations at once (default: 32, demo 16)')
    ap.add_argument('--timeout', type=int, default=None,
                    help='time limit per configuration, seconds (default: 3600, demo 600)')
    ap.add_argument('--mem-budget-gb', type=int, default=180,
                    help='sum of the memory estimates of running simulations (default: %(default)s)')
    ap.add_argument('--mem-base-gb', type=float, default=5.0,
                    help='memory estimate of a simulation; Accel-Sim reads .tracez files page by '
                         'page and states about 4 GB for any trace (default: %(default)s)')
    ap.add_argument('--mem-per-s0', type=float, default=0.0,
                    help='memory estimate per byte of raw trace S0 (default: %(default)s)')
    ap.add_argument('--min-free-mem-gb', type=int, default=32,
                    help='hold new work below this much available memory (default: %(default)s)')
    ap.add_argument('--min-free-gb', type=int, default=100,
                    help='hold new work below this much free disk on the trace root (default: %(default)s)')
    ap.add_argument('--tiers', default='1,2,3,4,5')
    ap.add_argument('--benchmarks', default='', help='comma-separated subset (default: all)')
    ap.add_argument('--all-params', action='store_true',
                    help='simulate every traced configuration, not only those in params_selected.json')
    ap.add_argument('--force', action='store_true', help='resimulate everything for this sim_version')
    ap.add_argument('--retry-timeouts', action='store_true',
                    help='resimulate only the timed-out configurations (keep ok ones)')
    ap.add_argument('--dry-run', action='store_true', help='print the plan only')
    a = ap.parse_args()
    a.repo = os.path.dirname(HERE)
    a.accelsim = os.path.abspath(os.path.expanduser(a.accelsim))
    a.benchmarks = set(x.strip() for x in a.benchmarks.split(',') if x.strip())
    a.reuse_db = None
    if a.jobs is None:
        a.jobs = 16 if a.mode == 'demo' else 32
    if a.timeout is None:
        a.timeout = 600 if a.mode == 'demo' else 3600
    sim = AccelSim(a, a.mode, a.config)
    if a.mode == 'setup':
        sim.setup()
    sim.load()
    if a.mode == 'setup':
        sim.say('setup done: ' + sim.describe())
        return 0
    if a.mode == 'stats':
        sim.stats(sim.version)
        return 0
    jobs = sim.jobs_from_index()
    if a.mode == 'demo':
        if not a.dry_run:
            shutil.rmtree(os.path.dirname(sim.db_path), ignore_errors=True)
        jobs = sr.demo_pick(jobs)
        sim.say('demo: %d benchmarks, smallest trace of each' % len(jobs))
    finished = sim.run(jobs, force=a.force)
    if a.dry_run:
        return 0
    sim.stats(sim.version, jobs)
    con = sqlite3.connect(sim.db_path)
    r = con.execute("SELECT SUM(sim_cycles)/SUM(sim_sec), SUM(num_insts)/SUM(sim_sec), MAX(peak_rss_mb)"
                    " FROM sims WHERE status='ok' AND sim_version=?", (sim.version,)).fetchone()
    con.close()
    if r and r[0]:
        sim.say('per simulation: %.0f cycles/s, %.0f warp instructions/s, peak memory %.0f MB'
                % (r[0], r[1] or 0, r[2] or 0))
    sim.snapshot(jobs)
    sim.say('log: %s' % sim.log_path)
    sim.say('Wall time: %s (%s)' % (tc.hms(time.time() - t_start), 'finished' if finished else 'interrupted'))
    return 0 if finished else 130


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit('interrupted; rerun the same command to resume')
