#!/usr/bin/env python3
"""Check actual Make rebuild decisions without requiring either GPU compiler."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import os


def check(repo):
    headers = [Path('common_hip') / n for n in
               ('bench_timing.h', 'bench_warmup.h', 'hip_cuda_compat.h')]
    makefiles = sorted([*repo.glob('tier1/*/hip/Makefile'), *repo.glob('tier2/*/hip/Makefile')])
    if not makefiles:
        raise RuntimeError('No Tier 1/2 Makefiles found')
    targets = []
    for makefile in makefiles:
        text = makefile.read_text()
        match = re.search(r'^TARGET\s*:=\s*(\S+)\s*$', text, re.M)
        if not match:
            raise RuntimeError('Missing production target: ' + str(makefile))
        directory = makefile.parent.relative_to(repo)
        # A manifest may restrict the benchmark to some platforms; elsewhere
        # its Makefile builds nothing, so nothing there is ever out of date.
        manifest = json.loads((makefile.parent / 'params.json').read_text())
        supported = manifest.get('platforms', ['cuda', 'rocm'])
        targets.append((directory, match[1], supported))
        if re.search(r'^bench_output_test:', text, re.M):
            targets.append((directory, 'bench_output_test', supported))
    results = []
    with tempfile.TemporaryDirectory(prefix='gpubench-header-deps-') as tmp:
        # Resolved (macOS temporary directories are symlinks), so that the
        # paths Make lists below can be confined to it.
        tree = Path(tmp).resolve()
        # Copy only inputs needed to evaluate the real Makefiles. Artifacts
        # below are timestamp fixtures; no recipe or compiler is executed.
        for directory in ('tier1', 'tier2', 'tests', 'common_hip'):
            for source in (repo / directory).rglob('*'):
                if source.is_file() and (source.name in ('Makefile', 'params.json') or
                                        source.suffix in ('.inc', '.hip', '.h', '.cpp', '.S', '.mk', '.py')):
                    dest = tree / source.relative_to(repo)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, dest)
                    os.utime(dest, (1600000000, 1600000000))
        for directory, target, _ in targets:
            artifact = tree / directory / target
            artifact.write_text('Timestamp fixture, not a compiled executable.\n')
            os.utime(artifact, (1600000010, 1600000010))

        # Some executables embed code objects that Make builds as targets of
        # their own. By convention such a Makefile lists them in HSACOS and the
        # host objects that embed them in BLOBS. GENERATED_INPUTS can list
        # intermediate files needed before linking those targets. Keep their
        # timestamps between the source inputs and the code objects.
        # Make prints the lists while it reads the listing, so no shell sees
        # them, and it expands only a list the Makefile itself defines (origin
        # "file"): a value from the environment or the command line is Make
        # text from elsewhere and is never expanded here.
        fixture_times = {'GENERATED_INPUTS': 1600000003, 'HSACOS': 1600000005,
                         'BLOBS': 1600000007, 'HOST_BINARIES': 1600000007}
        listing = tree / 'code_objects.mk'
        listing.write_text(''.join(
            '$(info {0} $(if $(filter file,$(origin {0})),$({0})))\n'.format(variable)
            for variable in fixture_times) + 'code-objects: ;\n')
        code_objects = []
        for directory, target, supported in targets:
            if target == 'bench_output_test':
                continue
            command = ['make', '-s', '-C', str(tree / directory), '-f', 'Makefile',
                       '-f', str(listing), 'PLATFORM=rocm', 'code-objects']
            proc = subprocess.run(command, capture_output=True, text=True)
            listed = dict(re.findall(r'^(' + '|'.join(fixture_times) + r')\b(.*)$', proc.stdout, re.M))
            if proc.returncode or listed.keys() != fixture_times.keys():
                raise RuntimeError('Make listing failed: ' + ' '.join(command) +
                                   '\n' + proc.stdout + proc.stderr)
            # A Makefile may list any path. Fixtures stay in its copied directory.
            home = tree / directory
            for variable, mtime in fixture_times.items():
                for name in listed[variable].split():
                    fixture = (home / name).resolve()
                    if home not in fixture.parents:
                        raise RuntimeError('{} of {} lists {!r}, which is outside that directory'
                                           .format(variable, directory / 'Makefile', name))
                    fixture.touch()
                    os.utime(fixture, (mtime, mtime))
                    if variable == 'HSACOS':
                        code_objects.append((fixture, (directory, target, supported)))

        def query(phase, changed, expected, selected=targets):
            for directory, target, supported in selected:
                for platform in ('cuda', 'rocm'):
                    wanted = expected if platform in supported else 0
                    if (changed == Path('common_hip/bench_timing.h') and
                            'vector_bandwidth/benchmark.mk' in (tree / directory / 'Makefile').read_text() and
                            'bench_timing.h' not in (tree / 'common_hip/vector_bandwidth/runner.hip').read_text()):
                        # Trace-based hosts derive timings outside the HIP executable.
                        wanted = 0
                    if (target == 'strided_read' and
                            changed == Path('common_hip/bench_warmup.h') and
                            'bench_warmup.h' not in (tree / directory / 'Makefile').read_text()):
                        wanted = 0
                    command = ['make', '-q', '-C', str(tree / directory),
                               'PLATFORM=' + platform, target]
                    proc = subprocess.run(command, capture_output=True, text=True)
                    if proc.returncode not in (0, 1):
                        raise RuntimeError('Make query failed: ' + ' '.join(command) +
                                           '\n' + proc.stdout + proc.stderr)
                    results.append(dict(phase=phase, header=str(changed or ''),
                                        directory=str(directory), target=target,
                                        platform=platform, expected=wanted,
                                        actual=proc.returncode, passed=proc.returncode == wanted))
        query('unchanged', None, 0)
        for header in headers:
            if not (tree / header).is_file():
                raise RuntimeError('Missing header: ' + str(header))
            os.utime(tree / header, (1600000020, 1600000020))
            query('header changed', header, 1)
            os.utime(tree / header, (1600000000, 1600000000))
        query('restored', None, 0)
        for code_object, target in code_objects:
            code_object.unlink()
            # HIP assembly objects are ROCm-only. The legacy nvcc build
            # of atomic_operations does not link an AMD code object.
            directory, name, supported = target
            rocm_only = [p for p in supported if p == 'rocm']
            query('code object missing', code_object.relative_to(tree), 1,
                  [(directory, name, rocm_only)])
            code_object.touch()
            os.utime(code_object, (1600000005, 1600000005))
    return dict(benchmarks=len(makefiles), targets=len(targets), results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    report = check(args.repo.resolve())
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + '\n')
    failed = [r for r in report['results'] if not r['passed']]
    for case in failed[:10]:
        print('FAIL:', case)
    if len(failed) > 10:
        print('Additional failed decisions:', len(failed)-10)
    print('{}: {} benchmarks, {} targets, {} make queries, {} failed'.format(
        'FAIL' if failed else 'PASS', report['benchmarks'], report['targets'],
        len(report['results']), len(failed)))
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
