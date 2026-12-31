"""CPU protocol tests. No ROCm installation or GPU is needed."""
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT/'common_hip/wave_clock'
sys.path[:0] = [str(TOOL), str(ROOT/'scripts')]
import collect
from reduce import reduce
from export_dispatch_reference import export
import amd_dispatch as amd


class WaveClock(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.objects = self.root/'objects'
        self.objects.mkdir()
        env = patch.dict(os.environ, GPUBENCH_CLOCK_OBJECTS=str(self.objects),
                         GPUBENCH_ARCH='gfx942', GPUBENCH_CLOCK_HOST_TRANSFERS='0')
        env.start()
        self.addCleanup(env.stop)
        self.generator = collect.digest(TOOL/'instrument.py')

    def image(self, name, body):
        sha = hashlib.sha256(body).hexdigest()
        info = dict(generator=self.generator, descriptor=64, arch='gfx942', kernel=name,
                    symbol=name+'.kd', abi='wave-clock-v1', sha256=sha, original_size=20,
                    trailer_offset=32, kernarg_size=64, copy_size=20, alignment=16,
                    wave_log_storage='gpu-coarse', source_sha256=hashlib.sha256(body+b'orig').hexdigest())
        (self.objects / (sha+'.hsaco')).write_bytes(body)
        (self.objects / (sha+'.json')).write_text(json.dumps(info))
        source = info['source_sha256']
        (self.objects / f'{source}-64-{self.generator}.idx').write_text(
            f'{source} 64 gfx942 {self.generator} {sha} 20 20 32 64 16 {name}.kd\n')
        return sha

    def convert(self, directory, events):
        lines = [f'{i} 2 3 64 1 1 64 1 1 {start} {end} {sha} 0 512 gpu-coarse'
                 for i, (start, end, sha) in enumerate(events, 1)]
        (directory/'kernel.trace').write_text('\n'.join([*reversed(lines), f'complete {len(lines)}']))
        path = directory/'clock_kernel_trace.csv'
        collect.convert(directory, self.objects, path, self.generator)
        return path

    def campaign(self, name, series):
        plan = [dict(case=1, benchmark=name, axis='n', x=3, parameters=dict(vector_add_warmup='false'))]
        (self.root/'plan.json').write_text(json.dumps(plan))
        (self.root/'collection.json').write_text(json.dumps(dict(schema_version=1, timer='wave-clock', repetitions=5)))
        runs = []
        for rep in range(1, 6):
            dest = self.root / str(rep)
            dest.mkdir()
            path = self.convert(dest, series(rep))
            runs.append(dict(case=1, rep=rep, status='ok', trace_dir=str(rep), traces=[path.name]))
        (self.root/'runs.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in runs))
        return path

    def test_empty_kernel_queue_and_geometry_on_reduction(self):
        sha = self.image('_Z12empty_kernelv', b'empty')
        with patch.object(collect, 'demangle', return_value={'_Z12empty_kernelv': 'empty_kernel()'}):
            self.campaign('empty_kernel', lambda rep: [(1, 1+rep, sha)])
        case = dict(case=1, benchmark='empty_kernel', axis='num_blocks', x=1,
                    parameters=dict(vector_add_warmup='false', block_size=64, stream_index=4))
        plan = self.root/'plan.json'
        plan.write_text(json.dumps([case]))
        for rep in range(1, 6):
            order = self.root/str(rep)/'queue_order.csv'
            order.write_text(''.join(f'2,{q}\n' for q in [9, 5, 4, 3, 12, 23, 1, 14]))
        reduce(self.root)
        result = json.loads((self.root/'medians.jsonl').read_text())
        self.assertEqual(result['duration_ns'], 30)
        plan.write_text(json.dumps([dict(case, x=2)]))
        with self.assertRaisesRegex(ValueError, 'geometry'):
            reduce(self.root)
        plan.write_text(json.dumps([case]))
        for invalid in ([1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 4, 3], [1, 2, 4, 3, 5, 6, 7, 7]):
            order.write_text(''.join(f'2,{q}\n' for q in invalid))
            with self.assertRaisesRegex(ValueError, 'expected stream'):
                reduce(self.root)

    def test_layout_requires_the_planned_pair_on_one_queue(self):
        name = 'instruction_fetch_layout_512'
        one, other = self.image(name, b'one'), self.image(name, b'other')
        path = self.campaign('instruction_fetch_layout',
                             lambda rep: [(1, 1+rep, one), (20, 40-rep, one)])
        case = dict(case=1, benchmark='instruction_fetch_layout', axis='shift_bytes', x=512,
                    parameters=dict(workgroups=16, waves_per_group=4, launch_count=2,
                                    vector_add_warmup='false'))
        plan = self.root/'plan.json'
        plan.write_text(json.dumps([case]))
        for trace in self.root.glob('*/clock_kernel_trace.csv'):
            trace.write_text(trace.read_text().replace(',64,1,1,64,1,1,', ',4096,1,1,256,1,1,'))
        reduce(self.root)
        rows = [json.loads(line) for line in (self.root/'medians.jsonl').read_text().splitlines()]
        self.assertEqual([(r['launch'], r['duration_ns']) for r in rows], [(1, 30), (2, 170)])
        lines = path.read_text().splitlines(keepends=True)
        for bad in ['', lines[-1].replace(',4096,', ',256,'),
                    lines[-1].replace('2,2,3,', '2,2,4,'),
                    lines[-1].replace(one, other).replace(hashlib.sha256(b'oneorig').hexdigest(),
                                                         hashlib.sha256(b'otherorig').hexdigest())]:
            path.write_text(''.join(lines[:-1]) + bad)
            with self.assertRaisesRegex(ValueError, 'layout dispatch pair'):
                reduce(self.root)
        path.write_text(''.join(lines))
        plan.write_text(json.dumps([dict(case, x=516)]))
        with self.assertRaisesRegex(ValueError, 'layout dispatch pair'):
            reduce(self.root)

    def test_layout_only_accepts_the_requested_vector_add_warmer(self):
        name = 'instruction_fetch_layout'
        target = self.image(name + '_0', b'body')
        fill_name = '__amd_rocclr_fillBufferUnAligned'
        fill = self.image(fill_name, b'fill')
        symbol = '_Z19bench_warmer_kernelPfyi'
        warmer = self.image(symbol, b'warm')
        label = 'bench_warmer_kernel(float*, unsigned long long, int)'

        def events(rep):
            # The observed gfx942 prefix is a fill and four warmers. The number
            # of warmers depends on elapsed time, and a fill need not dispatch.
            init = [(1, 2, fill)] if rep != 1 else []
            warm = [(3 + i*2, 4 + i*2, warmer) for i in range(rep)]
            return init + warm + [(20, 20+rep, target), (30, 40-rep, target)]

        def write(trace, rows):
            with trace.open('w', newline='') as f:
                writer = csv.DictWriter(f, collect.FIELDS)
                writer.writeheader()
                for i, row in enumerate(rows, 1):
                    writer.writerow(dict(row, Dispatch_Id=i))

        with patch.object(collect, 'demangle', return_value={symbol: label}):
            path = self.campaign(name, events)
        for trace in self.root.glob('*/clock_kernel_trace.csv'):
            with trace.open() as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                row['Workgroup_Size_X'] = 256
                row['Grid_Size_X'] = {symbol: 4096 * 256, fill_name: 77824}.get(row['Kernel_Symbol'], 256)
            write(trace, rows)

        plan = self.root/'plan.json'
        params = dict(workgroups=1, waves_per_group=4, launch_count=2, vector_add_warmup='true')
        case = dict(case=1, benchmark=name, axis='shift_bytes', x=0, parameters=params)
        plan.write_text(json.dumps([case]))
        valid = path.read_text()
        reduce(self.root)
        output = [json.loads(row) for row in (self.root/'medians.jsonl').read_text().splitlines()]
        self.assertEqual([(r['launch'], r['duration_ns'], r['object_sha256']) for r in output],
                         [(1, 30, target), (2, 70, target)])
        self.assertEqual(path.read_text(), valid)
        with path.open() as f:
            rows = list(csv.DictReader(f))
        init, warm, pair = rows[0], rows[1], rows[-2:]
        for prefix in ([], [init], [init, init, warm], [warm, init, warm], [warm, init],
                       [pair[0], warm], [dict(warm, Kernel_Name='unexpected_copy()')]):
            write(path, prefix + pair)
            with self.assertRaisesRegex(ValueError, 'layout dispatch pair'):
                reduce(self.root)
        write(path, rows)
        params['vector_add_warmup'] = 'false'
        plan.write_text(json.dumps([case]))
        with self.assertRaisesRegex(ValueError, 'layout dispatch pair'):
            reduce(self.root)

    def test_refuse_previous_generator(self):
        self.generator = 'b'*64
        sha = self.image('step', b'old')
        self.campaign('foo', lambda rep: [(10, 40, sha)])
        with self.assertRaises(ValueError):
            collect.verified_object(self.objects, sha)
        with self.assertRaises(ValueError):
            reduce(self.root)

    def test_repeated_names_and_export(self):
        a, b = self.image('step', b'one'), self.image('step', b'two')
        sig = ['step', 64, 1, 1, 64, 1, 1]
        template = self.root/'template.json.gz'
        series = [dict(benchmark='foo', sample='foo', kind='full', axis='n', parameters={},
                       cases=[dict(case=5, x=3, args=[], launches=[[*sig, 0], [*sig, 0]])])]
        template.write_bytes(gzip.compress(json.dumps(dict(series=series)).encode()))
        path = self.campaign('foo', lambda rep: [(1, 1+rep, a), (100, 200-rep, b)])
        reduce(self.root)
        output = [json.loads(line) for line in (self.root/'medians.jsonl').read_text().splitlines()]
        self.assertEqual([(r['launch'], r['duration_ns']) for r in output], [(1, 30), (2, 970)])
        result = export(self.root, [template])['series'][0]['cases'][0]
        self.assertEqual(result['launches'], [[*sig, 30], [*sig, 970]])
        self.assertEqual([r['object_sha256'] for r in result['replay']], [a, b])
        self.assertEqual(result['replay'][0]['source_sha256'], hashlib.sha256(b'oneorig').hexdigest())
        self.assertEqual(result['replay'][1]['group_segment_size'], 512)
        self.assertEqual(result['replay'][1]['kernarg_storage'], 'gpu-coarse')
        self.assertEqual(result['replay'][1]['wave_log_storage'], 'gpu-coarse')
        with path.open() as f:
            row = next(csv.DictReader(f))
        self.assertNotIn('Start_Timestamp', row)
        with self.assertRaises(ValueError):
            amd.timing(dict(row, End_Timestamp='10'))
        original = path.read_text()
        for invalid in [original.replace(a, b), original.replace('step', 'wrong'),
                        original.replace(row['Source_SHA256'], '0'*64),
                        original.replace('gpu-coarse', 'cpu-fine'),
                        original.replace('Duration_ns', 'Start_Timestamp')]:
            path.write_text(invalid)
            with self.assertRaises(ValueError):
                export(self.root, [template])
            with self.assertRaises(ValueError):
                reduce(self.root)
        path.write_text(original)
        (self.objects / (a+'.hsaco')).write_bytes(b'corrupt')
        with self.assertRaises(ValueError):
            reduce(self.root)

    def test_refuse_legacy_or_mixed_log_placement(self):
        sha = self.image('step', b'one')
        f = self.campaign('foo', lambda rep: [(10, 40, sha)])
        with f.open() as trace:
            row = next(csv.DictReader(trace))
        legacy = 'cpu-fine-grained-kernarg'
        with self.assertRaisesRegex(ValueError, 'wave log storage'):
            amd.timing(dict(row, Wave_Log_Storage=legacy))
        del row['Wave_Log_Storage']
        with self.assertRaisesRegex(ValueError, 'wave log storage'):
            amd.timing(row)
        meta = self.objects / (sha+'.json')
        meta.write_text(meta.read_text().replace('gpu-coarse', legacy))
        with self.assertRaisesRegex(ValueError, 'kernel ABI'):
            reduce(self.root)
        self.assertFalse((self.root/'medians.jsonl').exists())

    def test_mismatches_report_all_cases_without_publication(self):
        sha = self.image('step', b'one')
        path = self.campaign('foo', lambda rep: [(10, 40, sha)])
        path.write_text(path.read_text().replace('gpu-coarse,gpu-coarse','cpu-fine,gpu-coarse'))
        plan = self.root/'plan.json'
        case, = json.loads(plan.read_text())
        plan.write_text(json.dumps([case, dict(case, case=2, benchmark='bar', source_case=7)]))
        runs = self.root/'runs.jsonl'
        other = [dict(json.loads(line), case=2) for line in runs.read_text().splitlines()]
        with runs.open('a') as f:
            for row in other:
                print(json.dumps(row), file=f)
        with self.assertRaisesRegex(ValueError, 'foo/1, bar/7'):
            reduce(self.root)
        self.assertFalse((self.root/'medians.jsonl').exists())

    def test_collector_environment(self):
        with patch.dict(os.environ, GPUBENCH_TIMER='', GPUBENCH_CLOCK_OBJECTS=''):
            self.assertEqual(amd.timer(), 'wave-clock')
            self.assertEqual(amd.objects(self.root), self.objects.resolve())
        with patch.dict(os.environ, GPUBENCH_TIMER='wave-clock', GPUBENCH_CLOCK_OBJECTS='relative'):
            with self.assertRaisesRegex(ValueError, 'absolute'):
                amd.timer()
            with self.assertRaisesRegex(ValueError, 'absolute'):
                collect.collect(self.root, ['unused'])

    def test_demangler_required_for_cpp_names(self):
        with patch.dict(os.environ, PATH=''):
            self.assertEqual(collect.demangle({'plain_c'}), {})
            with self.assertRaises(FileNotFoundError):
                collect.demangle({'_Z4stepv'})
        with patch.object(collect.subprocess, 'run') as run:
            run.return_value.stdout = 'LLVM version 20.1'
            with self.assertRaisesRegex(ValueError, 'GNU binutils'):
                collect.demangle({'_Z4stepv'})

    @unittest.skipUnless(sys.platform == 'linux', 'requires GNU binutils')
    def test_aiter_and_rocprim_names(self):
        gating = '_ZN5aiter18topk_gating_kernelI12hip_bfloat16fDv4_fLb1ELi2EEEvPKT_PKT0_PfPimiiifiiPKi'
        reduce_kernel = (
            '_ZN7rocprim17ROCPRIM_400800_NS6detail17trampoline_kernelINS0_14default_configENS1_22'
            'reduce_config_selectorIjEEZNS1_11reduce_implILb1ES3_PjS7_jNS0_4plusIjEEEE10hipError_t'
            'PvRmT1_T2_T3_mT4_P12ihipStream_tbEUlT_E1_NS1_11comp_targetILNS1_3genE5ELNS1_11target_'
            'archE942ELNS1_3gpuE9ELNS1_3repE0EEENS1_30default_config_static_selectorELNS0_4arch9'
            'wavefront6targetE1EEEvSD_')
        a = self.image(gating, b'topk')
        b = self.image(reduce_kernel, b'reduce')
        with self.convert(self.root, [(10, 14, a), (20, 27, b)]).open() as source:
            topk, prim = csv.DictReader(source)
        self.assertEqual(topk['Kernel_Symbol'], gating)
        self.assertIn('float __vector(4)', topk['Kernel_Name'])
        self.assertEqual(prim['Kernel_Symbol'], reduce_kernel)
        self.assertIn('::{lambda(auto:1)#3}', prim['Kernel_Name'])

    def test_host_ring_is_scoped_to_clocked_child(self):
        probe = ("import os; assert os.environ['DEBUG_CLR_AQL_DEV_QUEUE'] == '0'; "
                 "assert os.environ['HIP_FORCE_DEV_KERNARG'] == '1'")
        with patch.dict(os.environ, DEBUG_CLR_AQL_DEV_QUEUE='1', HIP_FORCE_DEV_KERNARG='1',
                        HSA_ENABLE_SDMA='1', HSA_TOOLS_LIB=''):
            with patch.object(collect, 'build', return_value='stub.so'), patch.object(collect, 'convert'):
                collect.collect(self.root, [sys.executable, '-c', probe])
            self.assertEqual(os.environ['DEBUG_CLR_AQL_DEV_QUEUE'], '1')
            with patch.dict(os.environ, GPUBENCH_TIMER='rocprofv3'):
                self.assertEqual(amd.profiler(), 'rocprofv3')

    def test_sdma_required(self):
        with patch.dict(os.environ, HSA_ENABLE_SDMA='0'), patch.object(collect, 'build') as build:
            with self.assertRaisesRegex(ValueError, 'HSA_ENABLE_SDMA'):
                collect.collect(self.root, ['unused'])
            build.assert_not_called()

    def test_native_cache_uses_rocr_headers(self):
        keys = set()
        for prefix in ('a', 'b'):
            root = self.root/prefix
            include = root/'include/hsa'
            include.mkdir(parents=True)
            (include/'hsa_api_trace.h').touch()
            for content in ('old', 'new'):
                (include/'hsa.h').write_text(content)
                keys.add(collect.build_key(root))
        self.assertEqual(len(keys), 4)

    def test_dma(self):
        with self.assertRaises(ValueError):
            self.convert(self.root, [])
        os.environ['GPUBENCH_CLOCK_HOST_TRANSFERS'] = '1'
        self.campaign('pcie_bandwidth', lambda rep: [])
        for i in range(1, 6):
            event = dict(type='kernel', name='memcpy_bidir', time_ms=i*.001)
            (self.root / str(i) / 'benchmark.jsonl').write_text(json.dumps(event))
        reduce(self.root)
        row = json.loads((self.root/'medians.jsonl').read_text())
        self.assertEqual((row['timer'], row['duration_ns']), ('transfer', 3000))

    def test_runtime_copy_is_a_kernel(self):
        image = self.image('__amd_rocclr_copyBuffer', b'copy')
        self.campaign('memory_bandwidth', lambda rep: [(10, 14+rep, image)])
        reduce(self.root)
        row = json.loads((self.root/'medians.jsonl').read_text())
        self.assertEqual((row['timer'], row['duration_ns'], row['object_sha256']),
                         ('wave-clock', 70, image))

    def test_marker_order(self):
        start = self.image('lt_begin', b'begin')
        target = self.image('kernel', b'kernel')
        end = self.image('lt_end', b'end')
        self.convert(self.root, [(10, 14, start), (14, 20, target), (25, 30, end)])
        with self.assertRaisesRegex(ValueError, 'overlap'):
            self.convert(self.root, [(10, 14, start), (13, 20, target), (25, 30, end)])
        with self.assertRaisesRegex(ValueError, 'overlap'):
            self.convert(self.root, [(10, 14, start), (14, 26, target), (25, 30, end)])
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            self.convert(self.root, [(10, 14, start)])

    def test_malformed_trace(self):
        row = '1 2 3 64 1 1 64 1 1 11 16 sha 0 0 gpu-coarse'
        bad = [row, row + '\ncomplete 2', row+'\n'+row+'\ncomplete 2',
               'complete 0\n'+row, ' '.join(row.split()[:-1])+'\ncomplete 1']
        trace = self.root/'bad.trace'
        for text in bad:
            with self.subTest(text=text), self.assertRaises(ValueError):
                trace.write_text(text)
                collect.summaries(trace)
        trace.write_text(row+'\ncomplete 1')
        with self.assertRaisesRegex(ValueError, 'one process'):
            self.convert(self.root, [(10, 20, 'sha')])

    def test_warmer_overlap(self):
        warm = self.image('bench_warmer_kernel', b'warm')
        target = self.image('kernel', b'kernel')
        with self.assertRaisesRegex(ValueError, 'overlaps vector-add'):
            self.convert(self.root, [(10, 30, warm), (20, 40, target)])
        self.assertEqual({p.name for p in self.root.iterdir()}, {'objects','kernel.trace'})

    def test_protocol(self):
        dispatches = [dict(benchmark=k, case=4, launch=1, episode=1, repetition=r, duration_ns=i*100+r)
                      for i, k in enumerate(('a', 'b')) for r in range(1, 6)]
        keys = ('benchmark', 'case', 'launch')
        self.assertEqual([g['duration_ns'] for g in amd.medians(dispatches, keys, 5)], [3, 103])
        with self.assertRaises(ValueError):
            list(amd.medians(dispatches[:-1], keys, 5))

    def test_measure(self):
        exe = self.root/'measure'
        subprocess.run(['c++', '-std=c++17', '-I', TOOL, ROOT/'tests/amd_wave_clock.cpp', '-o', exe], check=True)
        subprocess.run([exe], check=True)


if __name__ == '__main__':
    unittest.main()
