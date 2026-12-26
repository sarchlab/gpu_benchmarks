"""Offline AMDGPU integration check for the real linked dispatch-variants object."""
import hashlib
import io
import os
import subprocess
from pathlib import Path
import struct
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'common_hip/wave_clock'))
import instrument
from instrument import ELFFile, decode, llvm, metadata, register_count, rewrite
from collect import verified_object


def symbol(elf, name):
    return elf.get_section_by_name('.dynsym').get_symbol_by_name(name)[0]['st_value']


def check(path, arch, directory):
    data = path.read_bytes()
    original = ELFFile(io.BytesIO(data))
    entries = metadata(original)[1]['amdhsa.kernels']
    assert len(entries) == 7
    for item in entries:
        name = item['.name']
        descriptor = symbol(original, item['.symbol'])
        image, info = rewrite(path, descriptor, arch)
        new = ELFFile(io.BytesIO(image))
        assert info['kernel'] == name
        assert info['source_sha256'] == hashlib.sha256(data).hexdigest()
        assert info['sha256'] == hashlib.sha256(image).hexdigest()
        assert info['copy_size'] == item['.kernarg_segment_size']
        size = (info['copy_size'] + 15) // 16 * 16 + 32
        assert info['kernarg_size'] == size
        rewritten, = (k for k in metadata(new)[1]['amdhsa.kernels'] if k['.name'] == name)
        assert item['.args'] == rewritten['.args']
        assert rewritten['.kernarg_segment_size'] == size
        kd = next(new.address_offsets(descriptor))
        assert struct.unpack_from('<I', image, kd+8)[0] == size
        entry = descriptor + struct.unpack_from('<q', image, kd+16)[0]
        assert symbol(new, name) == entry
        skip = 256 if name == 'cp_end' else 0
        assert info['preload_bytes'] == skip
        assert entry == symbol(original, name) - 256
        if skip:
            before = next(original.address_offsets(entry+256))
            after = next(new.address_offsets(entry))
            assert image[after:after+skip] == data[before:before+skip]
        output = directory / f'{name}.hsaco'
        output.write_bytes(image)
        length = new.get_section_by_name('.dynsym').get_symbol_by_name(name)[0]['st_size']
        ops = decode(output, arch, entry+skip, entry+length)
        assert sum(s.startswith('s_memrealtime') for s in ops.values()) == 2
        assert sum(s.startswith('global_store_dwordx4') for s in ops.values()) == 1
        assert sum(s == 's_endpgm' for s in ops.values()) == 1
    try:
        rewrite(path, descriptor, 'gfx950' if arch == 'gfx942' else 'gfx942')
    except ValueError:
        return
    raise AssertionError('wrong target accepted')


def pressure_case(directory, arch, case):
    """Exercise register pressure, a distant exit and the library relinker."""
    source = """
.amdhsa_code_object_version 6
.text
.p2align 8
.globl pressure
.protected pressure
.type pressure,@function
pressure:
    s_mov_b32 s@SGPR@, 0
    v_mov_b32 v23, 1
    .rept @PADDING@
    s_nop 0
    .endr
    s_endpgm
@SIZE@
.section .rodata,"a",@progbits
.p2align 6
.amdhsa_kernel pressure
    .amdhsa_group_segment_fixed_size 0
    .amdhsa_private_segment_fixed_size 0
    .amdhsa_kernarg_size 0
    .amdhsa_user_sgpr_count 0
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_vgpr_workitem_id 0
    .amdhsa_next_free_vgpr 24
    .amdhsa_next_free_sgpr 102
    .amdhsa_accum_offset 24
.end_amdhsa_kernel
.amdgpu_metadata
---
amdhsa.version: [1, 2]
amdhsa.kernels:
  - .name: pressure
    .symbol: pressure.kd
    .args: []
    .kernarg_segment_size: 0
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .sgpr_count: 102
    .vgpr_count: 8
    .wavefront_size: 64
    .max_flat_workgroup_size: 1024
...
.end_amdgpu_metadata
"""
    # Deliberately understate .vgpr_count. No save can alias v23.
    source = (source.replace('@SGPR@', {'lanes':'101', 'agpr':'101', 'indexed':'101', 'short':'95'}.get(case, '4'))
              .replace('@PADDING@', '32768' if case in ('far', 'far-library') else '0')
              .replace('@SIZE@', '' if case in ('library', 'bad-library', 'far-library', 'data-library', 'bss-library') else '.size pressure, .-pressure'))
    if case == 'shrink':
        source = (source.replace('.amdhsa_kernarg_size 0', '.amdhsa_kernarg_size 120')
                  .replace('.kernarg_segment_size: 0',
                           '.kernarg_segment_size: 120\n    .uniform_work_group_size: 1'))
    if case == 'far-library':
        source = source.replace('    .rept', '    s_cbranch_scc0 .Lbody\n    s_endpgm\n.Lbody:\n    .rept')
    if case == 'indexed':
        source = source.replace('    v_mov_b32',
                                '    s_set_gpr_idx_on s0, gpr_idx(SRC0)\n    v_mov_b32')
    if case in ('data-library', 'bss-library'):
        source += '\n.' + case.split('-')[0] + '\n.zero 8\n'
    if case == 'bad-library':
        source = source.replace('    s_endpgm', '    s_endpgm\n    s_mov_b32 s3, 1')
    if case == 'agpr':
        source = source.replace('    s_endpgm', '    v_accvgpr_write_b32 a3, v1\n    s_endpgm')
    if case == 'multi':
        source = source.replace('    s_endpgm', '    s_cbranch_scc0 .Ldone\n    s_endpgm\n.Ldone:\n    s_endpgm')
    if case == 'y-z':
        source = (source.replace('user_sgpr_count 0',
                                 'user_sgpr_count 2\n    .amdhsa_user_sgpr_kernarg_segment_ptr 1')
                  .replace('workgroup_id_x 1', 'workgroup_id_x 0\n    .amdhsa_system_sgpr_workgroup_id_y 1\n    .amdhsa_system_sgpr_workgroup_id_z 1')
                  .replace('workitem_id 0', 'workitem_id 1'))
    if case == 'constants':
        # A local symbol and a public symbol, neither a kernel descriptor.
        source += '''
.section .rodata,"a",@progbits
.type local_data,@object
local_data:
.long 42
.size local_data, 4
.globl public_data
.type public_data,@object
public_data:
.quad 123
.size public_data, 8
'''
    path = directory/(case+'.co')
    obj = path.with_suffix('.o')
    subprocess.run([llvm('mc'), '-triple=amdgcn-amd-amdhsa', '-mcpu='+arch,
                    '-filetype=obj', '-o', obj], input=source.encode(), check=True)
    linker = os.getenv('GPUBENCH_LLD', str(Path(llvm('mc')).with_name('ld.lld')))
    subprocess.run([linker, '-shared', obj, '-o', path], check=True)
    original = ELFFile(io.BytesIO(path.read_bytes()))
    descriptor = symbol(original, 'pressure.kd')
    body = symbol(original, 'pressure')
    reject = {'bad-library': 'non-padding bytes', 'agpr': 'no spare probe registers',
              'indexed': 'indexed VGPR access', 'data-library': 'mutable storage',
              'bss-library': 'mutable storage'}
    if case in reject:
        try:
            rewrite(path, descriptor, arch)
        except ValueError as exc:
            assert reject[case] in str(exc), str(exc)
            return
        raise AssertionError('invalid assembly accepted: ' + case)
    image, info = rewrite(path, descriptor, arch)
    new = ELFFile(io.BytesIO(image))
    entry = symbol(new, 'pressure')
    length = new.get_section_by_name('.dynsym').get_symbol_by_name('pressure')[0]['st_size']
    instrumented = directory/(case+'.hsaco')
    instrumented.write_bytes(image)
    ops = decode(instrumented, arch, entry, entry+length)
    if case == 'shrink':
        item, = metadata(new)[1]['amdhsa.kernels']
        assert item['.kernarg_segment_size'] == 160
        assert '.uniform_work_group_size' not in item
        n = new.get_section_by_name('.note')['sh_size']
        assert n < original.get_section_by_name('.note')['sh_size']
        segment, = (s for s in new.iter_segments() if s['p_type'] == 'PT_NOTE')
        assert n == segment['p_filesz'] == segment['p_memsz']
    if case == 'far-library':
        assert info['exits'] == 2
        # The first unconditional branch skips the front tail at entry.
        skip, early, late = (pc for pc, op in ops.items() if op.startswith('s_branch'))
        def target(pc):
            disp, = struct.unpack_from('<h', image, next(new.address_offsets(pc)))
            return pc + 4 + 4*disp
        assert skip < target(early) < early < late < target(late)
        assert sum(op == 's_endpgm' for op in ops.values()) == 2
    if case == 'multi':
        assert info['exits'] == 2
        assert sum(op == 's_endpgm' for op in ops.values()) == 1
        assert sum(op.startswith('s_branch') for op in ops.values()) == 3
    if case == 'y-z':
        assert 's_mov_b32 s2, s3' in ops.values()
        assert 's_mov_b32 s3, s4' in ops.values()
        assert any('v_and_b32' in op and '0xfffff' in op for op in ops.values())
    if case == 'constants':
        public = symbol(original, 'public_data')
        assert info['constant_ranges'] == [(public-4, 4), (public, 8)]
        assert symbol(new, 'public_data') == public
        assert instrument.constant_ranges(new) == info['constant_ranges']
    if case == 'lanes':
        assert sum(op.startswith('v_writelane_b32 v24,') for op in ops.values()) == 8
        assert sum(op.startswith('v_readlane_b32') and ', v24,' in op for op in ops.values()) == 8
        assert register_count({0: 'v_mov_b32 v[12:23], 1'}, 'v') == 24
        assert register_count({0: 'v_accvgpr_write_b32 a3, v1'}, 'a') == 4
    if case == 'short':
        assert any(op.startswith('s_memrealtime s[98:99]') for op in ops.values())
        assert any(op.startswith('s_add_u32 s96,') for op in ops.values())
        assert all('writelane' not in op for op in ops.values())
    if case == 'far':
        assert entry == body-256
        assert max(pc for pc, op in ops.items() if op == 's_endpgm') > body+131072
    if case in ('library', 'constants'):
        assert length > 256
        assert symbol(new, 'pressure.kd') > 0
        subprocess.run([sys.executable, instrument.__file__, path, str(descriptor), arch, directory],
                       check=True)
        checked = verified_object(directory, info['sha256'])
        assert checked['kernel'] == 'pressure' and checked['descriptor'] == descriptor


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(sys.argv[1]), sys.argv[2], Path(tmp))
        for name in ('short', 'lanes', 'far', 'library', 'bad-library', 'agpr', 'multi', 'y-z',
                     'constants', 'shrink', 'indexed', 'far-library', 'data-library', 'bss-library'):
            pressure_case(Path(tmp), sys.argv[2], name)
