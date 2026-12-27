"""Build the clocked variant for one *selected* CDNA dispatch descriptor.

Only the benchmark tool uses this object. All original operands (including
preloaded kernargs) and metadata argument offsets are preserved. Body VAs
are fixed except for self-contained code with no room before .text.
The extra ABI is an aligned 32-byte trailer inaccessible to the original code.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import io
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

from elftools.elf.elffile import ELFFile
import msgpack

MACHINES = {0x4C: 'gfx942', 0x4F: 'gfx950'}
NOP = bytes.fromhex('000080bf')
END = bytes.fromhex('000081bf')
ALIGN = 256
PAGE = 4096
BRANCH_LIMIT = 131072  # Signed 16-bit displacement in units of four bytes.
TRAILER = struct.Struct('<Q6I')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def llvm(name):
    return str(Path(os.getenv('GPUBENCH_LLVM', '/opt/rocm/llvm/bin')) /
               ('llvm-' + name + os.getenv('GPUBENCH_LLVM_SUFFIX', '')))


@functools.lru_cache(512)
def assemble(arch, source):
    obj = subprocess.run(
        [llvm('mc'), '-triple=amdgcn-amd-amdhsa', f'-mcpu={arch}',
         '-filetype=obj', '-o', '-'], input=('.text\n' + source + '\n').encode(),
        check=True, stdout=subprocess.PIPE).stdout
    elf = ELFFile(io.BytesIO(obj))
    check(not elf.get_section_by_name('.rela.text'), 'unexpected probe relocation')
    return elf.get_section_by_name('.text').data()


def branch_fits(offset):
    return offset % 4 == 0 and -BRANCH_LIMIT <= offset < BRANCH_LIMIT


def branch(offset):
    check(branch_fits(offset), 'clock branch destination out of range')
    return struct.pack('<hH', offset // 4, 0xbf82)


def exit_stub(start, stop, exits, head, tail):
    """Select a single completion probe reachable from every s_endpgm."""
    front = start - ALIGN + len(head) + 4
    reaches_end = all(branch_fits(stop - pc - 4) for pc in exits)
    # Retain the original placement when possible. A long sparse function
    # can have all its exits near the start, out of reach of the end stub.
    if (front + len(tail) <= start and
            (stop - start + ALIGN < BRANCH_LIMIT or not reaches_end) and
            all(branch_fits(front - pc - 4) for pc in exits)):
        return front
    check(reaches_end, 'no clock probe location reachable from every exit')
    return stop


def decode(path, arch, start, stop, standalone=False):
    out = subprocess.check_output([
        llvm('objdump'), '-d', '--disassemble-zeroes', f'--mcpu={arch}',
        f'--start-address={start}', f'--stop-address={stop}', path], text=True)
    ins, encoding = {}, {}
    cursor = start
    for line in out.splitlines():
        match = re.match(r'^\s*(.*?)\s*// ([\da-fA-F]+):((?: [\da-fA-F]{8})+)', line)
        if not match:
            continue
        pc = int(match[2], 16)
        if start <= pc < stop:
            check(pc == cursor and 'unknown' not in match[1], f'undecoded ISA at {cursor:x}')
            ins[pc] = match[1].strip()
            encoding[pc] = int(match[3].split()[0], 16)
            cursor += len(match[3].split()) * 4
    check(ins and cursor == stop, f'incomplete disassembly at {cursor:x}/{stop:x}')
    for pc, op in ins.items():
        if 'branch' in op.split()[0]:
            disp = encoding[pc] & 0xffff
            check(pc + 4 + 4 * ((disp + 32768) % 65536 - 32768) in ins,
                  f'branch out of kernel at {pc:x}')
        check(not re.match(r's_(?:call|rfe|movrel[ds])', op) and
              (standalone or not op.startswith('s_swappc')),
              f'unsupported ISA at {pc:x}: {op}')
    return ins


def slot(saved, temp, trailer, offset):
    """Compute the unique wave byte offset in s[temp] and load the base."""
    gx, gy, gz, lane = (f's{saved+i}' for i in range(2, 6))
    x, y, z = (f's{temp+i}' for i in range(3))
    return [
        f's_load_dwordx8 s[{trailer}:{trailer+7}], s[{saved}:{saved+1}], {offset}',
        f's_and_b32 {x}, {lane}, 0x3ff', f's_bfe_u32 {y}, {lane}, 0xa000a',
        f's_bfe_u32 {z}, {lane}, 0xa0014', 's_waitcnt lgkmcnt(0)',
        # (gx + gy*groups_x + gz*groups_xy)*waves_per_group
        f's_mul_i32 {gy}, {gy}, s{trailer+2}', f's_mul_i32 {gz}, {gz}, s{trailer+3}',
        f's_add_u32 {gx}, {gx}, {gy}', f's_add_u32 {gx}, {gx}, {gz}',
        f's_mul_i32 {gx}, {gx}, s{trailer+4}',
        # floor((lx + ly*local_x + lz*local_xy)/64)
        f's_mul_i32 {y}, {y}, s{trailer+5}', f's_mul_i32 {z}, {z}, s{trailer+6}',
        f's_add_u32 {x}, {x}, {y}', f's_add_u32 {x}, {x}, {z}',
        f's_lshr_b32 {x}, {x}, 6', f's_add_u32 {x}, {x}, {gx}',
        f's_lshl_b32 {x}, {x}, 4',
    ]


def register_count(ins, kind):
    """Count through the highest named register, including range operands."""
    pattern = re.compile(r'\b' + kind + r'(?:\d+|\[\d+:\d+\])')
    return 1 + max((int(v) for instruction in ins.values()
                    for group in pattern.findall(instruction)
                    for v in re.findall(r'\d+', group)), default=-1)


def probes(arch, kernel, desc, ins, trailer_offset):
    # gfx942 and gfx950 both pack work-item XYZ in v0. Save the first
    # active lane and the work-group IDs before the kernel reuses them.
    # Compute the slot *after* the second clock, so no extra pointer chase
    # or atomic counter is in the measured interval.
    resource, resource2, flags = struct.unpack_from('<IIH', desc, 48)
    check(flags in (0, 8) and not resource2 & 0x401, 'unsupported system SGPR layout')
    count = (resource2 >> 1) & 31
    if not flags:
        check(count == 0, 'unexpected user SGPRs without kernarg pointer')
        flags = 8
        count = 2
    check(2 <= count <= 16, 'invalid user SGPR count')
    ids = (resource2 >> 7) & 7
    dims = (resource2 >> 11) & 3
    check(dims != 3, 'invalid work item ID format')
    # Keep original workgroup indices for omitted dimensions and bare kernels.
    old_count = (resource2 >> 1) & 31
    restore = []
    for axis in range(3):
        if ids & (1 << axis):
            if old_count != count + axis:
                restore.append(f's_mov_b32 s{old_count}, s{count + axis}')
            old_count += 1
    if dims < 2:
        restore.append(f'v_and_b32 v0, {hex((1 << (10 * (dims + 1))) - 1)}, v0')
    resource2 = (resource2 & ~0x1fbe) | (count << 1) | 0x1380
    used = max(count + 3, register_count(ins, 's'))
    sg = max(24, (used + 1) & ~1)
    vg = max(5, kernel['.vgpr_count'])
    # For SGPR-heavy kernels reserve one new VGPR. Lane writes and reads
    # ignore EXEC, including for the final, partially populated wave.
    save, reload = [], []
    short = sg + 8 > 102 and sg + 4 <= 102
    if short:
        # A kernel using all VGPRs may have only four untouched SGPRs.
        # Calculate the slot address before starting its clock.
        compact_regs = sg
        sg = 24
    elif sg + 8 > 102:
        # Indexed VGPR operands can reach beyond the last named register.
        check(not any(op.startswith(('v_movrel', 's_set_gpr_idx_')) for op in ins.values()),
              'indexed VGPR access prevents lane save')
        vg = max(vg, register_count(ins, 'v'))
        check(vg < 256 and not kernel.get('.agpr_count') and
              not register_count(ins, 'a'), 'no spare probe registers')
        sg = 24
        for i in range(8):
            save.append(f'v_writelane_b32 v{vg}, s{sg+i}, {i}')
            reload.append(f'v_readlane_b32 s{8+i}, v{vg}, {i}')
        reload.append('s_nop 4')
        vg += 1
    else:
        for i in range(0, 8, 2):
            reload.append(f's_mov_b64 s[{8+i}:{9+i}], s[{sg+i}:{sg+i+1}]')
    head = [
        f's_mov_b64 s[{sg}:{sg+1}], s[0:1]',
        *(f's_mov_b32 s{sg+2+i}, s{count+i}' for i in range(3)),
        f'v_readfirstlane_b32 s{sg+5}, v0',
        *restore,
    ]
    tail = ['s_waitcnt vmcnt(0) lgkmcnt(0)', 's_memrealtime s[4:5]']
    if short:
        # Use temporary SGPRs above the incoming kernargs and group IDs.
        # Four persistent SGPRs hold the computed pointer and start tick.
        a = compact_regs
        head += [
            's_nop 4',
            *slot(24, 32, 48, trailer_offset),
            f's_add_u32 s{a}, s48, s32', f's_addc_u32 s{a+1}, s49, 0',
            f's_memrealtime s[{a+2}:{a+3}]', 's_waitcnt lgkmcnt(0)',
            # Only four SGPRs survive the body. Stamp while s55 is live.
            f's_xor_b32 s{a+3}, s{a+3}, s55']
        tail += [
            f's_mov_b64 s[16:17], s[{a}:{a+1}]',
            f's_mov_b64 s[14:15], s[{a+2}:{a+3}]', 's_waitcnt lgkmcnt(0)',
            's_mov_b32 s0, 0']
        sg = max(a-4, 48)
    else:
        head += [f's_memrealtime s[{sg+6}:{sg+7}]', 's_waitcnt lgkmcnt(0)', *save]
        # The existing eight-word trailer load also supplies the stamp.
        tail += [*reload, *slot(8, 0, 16, trailer_offset), 's_xor_b32 s15, s15, s23']
    tail += [
        's_mov_b64 exec, 1',
        'v_mov_b32 v4, s0', 'v_mov_b32 v0, s14', 'v_mov_b32 v1, s15',
        'v_mov_b32 v2, s4', 'v_mov_b32 v3, s5',
        'global_store_dwordx4 v4, v[0:3], s[16:17]',
        's_waitcnt vmcnt(0)', 's_endpgm',
    ]
    # Six implicit registers for VCC, flat scratch and XNACK must fit too.
    req = max(kernel['.sgpr_count'], sg + 8 + 6)
    sb = max((resource >> 6) & 15, (req - 1) // 8)
    vb = max(resource & 63, (vg - 1) // 8)
    check(sb < 14 and vb < 64, 'infeasible register allocation')
    struct.pack_into('<IIH', desc, 48, (resource & ~1023) | sb << 6 | vb,
                     resource2, flags)
    kernel['.sgpr_count'] = req
    kernel['.vgpr_count'] = vg
    return assemble(arch, '\n'.join(head)), assemble(arch, '\n'.join(tail))


def metadata(elf, target=None):
    note = elf.get_section_by_name('.note')
    check(note is not None, 'AMDHSA metadata required')
    for record in note.iter_notes():
        if record.n_name != 'AMDGPU' or record.n_type != 32:
            continue
        meta = msgpack.unpackb(record.n_desc)
        if target is None or any(k['.symbol'] == target for k in meta['amdhsa.kernels']):
            return record, meta
    raise ValueError('no metadata for selected descriptor')


def update_metadata(elf, data, record, meta, kernel):
    # Preserve offsets of all sections outside .text. Optional compiler
    # annotations can be omitted to cover a larger integer encoding.
    desc = msgpack.packb(meta)
    for key in ('.sgpr_spill_count', '.vgpr_spill_count', '.uniform_work_group_size'):
        if len(desc) <= len(record.n_desc):
            break
        if key == '.uniform_work_group_size' or not kernel.get(key):
            kernel.pop(key, None)
        desc = msgpack.packb(meta)
    check(len(desc) <= len(record.n_desc), 'no space for updated metadata')
    start = record.n_offset + 20
    check(data[start:start+len(record.n_desc)] == record.n_desc, 'unexpected note encoding')
    # Leave at most three bytes of padding between records, adjusting
    # the section and segment sizes as appropriate.
    old_end = start + ((len(record.n_desc)+3) & ~3)
    new_end = start + ((len(desc)+3) & ~3)
    delta = old_end - new_end
    struct.pack_into('<I', data, record.n_offset + 4, len(desc))
    data[start:new_end] = desc.ljust(new_end-start, b'\0')
    note = elf.get_section_by_name('.note')
    end = note['sh_offset'] + note['sh_size']
    data[new_end:end] = data[old_end:end] + bytes(delta)
    idx = elf.get_section_index('.note')
    struct.pack_into('<Q', data, elf.header.e_shoff + idx * 64 + 32, note['sh_size']-delta)
    for j, ph in enumerate(elf.iter_segments()):
        if ph['p_type'] == 'PT_NOTE' and ph['p_offset'] == note['sh_offset']:
            struct.pack_into('<QQ', data, elf.header.e_phoff+j*56+32,
                             ph['p_filesz']-delta, ph['p_memsz']-delta)


def text_bias(elf, kernels, code, preload):
    """Use space after .text only if there is no room before it."""
    text = elf.get_section_by_name('.text')
    addr = text['sh_addr']
    if not any(p['p_type'] == 'PT_LOAD' and p['p_vaddr'] < addr and
               p['p_vaddr'] + p['p_memsz'] > addr-ALIGN for p in elf.iter_segments()):
        return 0
    # Replay loads the selected function as one contiguous symbol. Keep its
    # entry in place and move its body forward one alignment unit. decode()
    # has checked direct branches and rejected calls. Do not move code that
    # can observe the old PC, jump indirectly or refer to linked data.
    check(not preload and text['sh_addralign'] <= ALIGN and not elf.header.e_entry,
          'unsupported tight text layout')
    check(not any(op.startswith(('s_getpc', 's_setpc', 's_cbranch_g_fork',
                                 's_cbranch_join', 's_trap')) for op in code.values()),
          'position-dependent code in tight text layout')
    for section in elf.iter_sections():
        if not section['sh_size']:
            continue
        check(section['sh_type'] not in ('SHT_RELA', 'SHT_REL', 'SHT_RELR'),
              'tight text has relocations')
        if section['sh_flags'] & 2 and section['sh_type'] in ('SHT_PROGBITS', 'SHT_NOBITS'):
            check(section.name in ('.text', '.rodata', '.relro_padding'), 'tight text has linked data')
    ro = elf.get_section_by_name('.rodata')
    syms = elf.get_section_by_name('.dynsym')
    descriptors = sorted(syms.get_symbol_by_name(k['.symbol'])[0]['st_value'] for k in kernels)
    check(ro and ro['sh_size'] == 64*len(kernels) and
          descriptors == [ro['sh_addr'] + 64*i for i in range(len(kernels))],
          'tight text requires descriptor-only rodata')
    return ALIGN


def insert_probe(elf, data, entry, size, preload, head, tail, kernels, tail_va, bias):
    """Grow the text segment into the existing virtual page gaps.

    Slide the preceding/following text by -/+256 bytes respectively.
    An optional common bias moves the entire result into the trailing gap.
    The output is scoped to one descriptor. No other entry is submitted.
    """
    text = elf.get_section_by_name('.text')
    addr, off, length = (text[x] for x in ('sh_addr', 'sh_offset', 'sh_size'))
    new_addr, new_off = addr-ALIGN+bias, off+PAGE-ALIGN+bias
    lo, hi = entry, entry+size
    check(addr <= lo < hi <= addr+length and lo % 256 == 0, 'bad kernel extent')
    check(elf.header.e_phentsize == 56 and elf.header.e_shentsize == 64 and
          elf.header.e_shoff >= off + length and elf.header.e_phoff < off,
          'unsupported ELF table layout')
    check(len(head) + 4 <= ALIGN and len(tail) <= ALIGN, 'oversized probe')
    left = head + branch(ALIGN-len(head)-4)
    # The completion probe goes in the prologue or after the original body.
    right = b''
    if tail_va != hi:
        left += tail
    else:
        right = tail + NOP * ((ALIGN-len(tail))//4)
    left += NOP * ((ALIGN-len(left))//4)
    for desc in kernels:
        symbol = elf.get_section_by_name('.dynsym').get_symbol_by_name(desc['.symbol'])[0]
        va = symbol['st_value']
        doff = next(elf.address_offsets(va))
        check(doff + 64 <= off, 'descriptor after text')
        start = va + struct.unpack_from('<q', data, doff+16)[0]
        shift = -ALIGN if start <= lo else len(right)
        struct.pack_into('<q', data, doff+16, start+shift+bias-va)
    index = elf.get_section_index('.text')
    for tbl in ('.symtab', '.dynsym'):
        section = elf.get_section_by_name(tbl)
        if not section:
            continue
        for i, sym in enumerate(section.iter_symbols()):
            if sym['st_shndx'] != index:
                continue
            at = section['sh_offset'] + i*24 + 8
            va = sym['st_value']
            if va == lo and sym['st_info']['type'] != 'STT_SECTION':
                struct.pack_into('<QQ', data, at, lo-ALIGN+bias, size+ALIGN+(len(tail) if right else 0))
            elif va < lo or va >= hi or sym['st_info']['type'] == 'STT_SECTION':
                struct.pack_into('<Q', data, at, va + bias + (-ALIGN if va < hi else len(right)))
            elif bias:
                struct.pack_into('<Q', data, at, va+bias)
    for i, section in enumerate(elf.iter_sections()):
        at = elf.header.e_shoff + i*64
        start = section['sh_offset']
        if i == index:
            struct.pack_into('<QQQ', data, at+16, new_addr, new_off, length+ALIGN+len(right))
        elif start >= off+length:
            struct.pack_into('<Q', data, at+24, start+PAGE*2)
        else:
            check(start < off, 'overlapping text section')
    struct.pack_into('<Q', data, 40, elf.header.e_shoff+PAGE*2)
    found = False
    for i, ph in enumerate(elf.iter_segments()):
        at = elf.header.e_phoff + i*56 + 8
        start, va = ph['p_offset'], ph['p_vaddr']
        if ph['p_type'] == 'PT_LOAD' and start == off:
            check(ph['p_filesz'] == length == ph['p_memsz'] and va == addr,
                  'unsupported text segment')
            struct.pack_into('<QQQQQ', data, at, new_off, new_addr, new_addr,
                             length+ALIGN+len(right), length+ALIGN+len(right))
            found = True
        else:
            if ph['p_type'] == 'PT_LOAD':
                check(va+ph['p_memsz'] <= new_addr or va >= addr+length+len(right)+bias,
                      'no virtual space for probes')
            if start >= off+length:
                struct.pack_into('<Q', data, at, start+2*PAGE)
    check(found, 'missing text load segment')
    first = off + lo - addr + preload
    last = off + hi - addr
    return bytes(data[:off] + bytes(new_off-off) + data[off:first] + left
                 + data[first:last] + right + data[last:off+length] +
                 bytes(PAGE-len(right)-bias) + data[off+length:])


def compact(source, elf, desc, kernel, meta, entry, size, preload, code, head, tail, arch):
    """Link one self-contained assembly entry from a multi-image library.

    Such objects contain only descriptor data and groups of local subroutines
    (e.g. activation functions). Keep their PC-relative call offsets intact.
    Avoid saving hundreds of copies of an entire vendor library.
    """
    symbol, name = kernel['.symbol'], kernel['.name']
    check(all(re.fullmatch(r'[a-zA-Z_][.a-zA-Z0-9_]*', s) for s in (symbol, name)),
          'unsupported assembly kernel name')
    check(not any(s['sh_size'] and s['sh_type'] in ('SHT_REL', 'SHT_RELA')
                  for s in elf.iter_sections()), 'assembly entry depends on relocations')
    check(not any(s['sh_size'] and s.name in ('.data', '.bss')
                  for s in elf.iter_sections()), 'assembly image contains mutable storage')
    ds = elf.get_section_by_name('.dynsym')
    check(elf.get_section_by_name('.rodata')['sh_size'] ==
          64 * sum(1 for s in ds.iter_symbols() if s.name.endswith('.kd')),
          'assembly entry may refer to constants outside its body')
    base = next(elf.address_offsets(entry))
    with source.open('rb') as f:
        f.seek(base)
        body = bytearray(f.read(size))
    # Early exits may lie more than one short branch from the last
    # instruction. Place identical completion code at both ends if needed.
    before = ALIGN if len(head)+4+len(tail) <= ALIGN else ALIGN*2
    left = head + branch(before-len(head)-4)
    front = preload-before+len(left)
    left += tail
    left += NOP * ((before-len(left))//4)
    for pc, op in code.items():
        if op == 's_endpgm':
            pos = pc-entry
            target = size if branch_fits(size-pos-4) else front
            body[pos:pos+4] = branch(target-pos-4)
    blob = body[:preload] + left + body[preload:] + tail
    check(len(left) == before, 'insufficient assembly probe window')
    metadata_bytes = msgpack.packb(meta)
    note = (struct.pack('<III', 7, len(metadata_bytes), 32) + b'AMDGPU\0\0' +
            metadata_bytes + bytes(-len(metadata_bytes) % 4))
    v = 2 + elf.header.e_ident.EI_ABIVERSION
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        (root/'text').write_bytes(blob)
        (root/'kd').write_bytes(desc)
        (root/'note').write_bytes(note)
        asm = f"""
.section .note,"a",@note
.p2align 2
.incbin "note"
.section .rodata,"a",@progbits
.p2align 6
.globl {symbol}
.protected {symbol}
.type {symbol},@object
{symbol}:
.incbin "kd",0,16
.quad {name}-{symbol}
.incbin "kd",24,40
.size {symbol}, .-{symbol}
.text
.p2align 8
.globl {name}
.protected {name}
.type {name},@function
{name}:
.incbin "text"
.size {name}, .-{name}
"""
        subprocess.run([llvm('mc'), '-triple=amdgcn-amd-amdhsa', f'-mcpu={arch}',
                        f'--amdhsa-code-object-version={v}', '-filetype=obj', '-o', 'entry.o'],
                       cwd=root, input=asm.encode(), check=True)
        linker = os.getenv('GPUBENCH_LLD', str(Path(llvm('mc')).with_name('ld.lld')))
        subprocess.run([linker, '-shared', 'entry.o', '-o', 'image'], cwd=root, check=True)
        output = bytearray((root/'image').read_bytes())
        struct.pack_into('<I', output, 48, elf.header.e_flags)
    new = ELFFile(io.BytesIO(output))
    check(metadata(new)[1] == meta and new.get_section_by_name('.text').data() == blob,
          'standalone object mismatch')
    return bytes(output)


def constant_ranges(elf):
    """ELF virtual addresses (st_value) eligible for the benchmark's synchronous ToSymbol updates."""
    section = elf.get_section_by_name('.rodata')
    index = elf.get_section_index('.rodata')
    if section is None or not section['sh_flags'] & 2:  # SHF_ALLOC
        return []
    lo = section['sh_addr']
    hi = lo + section['sh_size']
    protected = [(r['r_offset'], r['r_offset'] + 8) for s in elf.iter_sections()
                 if s['sh_type'] in ('SHT_RELA', 'SHT_REL') for r in s.iter_relocations()]
    objects = set()
    for table in ('.symtab', '.dynsym'):
        symbols = elf.get_section_by_name(table)
        if symbols is None:
            continue
        for symbol in symbols.iter_symbols():
            if symbol['st_shndx'] != index:
                continue
            start, size = symbol['st_value'], symbol['st_size']
            if symbol.name.endswith('.kd'):
                protected.append((start, start + 64))
            elif (symbol.name and symbol['st_info']['type'] == 'STT_OBJECT' and
                  size and lo <= start and start + size <= hi):
                objects.add((start, size))
    return sorted((start, size) for start, size in objects
                  if all(start + size <= a or start >= b for a, b in protected))


def rewrite(source, kd_va, arch):
    raw = source.read_bytes()
    elf = ELFFile(io.BytesIO(raw))
    check(elf.header.e_machine == 'EM_AMDGPU' and elf.header.e_type == 'ET_DYN'
          and MACHINES[elf.header.e_flags & 255] == arch, 'wrong code object target')
    syms = elf.get_section_by_name('.dynsym')
    symbol, = (s.name for s in syms.iter_symbols() if s['st_value'] == kd_va and s.name.endswith('.kd'))
    record, meta = metadata(elf, symbol)
    kernels = meta['amdhsa.kernels']
    kernel, = (k for k in kernels
               if syms.get_symbol_by_name(k['.symbol'])[0]['st_value'] == kd_va)
    check(kernel['.wavefront_size'] == 64, 'wave64 required')
    kd_at = next(elf.address_offsets(kd_va))
    desc = bytearray(raw[kd_at:kd_at+64])
    entry = kd_va + struct.unpack_from('<q', desc, 16)[0]
    function = syms.get_symbol_by_name(kernel['.name'])
    text = elf.get_section_by_name('.text')
    check(function and function[0]['st_value'] == entry, 'missing kernel function')
    size = function[0]['st_size']
    preload = 256 if struct.unpack_from('<H', desc, 58)[0] & 127 else 0
    standalone = not size
    if standalone:
        # Some precompiled library objects do not have ST_SIZE. Delimit
        # with the next function, trimming the ISA padding after the end.
        end = min([text['sh_addr'] + text['sh_size']] + [
            s['st_value'] for s in syms.iter_symbols()
            if s['st_info']['type'] == 'STT_FUNC' and s['st_value'] > entry])
        at = next(elf.address_offsets(entry))
        limit = at + end - entry
        size = raw.rfind(END, at, limit) + 4 - at
        check(size > 0 and all(raw[i:i+4] in (bytes(4), NOP)
                               for i in range(at + size, limit, 4)),
              'non-padding bytes after final assembly exit')
    check(size > preload and size % 4 == 0, 'invalid kernel symbol size')
    code = decode(source, arch, entry+preload, entry+size, standalone)
    exits = [pc for pc, ins in code.items() if ins == 's_endpgm']
    check(exits, 'kernel has no exit')
    old_size = kernel['.kernarg_segment_size']
    declared = struct.unpack_from('<I', desc, 8)[0]
    check(old_size == declared or (standalone and declared == 0), 'kernarg size mismatch')
    copied = old_size
    if not declared and old_size:
        copied = max(a['.offset'] + a['.size'] for a in kernel['.args'])
        check(copied <= old_size and old_size-copied < kernel['.kernarg_segment_align'],
              'inconsistent assembly kernarg metadata')
    offset = (old_size + 15) & ~15
    new_size = offset + TRAILER.size
    struct.pack_into('<I', desc, 8, new_size)
    kernel['.kernarg_segment_size'] = new_size
    kernel['.kernarg_segment_align'] = max(16, kernel['.kernarg_segment_align'])
    head, tail = probes(arch, kernel, desc, code, offset)
    if standalone:
        check(len(kernels) == 1, 'ambiguous assembly metadata')
        blob = compact(source, elf, desc, kernel, meta, entry, size, preload,
                       code, head, tail, arch)
    else:
        data = bytearray(raw)
        bias = text_bias(elf, kernels, code, preload)
        # Exit and target share the same bias, so the displacement is unchanged.
        tail_va = exit_stub(entry+preload, entry+size, exits, head, tail)
        for pc in exits:
            pos = next(elf.address_offsets(pc))
            check(data[pos:pos+4] == END, 'exit encoding mismatch')
            data[pos:pos+4] = branch(tail_va - pc - 4)
        data[kd_at:kd_at+64] = desc
        update_metadata(elf, data, record, meta, kernel)
        blob = insert_probe(elf, data, entry, size, preload, head, tail, kernels, tail_va, bias)
        new = ELFFile(io.BytesIO(blob))
        loc = next(new.address_offsets(entry-ALIGN+preload+bias))
        check(blob[loc:loc+len(head)] == head and
              blob[next(new.address_offsets(tail_va+bias)):][:len(tail)] == tail,
              'relocated clock probes not found')
        check(metadata(new)[1] == meta, 'invalid rewritten metadata')
    return blob, dict(arch=arch, kernel=kernel['.name'], symbol=kernel['.symbol'],
                      descriptor=kd_va, source_sha256=hashlib.sha256(raw).hexdigest(),
                      sha256=hashlib.sha256(blob).hexdigest(), original_size=old_size,
                      trailer_offset=offset, kernarg_size=new_size, copy_size=copied,
                      wave_log_storage='gpu-coarse',
                      alignment=kernel['.kernarg_segment_align'], preload_bytes=preload,
                      constant_ranges=[] if standalone else constant_ranges(elf),
                      exits=len(exits), abi='wave-clock-v1')


def publish(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        out.write(data)
    os.replace(out.name, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('descriptor', type=lambda s: int(s, 0))
    p.add_argument('arch', choices=MACHINES.values())
    p.add_argument('directory', type=Path)
    args = p.parse_args()
    blob, info = rewrite(args.source, args.descriptor, args.arch)
    info['generator'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    # A change in storage need not change any instruction bytes. Never
    # relabel a shared CPU-log archive just because the HSACO hash matches.
    sidecar = args.directory / (info['sha256']+'.json')
    if sidecar.exists():
        check(json.loads(sidecar.read_bytes()).get('wave_log_storage') == info['wave_log_storage'],
              'conflicting wave log storage, use a separate object directory')
    publish(args.directory / (info['sha256']+'.hsaco'), blob)
    raw = json.dumps(info, sort_keys=True).encode()
    publish(sidecar, raw)
    index = ('source_sha256', 'descriptor', 'arch', 'generator', 'sha256',
             'copy_size', 'original_size', 'trailer_offset', 'kernarg_size', 'alignment', 'symbol')
    key = f"{info['source_sha256']}-{args.descriptor}-{info['generator']}.idx"
    fields = [str(info[k]) for k in index]
    fields.extend(str(v) for pair in info['constant_ranges'] for v in pair)
    publish(args.directory / key, (' '.join(fields)+'\n').encode())


if __name__ == '__main__':
    main()
