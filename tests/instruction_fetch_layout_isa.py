"""Check exact gfx942 instruction bytes and addresses before and after clock insertion."""
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'common_hip/wave_clock'))
from instrument import ELFFile, decode, metadata, rewrite

# The independently extracted linear path, before adding the check or probes.
PREFIX_SHA256 = '3915654d75e2de5086a80a07d4b4287777e2504e9f3aaf30812c872cd46662dd'


def symbol(elf, name):
    item, = elf.get_section_by_name('.dynsym').get_symbol_by_name(name)
    return item['st_value'], item['st_size']


def check(path, name, shift, clocked):
    raw = path.read_bytes()
    elf = ELFFile(io.BytesIO(raw))
    entry, size = symbol(elf, name)
    descriptor, _ = symbol(elf, name + '.kd')
    kd = next(elf.address_offsets(descriptor))
    assert descriptor + struct.unpack_from('<q', raw, kd + 16)[0] == entry
    assert struct.unpack_from('<H', raw, kd + 58)[0] == 11
    assert entry % 4096 == (0 if clocked else 256)
    ops = decode(path, 'gfx942', entry+256, entry+size)

    def target(pc):
        disp, opcode = struct.unpack_from('<hH', raw, next(elf.address_offsets(pc)))
        assert opcode == 0xbf82
        return pc + 4 + 4*disp

    # Follow the clock trampoline as well as the branch over the padding.
    start = entry+256
    if clocked:
        first, last = [pc for pc, op in ops.items() if op.startswith('s_memrealtime')]
        start = target(first+12)
        assert start == entry+512 and first < last < start
    assert ops[start].startswith('s_mov_b32 s71, s13')
    body = target(start+4)
    assert body == start+0x13ec+shift
    assert body % 4096 == 0x5ec+shift
    offset = next(elf.address_offsets(body))
    assert hashlib.sha256(raw[offset:offset+2496]).hexdigest() == PREFIX_SHA256
    assert sum(body <= pc < body+2496 for pc in ops) == 517
    assert ops[body+0x810] == 's_mov_b32 s19, 0x20000'
    assert ops[body+2496] == 's_cmp_eq_u32 s19, 0x20000'
    assert ops[body+2504].startswith('s_cbranch_scc0 ')
    if clocked:
        assert target(body+2508) == last-4
    else:
        assert ops[body+2508] == 's_endpgm'
    return descriptor, body


def main(path, manifest):
    spec = json.loads(manifest.read_text())
    shifts = spec['scaling_param']['values']
    names = [f'instruction_fetch_layout_{shift}' for shift in shifts]
    kernels = metadata(ELFFile(io.BytesIO(path.read_bytes())))[1]['amdhsa.kernels']
    assert names == spec['kernels'] == [kernel['.name'] for kernel in kernels]
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory)/'clocked.hsaco'
        for name, shift in zip(names, shifts):
            descriptor, body = check(path, name, shift, False)
            image, info = rewrite(path, descriptor, 'gfx942')
            assert info['copy_size'] == info['trailer_offset'] == 112
            assert info['exits'] == 2 and info['preload_bytes'] == 256
            output.write_bytes(image)
            assert check(output, name, shift, True) == (descriptor, body)
    print(f'Checked {len(names)} gfx942 GEMM layouts and their wave-clock images')


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
