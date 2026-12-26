"""Offline AMDGPU integration check for the real linked dispatch-variants object."""
import hashlib
import io
from pathlib import Path
import struct
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'common_hip/wave_clock'))
from instrument import ELFFile, decode, metadata, rewrite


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


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(sys.argv[1]), sys.argv[2], Path(tmp))
