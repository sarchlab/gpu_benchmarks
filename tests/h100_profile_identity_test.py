#!/usr/bin/env python3
"""Check historical H100 profile records and candidate coverage."""
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from h100_profile_identity import check_profile


REPO = Path(__file__).resolve().parents[1]
BENCHMARKS = ('cuda_nbody', 'altis_particlefilter')


class ProfileIdentityTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='h100-profile-identity-')
        self.addCleanup(self.temporary.cleanup)
        self.repo = Path(self.temporary.name)
        self.profiles = {}
        for benchmark in BENCHMARKS:
            relative = f'tier2/{benchmark}/hip/h100_profile.json'
            profile = json.loads((REPO / relative).read_text())
            self.profiles[benchmark] = profile
            for name in [relative, f'tier2/{benchmark}/hip/params.json']:
                destination = self.repo / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(REPO / name, destination)

    def test_historical_profiles_require_only_the_manifest(self):
        for benchmark, expected in [('cuda_nbody', (75, 23)), ('altis_particlefilter', (27, 24))]:
            with self.subTest(benchmark=benchmark):
                self.assertEqual(check_profile(self.repo, benchmark), expected)

    def test_profile_identity_and_configuration_corruption(self):
        for benchmark, profile in self.profiles.items():
            changes = [
                ('complete', False), ('complete', 1), ('benchmark', 'other'),
                ('profile', 'other'), ('verification', 'sampled'),
                ('process_timeout_seconds', 61), ('process_timeout_seconds', 60.0),
                ('vector_add_warmup', False),
                ('configurations', None), ('configurations', profile['configurations'][:-1]),
                ('configurations', profile['configurations'] + profile['configurations'][:1]),
                ('qualified_count', 0), ('qualified_count', True), ('unsupported_count', -1),
            ]
            for key, value in changes:
                with self.subTest(benchmark=benchmark, field=key, value=value):
                    bad = copy.deepcopy(profile)
                    bad[key] = value
                    with self.assertRaises(ValueError):
                        check_profile(self.repo, benchmark, bad)
            axis = 'bodies' if benchmark == 'cuda_nbody' else 'size'
            for key, value in [(axis, True), (axis, 999), ('status', 'pending')]:
                bad = copy.deepcopy(profile)
                bad['configurations'][0][key] = value
                with self.assertRaises(ValueError):
                    check_profile(self.repo, benchmark, bad)

    def test_changed_candidates_require_matching_coverage(self):
        for benchmark, profile in self.profiles.items():
            name = f'tier2/{benchmark}/hip/params.json'
            path = self.repo / name
            original = json.loads(path.read_text())
            for change in ('add-size', 'remove-size', 'add-axis', 'add-timestep'):
                if change == 'add-timestep' and benchmark != 'cuda_nbody':
                    continue
                with self.subTest(benchmark=benchmark, change=change):
                    manifest = copy.deepcopy(original)
                    if change == 'add-size':
                        manifest['scaling_param']['values'].append(1234567)
                    elif change == 'remove-size':
                        manifest['scaling_param']['values'].pop()
                    elif change == 'add-axis':
                        manifest['non_scaling_params'].append(dict(name='new_work', values=[1, 2]))
                    else:
                        next(x for x in manifest['non_scaling_params'] if x['name'] == 'timesteps')['values'].append(100)
                    path.write_text(json.dumps(manifest))
                    with self.assertRaises(ValueError):
                        check_profile(self.repo, benchmark, profile)

    def test_cli_rejects_incomplete_profile_under_optimization(self):
        benchmark = 'cuda_nbody'
        path = self.repo / 'tier2' / benchmark / 'hip' / 'h100_profile.json'
        profile = self.profiles[benchmark]
        profile['complete'] = False
        path.write_text(json.dumps(profile))
        result = subprocess.run([sys.executable, '-O', str(REPO / 'tests/h100_profile_identity.py'),
                                 '--repo', str(self.repo), '--benchmark', benchmark],
                                capture_output=True, text=True, timeout=20)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('incomplete qualification', result.stderr)


if __name__ == '__main__':
    unittest.main()
