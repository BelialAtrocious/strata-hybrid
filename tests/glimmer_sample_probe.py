"""Compare the patched CPU sampler with the pinned implementation and check two-row verification.

Run from an x64 MSVC build environment. Only compile a trusted, locally patched
Strata checkout. The numerical reference is read from the pinned Git revision.
"""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from glimmer_provenance import COMMIT, ENGINE, validate_source


def function(source, signature):
    start = source.index(signature)
    return source[start:source.index('\n}', start)+2]


HEADERS = r'''
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>
struct SampleOptions { float temperature; int top_k; float top_p; float min_p; };
'''

TESTS = r'''
int main() {
    std::mt19937_64 generator(1234), ref(41), test(41);
    int count = 0;
    for (int n : {1, 17, 64, 65, 66, 202048}) for (int kind : {0, 1, 2, 3}) {
        std::vector<float> x(n);
        for (auto& v : x) v = std::normal_distribution<float>(0.f, 3.f)(generator);
        if (kind == 1) for (auto& v : x) v = std::round(v);
        if (kind == 2) for (int i = 0; i < n/2; ++i) x[i] = -INFINITY;
        if (kind == 3) for (int i = 0; i < n; ++i) x[i] = -float(i == 20 ? 19 : i);
        for (int k : {0, 1, 4, 20, 32, 64, 65}) for (float temp : {0.f, .25f, 1.f})
        for (float p : {.25f, .95f, 1.f}) for (float min_p : {0.f, .05f}) {
            const SampleOptions opts{temp, k, p, min_p};
            const int expected = baseline(x.data(), n, opts, ref);
            const int got = sample_from_logits(x.data(), n, opts, test);
            if (expected != got || ref != test) {
                std::fprintf(stderr, "Mismatch n=%d kind=%d k=%d: %d vs %d\n", n, kind, k, expected, got);
                return 1;
            }
            ++count;
        }
    }
    std::printf("PASS %d sampled tokens and RNG states\n", count);
    int pairs = 0;
    constexpr int eos = 20, eot = 21;
    for (int proposal : {7, 8, eos, eot}) for (int first : {7, 8, eos, eot})
    for (int second : {7, 8, eos, eot}) {
        int calls = 0;
        std::vector<int32_t> verified;
        auto sample = [&](int row) {
            if (row != calls || ++calls > 2) throw std::runtime_error("Invalid row or extra RNG draw");
            return row == 0 ? first : second;
        };
        const int accepted = verify_sampled_pair(proposal, eos, eot, sample, verified);
        const int expected = first == proposal && first != eos && first != eot;
        if (accepted != expected || calls != 1 + expected || verified.size() != size_t(calls) ||
            verified[0] != first || (expected && verified[1] != second)) return 2;
        ++pairs;
    }
    std::printf("PASS %d proposals including rejected, EOS and EOT tokens\n", pairs);
}
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--compiler', default='clang++')
    args = parser.parse_args()
    validate_source(args.source, wave32_repair=True, repack_reserve_repair=True, prompt_gemm=True,
                    prompt_int8=True, prompt_dot2=True, q8_decode=True, sampled_decode=True)
    original = subprocess.check_output(['git', '-C', str(args.source), 'show', COMMIT+':'+ENGINE], encoding='utf8')
    current = (args.source/ENGINE).read_text('utf8')
    signature = 'int32_t sample_from_logits('
    reference = function(original, signature).replace('sample_from_logits', 'baseline', 1)
    pair = function(current, 'template<class SampleRow>\nint verify_sampled_pair(')
    with tempfile.TemporaryDirectory(prefix='glimmer-sample-') as folder:
        code = Path(folder)/'test.cpp'
        exe = Path(folder)/'test.exe'
        code.write_text('\n'.join((HEADERS, reference, function(current, signature), pair, TESTS)), 'utf8')
        subprocess.run([args.compiler, '-std=c++20', '-O3', str(code), '-o', str(exe)], cwd=folder, check=True)
        subprocess.run([str(exe)], cwd=folder, check=True)


if __name__ == '__main__':
    main()
