"""Generate an instrumented source copy. The original WaveCS file stays intact."""
from pathlib import Path
import sys


def insert(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected WaveCS source around {old!r}")
    return source.replace(old, new)


source = Path(sys.argv[1]).read_text()
source = insert(source, '#include "directhc_wave_coll.h"',
                '#include "directhc_wave_coll.h"\n#include "profile_probe.h"')
source = insert(source, '    /* Phase 1: Parallel single-pass AVX2 CPR into thread-independent staging slots */',
                '    uint64_t profile_cpr = profile_cpu_now();\n'
                '    /* Phase 1: Parallel single-pass AVX2 CPR into thread-independent staging slots */')
source = insert(source, '        ws->sb_bytes[idx] = (uint32_t)nb;\n    }',
                '        ws->sb_bytes[idx] = (uint32_t)nb;\n    }\n'
                '    profile_cpu_end(CPR, profile_cpr);')
source = insert(source, 'int tid, int num_compute)\n{\n    const wcs_microchunk_hdr_t',
                'int tid, int num_compute)\n{\n    uint64_t profile_dpr = profile_cpu_now();\n'
                '    const wcs_microchunk_hdr_t')
source = insert(source, 'delta, 1);\n        }\n    }\n}\n',
                'delta, 1);\n        }\n    }\n    profile_cpu_end(DPR, profile_dpr);\n}\n')
source = insert(source, 'size_t nb = wcs_hpr_stream_avx2(p_loc, p_rem, o_pay + out_pos, nsbs);',
                'uint64_t profile_hpr = profile_cpu_now();\n'
                '                    size_t nb = wcs_hpr_stream_avx2(p_loc, p_rem, o_pay + out_pos, nsbs);\n'
                '                    profile_cpu_end(HPR, profile_hpr);')
Path(sys.argv[2]).write_text(source, newline="\n")
