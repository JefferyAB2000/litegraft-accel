#!/usr/bin/env python3
"""Check a Vitis HLS (2020.2) csynth result for the lg_accel design.

usage: python3 check_ii.py <solution dir> [clock ns, default 5]   e.g. lg_accel_4ns/solution1 4

Reads <sol>/syn/report/*.rpt and <sol>/../../vitis_hls.log (or any *.log
under the project) and reports:
  * every pipelined loop with target II, achieved II, iteration latency
    and trip count, flagging II != target
  * 'II Violation' / 'Unable to schedule' / 'Pipelining result' lines
  * top-level utilisation (BRAM_18K, DSP, FF, LUT) vs. the ZCU102 device
  * how many instances exist per function (duplicated engines show up here)
  * estimated clock period vs. 5.00 ns
Exit status 1 if any loop misses its II target or the clock estimate
exceeds 5 ns.
"""
import glob, os, re, sys

CLK = 5.0

DEVICE = dict(BRAM_18K=1824, DSP=2520, FF=548160, LUT=274080)
EXPECTED_DUP = {'pw_stage': 1, 'dw3_rows': 1, 'dw7_rows': 1, 'ep_stage': 1, 'corr_op': 1,
                'resize_op': 1, 'disp_op': 1, 'conv_engine': 1}


def cells(line):
    return [c.strip() for c in line.strip().strip('|').split('|')]


def main():
    if len(sys.argv) not in (2, 3):
        print(__doc__); return 2
    sol = sys.argv[1]
    global CLK
    CLK = float(sys.argv[2]) if len(sys.argv) == 3 else 5.0
    rdir = os.path.join(sol, 'syn', 'report')
    rpts = sorted(glob.glob(os.path.join(rdir, '*.rpt')))
    if not rpts:
        print(f'no reports in {rdir}'); return 2
    bad = 0
    print('== pipelined loops (from module reports)')
    print(f'  {"module":28s} {"loop":34s} {"IL":>4s} {"II":>4s} {"tgt":>4s} {"trip":>7s}')
    for r in rpts:
        mod = os.path.basename(r)[:-11] if r.endswith('_csynth.rpt') else os.path.basename(r)[:-4]
        txt = open(r, errors='replace').read()
        m = re.search(r'\* Loop:\s*\n(.*?)(\n\s*\n|\Z)', txt, re.S)
        if not m:
            continue
        for line in m.group(1).splitlines():
            if not re.match(r'\s*\|\s*[-o]', line):
                continue
            c = cells(line)
            if len(c) < 8:
                continue
            name, il, ach, tgt, trip, piped = c[0].lstrip('-o ').strip(), c[3], c[4], c[5], c[6], c[7]
            if piped.lower().startswith('yes') or ach not in ('-', ''):
                flag = ''
                if ach.isdigit() and tgt.isdigit() and int(ach) > int(tgt):
                    flag = '  <-- II MISSED'; bad += 1
                print(f'  {mod:28s} {name:34s} {il:>4s} {ach:>4s} {tgt:>4s} {trip:>7s}{flag}')
    # top report: utilisation, timing; csynth.rpt tree: instances
    summ = os.path.join(rdir, 'csynth.rpt')
    topname = 'lg_accel_top'
    if os.path.exists(summ):
        m = re.search(r"Summary Report of '(\w+)'", open(summ, errors='replace').read())
        if m:
            topname = m.group(1)
    topr = os.path.join(rdir, topname + '_csynth.rpt')
    if os.path.exists(topr):
        txt = open(topr, errors='replace').read()
        m = re.search(r'\|\s*ap_clk\s*\|\s*([\d.]+)\s*ns\s*\|\s*([\d.]+)\s*ns', txt)
        if m:
            est = float(m.group(2))
            print(f'== clock: target {m.group(1)} ns, estimated {est:.3f} ns'
                  f'{"  <-- exceeds %g ns" % CLK if est > CLK else ""}')
            bad += est > CLK
        m = re.search(r'^\|Total\s*\|([^\n]*)', txt, re.M)
        if m:
            v = [x.strip() for x in m.group(1).split('|')][:4]
            print('== utilisation: ' + ', '.join(
                f'{k} {v[i]} ({int(v[i]) / DEVICE[k] * 100:.0f}%)' for i, k in enumerate(DEVICE)
                if i < len(v) and v[i].isdigit()))
    inst = {}
    if os.path.exists(summ):
        ids = set(re.findall(r'\+ (grp_(\w+?)_fu_\d+)', open(summ, errors='replace').read()))
        for full, modname in ids:
            inst[modname] = inst.get(modname, 0) + 1
    if inst:
        print('== instances per module in the hierarchy (shared engines must appear once)')
        for k_, n in sorted(inst.items()):
            exp = next((v for p, v in EXPECTED_DUP.items() if k_.startswith(p)), None)
            flag = '  <-- duplicated' if exp is not None and n > exp else ''
            bad += bool(flag)
            print(f'  {k_:36s} {n}{flag}')
    logs = glob.glob(os.path.join(sol, '..', '*.log')) + glob.glob(os.path.join(sol, '..', '..', '*.log')) \
        + glob.glob(os.path.join(sol, '*.log'))
    logs = sorted({os.path.realpath(x) for x in logs})   # each log once
    print('== scheduler messages')
    for lg in logs:
        for line in open(lg, errors='replace'):
            if re.search(r'II Violation|Unable to schedule|Pipelining result|Final II|carried dependence', line):
                print('  ' + line.rstrip()[:200])
                if re.search(r'II Violation|Unable to schedule', line):
                    bad += 1
                m = re.search(r'Target II = (\d+), Final II = (\d+)', line)
                if m and int(m.group(2)) > int(m.group(1)):
                    bad += 1
    print('RESULT: ' + ('OK' if not bad else f'{bad} issue(s)'))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
