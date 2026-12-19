"""Guess-only paired EVM benchmark; run from the original research repo with uv."""
import argparse
import csv
import itertools
import json
from pathlib import Path
from statistics import mean

from generate_manual_collection import render
from generate_newton_collection import generate

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ['PADE_TWO_POINT_CORRECTED', 'PADE_TWO_POINT_HALLEY', 'MATCHED_CORRECTED', 'FULL_CUBIC_CORRECTED', 'ORIGINAL', 'QUADRATIC']

def cases(replay=None):
    if replay:
        with replay.open(newline='') as f:
            for r in csv.DictReader(f):
                x, y = int(r['x']), int(r['y'])
                yield int(r['A']), int(r['gamma']), [x,y]
    else:
        for a,g,r in itertools.product((400,126491,40000000),(10**10,22360679774998,5*10**16),(1001,10000,99900)):
            yield a,g,[10**21,10**21*r//1000]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contracts',type=Path,default=ROOT/'contracts/main')
    p.add_argument('--methods',nargs='+',default=DEFAULT)
    p.add_argument('--all',action='store_true')
    p.add_argument('--replay',type=Path)
    p.add_argument('--output',type=Path,default=Path('guess-microbenchmark.csv'))
    args=p.parse_args()
    import boa
    from boa.contracts.base_evm_contract import BoaError
    methods=json.loads((ROOT/'scripts/collection_methods.json').read_text())
    selected=methods if args.all else args.methods
    if set(selected)-set(methods): p.error('unknown method')
    template=(ROOT/'scripts/newton_manual_template.vy.in').read_text()
    manual=render(template)
    names=[line[2:] for line in template.split('# === METHODS_START ===')[1].split('# === METHODS_END ===')[0].strip().splitlines()]
    args.contracts.mkdir(parents=True,exist_ok=True)
    manifest=generate(ROOT/'scripts/newton_collection_base.vy',args.contracts)
    generated={e['method']:e['file'] for e in json.loads(manifest.read_text())['methods']}
    def measure(c,a,g,x):
        try:
            obj=c.newton_D(a,g,x,0,False)
        except BoaError as e:
            return None,None,str(e)
        return int(obj.D0),int(c._computation.get_gas_used()),''
    inputs=list(cases(args.replay))
    mismatch=0
    with args.output.open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['method','A','gamma','x','y','old_guess','new_guess','old_gas','new_gas','delta','old_error','new_error'])
        for m in selected:
            path=args.contracts/f'TwocryptoMath_micro_manual_{m}.vy'; path.write_text(manual[names.index(m)+1])
            old=boa.load(str(path)); new=boa.load(str(args.contracts/generated[m]))
            pairs=[]; bad=0; both_failed=0
            for a,g,x in inputs:
                og,oc,oe=measure(old,a,g,x); ng,nc,ne=measure(new,a,g,x)
                bad+=og!=ng; both_failed+=og is None and ng is None
                delta=nc-oc if oc is not None and nc is not None else None
                if delta is not None: pairs.append((oc,nc))
                w.writerow([m,a,g,*x,og,ng,oc,nc,delta,oe,ne])
            mismatch+=bad
            if pairs:
                o,n=map(mean,zip(*pairs)); print(f'{m}: {len(pairs)} paired, {bad} mismatches, {both_failed} both failed; {o:.1f} -> {n:.1f} gas ({(n/o-1)*100:+.2f}%)')
            else: print(f'{m}: no paired successes, {bad} mismatches, {both_failed} both failed')
            f.flush()
    if mismatch: raise SystemExit(1)
if __name__=='__main__': main()
