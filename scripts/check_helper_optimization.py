"""Independent Python checks of old/new helper algorithms (not EVM gas)."""
import random
from math import isqrt
from generate_newton_collection import specs, build
from benchmark_guesses import cases
from guess_search.ir import cbrt, scaled_rad

def new_root(v):
    if not v: return 0
    a=1<<((v.bit_length()+2)//3)
    for _ in range(10):
        b=(2*a+v//(a*a))//3
        if b>=a: return a
        a=b
    assert a**3<=v<(a+1)**3
    return a

def new_rad(q,p):
    s=max((max(q.bit_length()-125,0)+2)//3,(max(abs(p).bit_length()-83,0)+1)//2)
    a,b=q>>(3*s),abs(p)>>(2*s)
    return max(0,a*a+(b**3 if p>=0 else -b**3)),s

def main():
    rng=random.Random(20261219)
    roots=[0,1,2,7,8,9,2**255-1]+[rng.getrandbits(rng.randrange(256)) for _ in range(10000)]
    for k in range(1,85):
        for d in (-1,0,1): roots.append((1<<k)**3+d)
    for n in roots:
        r=new_root(n); assert r==cbrt(n) and r**3<=n<(r+1)**3
    pairs=[(rng.getrandbits(rng.randrange(256)),rng.choice((-1,1))*rng.getrandbits(rng.randrange(256))) for _ in range(10000)]
    pairs += [(2**i+d,2**j+e) for i in (124,125,126,254) for j in (82,83,84,254) for d in (-1,0,1) for e in (-1,0,1)]
    for q,p in pairs: assert new_rad(q,p)==scaled_rad(q,p)
    print(f'Root: {len(roots)} exact matches; discriminant: {len(pairs)} exact matches.')
    print(f'Microbenchmark grid: {len(list(cases()))} inputs.')
if __name__=='__main__': main()
