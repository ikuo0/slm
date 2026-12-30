"""Compile and run the deterministic CPU selectors."""
import ctypes as ct
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import subprocess

from common import (DF,HERE,MODELS,METHODS,MODES,PARTS,SLOTS,WIDTH,
                    load,np,sections)


def compile_selector():
    subprocess.run(["g++","-std=c++17","-O3","-shared","-fPIC",str(HERE/"select_slots.cpp"),
                    "-o",str(MODELS/"selector.so")],check=True)


def select(docs,idf,groups,race):
    ids=np.ascontiguousarray(np.concatenate(docs),dtype=np.int32)
    offsets=np.cumsum([0]+list(map(len,docs)),dtype=np.int64)
    groups=np.ascontiguousarray(groups,dtype=np.int32)
    n=len(idf)
    assert groups.shape==(7,n) and race.shape==(n,WIDTH)
    assert all(a.dtype==np.float64 and a.flags.c_contiguous for a in (idf,race))
    assert ids.min()>=0 and ids.max()<n
    for g,k in zip(groups,[128,128,128,64,32,16,8]):
        assert g.min()>=0 and g.max()<k
    out=np.full((len(METHODS),len(docs),WIDTH),-1,dtype=np.int32)
    fn=ct.CDLL(str(MODELS/"selector.so")).select_slots
    fn.restype=None
    fn.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*6
    fn(len(docs),n,*(a.ctypes.data for a in (ids,offsets,idf,groups,race,out)))
    return out


def build(job):
    mode,part=job
    docs=sections(load(DF/f"splits/{mode}.npz"),part)
    groups=np.vstack([np.load(MODELS/"hash.npy")]+[
        load(MODELS/f"k{k}.npz")["hard"] for k in (128,64,32,16,8)])
    out=select(docs,np.load(DF/"models/idf.npy"),groups,np.load(MODELS/"race.npy"))
    np.testing.assert_array_equal(np.sort(out[0],axis=1),np.sort(out[-1],axis=1))
    assert out.max()<32768 and (out>=0).any(axis=2).all()
    np.save(SLOTS/f"{mode}-{part}.npy",out.astype(np.int16))
    print(mode,part,flush=True)


if __name__=="__main__":
    compile_selector()
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(build,product(MODES,PARTS)))
