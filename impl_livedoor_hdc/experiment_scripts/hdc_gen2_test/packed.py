"""SR8000 adapter for the signed HDC features used in this experiment."""
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import tensorflow as tf
from scipy import sparse
from libs import model as m,features
from pipelines import SR8000,common

normal_features=features.run
load_csr=sparse.load_npz
lookup=(((np.arange(256)[:,None] >> np.arange(0,8,2)) & 3)-1).astype(np.int8)

def build(input_tokens,output_x,output_y,output_basis,weight,seed,hdc_dim,hdc_context_length,threads):
    assert input_tokens.read_bytes()==(Path('hdc_0/SR1000/tokens.json')).read_bytes()
    assert hdc_dim % 4==0 and weight=='inverse'
    stats=normal_features(input_tokens,output_x,output_y,output_basis,weight=weight,
                          seed=seed,hdc_dim=0,hdc_context_length=hdc_context_length,threads=threads)
    data=json.loads(input_tokens.read_text())
    y=np.load(output_y)
    vectors=np.random.default_rng(seed).integers(0,2,(data['vocab'],hdc_dim),dtype=np.int8)*2-1
    np.savez(output_basis,vectors=vectors,bos=data['bos'],eos=data['eos'],weight=weight,
             hdc_dim=hdc_dim,hdc_context_length=hdc_context_length)
    packed=np.lib.format.open_memmap(output_x.with_name('packed.npy'),mode='w+',dtype='uint8',shape=(len(y),hdc_dim//4))
    buf=np.empty((4096,hdc_dim),np.uint8)
    offset=0
    for i,ids in enumerate(data['documents'].values()):
        ctx=features.Context(vectors,ids[:32],weight,hdc_context_length)
        assert np.array_equal(y[offset:offset+len(ids)-32],ids[32:])
        for start in range(32,len(ids),len(buf)):
            tokens=ids[start:start+len(buf)]
            a=buf[:len(tokens)]
            for k,token in enumerate(tokens):
                a[k]=np.sign(ctx.state)+1
                if k in (0,32,1000,1001):np.testing.assert_array_equal(a[k].astype('int8')-1,ctx.row()[len(vectors):])
                ctx.add(token)
            block=a[:,0::4]|(a[:,1::4]<<2)|(a[:,2::4]<<4)|(a[:,3::4]<<6)
            if i%100==0:
                assert np.array_equal(lookup[block].reshape(a.shape)+1,a)
            packed[offset:offset+len(tokens)]=block
            offset+=len(tokens)
        if i%1000==0:print('documents',i,'rows',offset)
    assert offset==len(y)
    packed.flush()
    stats.update(dimensions=len(vectors)+hdc_dim,hdc_dim=hdc_dim,packed=str(output_x.with_name('packed.npy')))
    return stats

class Packed:
    def __init__(self,path):
        self.local=load_csr(path)
        self.h=np.load(path.with_name('packed.npy'),mmap_mode='r')
        assert self.local.shape[0]==self.h.shape[0]
        self.shape=(self.local.shape[0],self.local.shape[1]+self.h.shape[1]*4)

def epoch(net,train_step,x,y,order,batch_size):
    def batches():
        for start in range(0,len(y),batch_size):
            ids=order[start:start+batch_size]
            b=x.local[ids].tocoo(copy=False)
            yield b.row*x.local.shape[1]+b.col,b.data,x.h[ids],y[ids]
    ds=tf.data.Dataset.from_generator(batches,output_signature=(
        tf.TensorSpec((None,),tf.int32),tf.TensorSpec((None,),tf.float32),
        tf.TensorSpec((None,x.h.shape[1]),tf.uint8),tf.TensorSpec((None,),tf.int32)))
    ds=ds.apply(tf.data.experimental.prefetch_to_device('/GPU:0',buffer_size=1))
    net.reset_metrics()
    with tf.device('/GPU:0'):
        table=tf.constant(lookup,tf.float16)
        for idx,(pos,vals,h,labels) in enumerate(ds):
            decoded=tf.reshape(tf.gather(table,tf.cast(h,tf.int32)),[-1,x.h.shape[1]*4])
            inputs=tf.concat((m._expand_batch(pos,vals,labels,x.local.shape[1]),decoded),axis=1)
            if idx==0 and int(net.optimizer.iterations.numpy())==0:
                ids=order[:8]
                ref=np.hstack((x.local[ids].toarray(),lookup[x.h[ids]].reshape(8,-1))).astype(np.float16)
                np.testing.assert_array_equal(inputs[:8].numpy(),ref)
                print('Packed features verified',ref.shape)
            logs=train_step((inputs,labels))
            del inputs,decoded
    return {k:float(v.numpy()) for k,v in logs.items()}

assert tf.config.list_logical_devices('GPU')
with patch.object(features,'run',build),patch.object(m.sparse,'load_npz',Packed),patch.object(m,'_gpu_epoch',epoch):
    common.main('SR8000',SR8000.run)
