import json,time
from pathlib import Path
import numpy as np
from scipy import sparse
import tensorflow as tf
from libs import model as m
assert tf.config.list_logical_devices('GPU'), 'GPU unavailable'
assert Path('SR1100/metadata.json').exists()
hdc=np.load('SR1100/hdc.npy',mmap_mode='r')
local=sparse.load_npz('SR1100/local.npz')
assert hdc.shape==(local.shape[0],8000)
packed=np.load("SR1100/packed.npy",mmap_mode="r")
lookup=(((np.arange(256)[:,None] >> np.arange(0,8,2)) & 3)-1).astype(np.int8).view(np.int32).ravel()
class Features:
    shape=(local.shape[0],local.shape[1]+hdc.shape[1])
    def __getitem__(self,ids):
        return sparse.hstack((local[ids],sparse.csr_matrix(hdc[ids])),format='csr')

def epoch_gpu(model,train_step,x,y,order,batch_size):
    def batches():
        for start in range(0,len(order),batch_size):
            ids=order[start:start+batch_size]
            batch=local[ids].tocoo(copy=False)
            yield batch.row*local.shape[1]+batch.col,batch.data,lookup[packed[ids]].view(np.int8).reshape(len(ids),8000),y[ids]
    ds=tf.data.Dataset.from_generator(batches,output_signature=(
        tf.TensorSpec((None,),tf.int32),tf.TensorSpec((None,),tf.float32),
        tf.TensorSpec((None,8000),tf.int8),tf.TensorSpec((None,),tf.int32)))
    ds=ds.apply(tf.data.experimental.prefetch_to_device('/GPU:0',buffer_size=1))
    model.reset_metrics()
    for index,(pos,vals,h,labels) in enumerate(ds):
        with tf.device('/GPU:0'):
            inputs=tf.concat([m._expand_batch(pos,vals,labels,local.shape[1]),tf.cast(h,tf.float16)],axis=1)
            if index==0 and model.optimizer.iterations.numpy()==0:
                np.testing.assert_array_equal(inputs[:8].numpy(),x[order[:8]].toarray().astype(np.float16))
            logs=train_step((inputs,labels))
            del inputs
    return {key:float(val.numpy()) for key,val in logs.items()}

from unittest.mock import patch
p=Path('SR2000')
start=time.time()
with patch.object(m.sparse,'load_npz',return_value=Features()),patch.object(m,'_gpu_epoch',epoch_gpu):
    state=m.train(Path('SR1100/local.npz'),Path('SR1100/y.npy'),Path('SR1000/tokenizer.model'),p/'model.keras',p/'metadata.json',epochs=100,batch_size=8192,learn_options=m.parse_learn_options('LSUV,LayerNormalization'),resume=(p/'metadata.json').exists())
state.update(seconds=time.time()-start,hdc_file=str(Path('SR1100/hdc.npy').resolve()))
(p/'metadata.json').write_text(json.dumps(state,indent=2))
print('Completed',len(state['history']),state['history'][-1])
