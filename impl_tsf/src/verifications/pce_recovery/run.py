"""MLP reconstruction probes using exact full-vocabulary logits."""
import argparse
import csv
import json
from time import perf_counter
import numpy as np
import tensorflow as tf
from data import BASE, OUT, CORPORA, SEED, representations, bands

BATCH = 1024


def write(path, rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def network(dim, vocab):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    model = tf.keras.Sequential([tf.keras.Input(shape=(dim,)),
        tf.keras.layers.Dense(512,activation="relu"),
        tf.keras.layers.Dense(512,activation="relu"),tf.keras.layers.Dense(vocab)])
    opt = tf.keras.optimizers.Adam(learning_rate=0.003)
    opt.build(model.trainable_variables)

    @tf.function(reduce_retracing=True)
    def step(x,y):
        with tf.GradientTape() as tape:
            logits = model(x)
            loss = tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y,logits=logits))
        opt.apply_gradients(zip(tape.gradient(loss,model.trainable_variables),model.trainable_variables))
        return loss

    @tf.function(reduce_retracing=True)
    def evaluate(x,y):
        logits = model(x)
        ce = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y,logits=logits)
        return tf.math.top_k(logits,5).indices,ce
    return step,evaluate


def predict(evaluate,x,y):
    pairs=[evaluate(x[i:i+BATCH],y[i:i+BATCH]) for i in range(0,len(y),BATCH)]
    top,loss=[tf.concat(z,axis=0).numpy() for z in zip(*pairs)]
    if not np.isfinite(loss).all():
        raise ValueError("Nonfinite loss")
    return top,loss


def stats(y,top,loss,indices):
    match = top[indices]==y[indices,None]
    return dict(n=len(indices),acc=float(match[:,0].mean()),top5=float(match.any(1).mean()),
                loss=float(loss[indices].mean()))


def train(folder,code,vocab,x,y,checks,evals):
    folder.mkdir(exist_ok=True,parents=True)
    start=perf_counter()
    step,evaluate=network(x.shape[1],vocab)
    rng=np.random.default_rng(SEED)
    rows=[]
    x_tensor=tf.constant(x)
    y_tensor=tf.constant(y)
    for epoch in range(1,max(checks)+1):
        order=rng.permutation(len(y)).astype(np.int32)
        for i in range(0,len(y),BATCH):
            idx=order[i:i+BATCH]
            loss=step(tf.gather(x_tensor,idx),tf.gather(y_tensor,idx))
        if epoch not in checks:
            continue
        loss.numpy()
        for split,(ex,ey,groups) in evals.items():
            top,ce=predict(evaluate,ex,ey)
            for band,indices in groups.items():
                if len(indices):
                    rows.append(dict(code=code,epoch=epoch,split=split,band=band,
                                     **stats(ey,top,ce,indices)))
            if epoch==max(checks):
                np.savez(folder/f"{code}-{split}.npz",target=ey,top5=top,loss=ce)
            print(folder.name,code,epoch,split,round(np.mean(top[:,0]==ey),5),
                  round(perf_counter()-start,1),flush=True)
        write(folder/f"{code}.csv",rows)


def single(name):
    src=BASE/"alpha_sd"/name
    folder=OUT/name
    folder.mkdir(exist_ok=True,parents=True)
    table=np.load(src/"A05.table.npy")
    y=np.arange(len(table),dtype=np.int32)
    groups=bands(np.load(src/"frequency.npy"))
    unique=[]
    for code,x in representations(table).items():
        x=np.ascontiguousarray(x)
        unique.append(dict(code=code,dim=x.shape[1],unique=len(np.unique(x,axis=0)),
                           observed_unique=len(np.unique(x[groups["observed"]],axis=0))))
        write(folder/"unique.csv",unique)
        train(folder,code,len(table),x,y,[1,10,30,60,100],{"vocab":(x,y,groups)})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["single","sequence"])
    args=parser.parse_args()
    gpu=tf.config.list_physical_devices("GPU")
    if gpu:
        tf.config.experimental.set_memory_growth(gpu[0],True)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"environment.json").write_text(json.dumps(dict(tf=tf.__version__,numpy=np.__version__,
        gpu=tf.config.experimental.get_device_details(gpu[0]).get("device_name") if gpu else None,
        batch=BATCH,seed=SEED),indent=2))
    for name in CORPORA:
        if args.stage=="single":
            single(name)
        else:
            from sequence import sequence
            sequence(name,train)
