"""Adam の更新を層単位で集計する。重みとモーメント本体はデバイス上に残す。"""

import csv


def instrument(model):
    import tensorflow as tf

    opt = model.optimizer
    adam = getattr(opt, "inner_optimizer", opt)
    variables = model.trainable_variables
    if not opt.built:
        opt.build(variables)
    groups = []
    fields = ["updates", "scale_before", "scale_after", "skipped", "loss"]
    for layer in model.layers:
        indices = [i for i, v in enumerate(variables)
                   if any(v is param for param in layer.trainable_variables)]
        if indices:
            groups.append(indices)
            fields.extend(f"{layer.name}_{key}" for key in
                          ("grad", "m_before", "v_before", "m", "v", "weight", "delta", "relative"))

    def scale():
        return tf.identity(opt.dynamic_scale) if opt is not adam else tf.constant(1.)

    def step(data):
        x, y = data
        old = [tf.identity(v) for v in variables]
        m0 = [tf.identity(v) for v in adam._momentums]
        v0 = [tf.identity(v) for v in adam._velocities]
        count = tf.identity(adam.iterations)
        factor = scale()
        with tf.GradientTape() as tape:
            pred = model(x, training=True)
            loss = model.compute_loss(x=x, y=y, y_pred=pred, training=True)
            model._loss_tracker.update_state(loss, sample_weight=tf.shape(x)[0])
            scaled = opt.scale_loss(loss)
        grads = tape.gradient(scaled, variables)
        opt.apply_gradients(zip(grads, variables))
        values = [tf.cast(adam.iterations, tf.float32), factor, scale(),
                  tf.cast(tf.equal(adam.iterations, count), tf.float32), loss]
        delta = [v - w for v, w in zip(variables, old)]
        for indices in groups:
            def norm(tensors):
                return tf.linalg.global_norm([tf.identity(tensors[i]) for i in indices])
            weight = norm(old)
            change = norm(delta)
            values.extend([norm(grads) / factor, norm(m0), norm(v0),
                           norm(adam._momentums), norm(adam._velocities),
                           weight, change, tf.math.divide_no_nan(change, weight)])
        return model.compute_metrics(x, y, pred), tf.stack(values)

    return step, fields


def append_epoch(path, epoch, fields, rows):
    with path.open("w" if epoch == 1 else "a", newline="") as f:
        writer = csv.writer(f)
        if epoch == 1 or f.tell() == 0:
            writer.writerow(["epoch", "batch", *fields])
        for batch, row in enumerate(rows, 1):
            writer.writerow([epoch, batch, *row])
