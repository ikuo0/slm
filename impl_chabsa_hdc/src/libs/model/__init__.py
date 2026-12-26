"""ミニバッチ学習と保存モデルによる次トークン推定。"""

from __future__ import annotations

import argparse
import json
import time
import zipfile
from tempfile import TemporaryDirectory
from collections.abc import Iterator, Callable
from pathlib import Path
from typing import NamedTuple

import numpy as np
import sentencepiece as sp
from scipy import sparse
from . import elm, optimizer_stats
from ..features import DEFAULT_HDC_CONTEXT_LENGTH, Context
from ..tokenize_text import WINDOW, encode_context

DEFAULT_BATCH_SIZE = 8192
DEFAULT_EPOCHS = 100
DEFAULT_MIN_DELTA = 0.0001
DEFAULT_PATIENCE = 10
DEFAULT_HIDDEN = ((256, "relu"), (256, "relu"))


def parse_hidden_param(value: str) -> tuple[int, str]:
    """隠れ層1つ分のユニット数と活性化関数を検証する。"""
    size, _, activation = value.partition(",")
    activation = activation.strip().lower()
    if (
        not size.strip().isdecimal()
        or int(size) < 1
        or not activation
        or "," in activation
    ):
        raise argparse.ArgumentTypeError(
            "正の整数,活性化関数 の形式で指定してください（例 256,relu）"
        )
    from tensorflow import keras

    try:
        keras.activations.get(activation)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"未対応の活性化関数です {activation}"
        ) from exc
    return int(size), activation


def add_hidden_option(parser: argparse.ArgumentParser) -> None:
    """単体実行とパイプラインで共通の隠れ層指定を登録する。"""
    parser.add_argument(
        "--hidden-param",
        action="append",
        type=parse_hidden_param,
        default=[],
        metavar="UNITS,ACTIVATION",
        help="入力側から1層ずつ指定（繰り返し可、省略時は256,reluを2層）",
    )


def _min_delta(value: str | float) -> float:
    delta = float(value)
    if not np.isfinite(delta) or delta < 0:
        raise ValueError("min_delta は0以上の有限値を指定してください")
    return delta


def _positive_int(value: str | int) -> int:
    count = int(value)
    if count < 1 or (not isinstance(value, str) and count != value):
        raise ValueError("1以上の整数を指定してください")
    return count


class LearnOptions(NamedTuple):
    """隠れ層の初期化と活性化後の処理。"""

    layer_normalization: bool = True
    dropout: float = 0.0
    initializer: str | None = None
    elm: bool = False


def parse_learn_options(value: str) -> LearnOptions:
    """カンマ区切りの学習オプションを検証する。"""
    if value.strip().lower() == "none":
        return LearnOptions(layer_normalization=False)
    initializer = None
    seen = set()
    rate = 0.0
    for item in value.split(","):
        key, separator, raw = item.strip().lower().partition("=")
        key = key.strip()
        if key == "he_normal":
            key = "henormal"
        if key in seen:
            raise argparse.ArgumentTypeError(f"学習オプションが重複しています: {key}")
        seen.add(key)
        if key in ("henormal", "orthogonal", "lsuv") and not separator:
            if initializer is not None:
                raise argparse.ArgumentTypeError("初期化方式は1つだけ指定してください")
            initializer = key
            continue
        if key in ("layernormalization", "elm") and not separator:
            continue
        if key != "dropout":
            raise argparse.ArgumentTypeError(f"無効な学習オプションです: {item}")
        try:
            rate = float(raw) if separator else 0.1
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                "Dropout には数値を指定してください"
            ) from exc
        if not 0 <= rate < 1:
            raise argparse.ArgumentTypeError("Dropout は0以上1未満で指定してください")
    return LearnOptions("layernormalization" in seen, rate, initializer, "elm" in seen)


def add_training_options(parser: argparse.ArgumentParser) -> None:
    """学習を行うすべての CLI で同じ設定を使う。"""
    add_hidden_option(parser)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--beta-1", type=float, default=0.9)
    parser.add_argument("--beta-2", type=float, default=0.999)
    parser.add_argument("--precision", choices=["mixed_float16", "float32"])
    parser.add_argument("--log-optimizer-stats", action="store_true")
    parser.add_argument(
        "--training-options",
        "--learn-options",
        dest="learn_options",
        type=parse_learn_options,
        default=LearnOptions(),
        help="カンマ区切りで HeNormal / Orthogonal / LSUV のいずれか、ELM（出力層初期化）、LayerNormalization、Dropout=率 を指定（既定 LayerNormalization のみ、none で無効）",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument(
        "--batch-size",
        type=_positive_int,
        help=f"1バッチのサンプル数（新規は既定{DEFAULT_BATCH_SIZE}、再開時は指定した場合のみ上書き）",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--min-delta",
        type=_min_delta,
        default=DEFAULT_MIN_DELTA,
        help="前エポックからの学習 loss の改善幅の閾値（既定 %(default)s）",
    )
    parser.add_argument(
        "--patience",
        type=_positive_int,
        default=DEFAULT_PATIENCE,
        help="閾値未満の改善が連続すると停止する回数（既定 %(default)s）",
    )


def _inference(
    input_model: Path,
    input_basis: Path,
    codec: sp.SentencePieceProcessor,
    ids: list[int],
) -> tuple[Callable[[], Context], Callable[[Context], np.ndarray]]:
    """モデルと基底を共有し、サンプルごとに文脈を初期化する。"""
    from tensorflow import keras

    model = keras.models.load_model(input_model, compile=False)
    with np.load(input_basis) as basis:
        if "bos" not in basis or int(basis["bos"]) != codec.bos_id():
            raise ValueError("開始記号が一致しません。トークン化から再学習してください")
        vectors = basis["vectors"]
        weight = str(basis["weight"])
        # 旧形式では保持長は1000固定。次元数は基底の列数から取得する。
        length = int(basis.get("hdc_context_length", DEFAULT_HDC_CONTEXT_LENGTH))

    def new_context() -> Context:
        ctx = Context(vectors, ids[:WINDOW], weight, length)
        for token in ids[WINDOW:]:
            ctx.add(token)
        return ctx

    def probabilities(ctx: Context) -> np.ndarray:
        return model(ctx.row()[None], training=False).numpy()[0]

    return new_context, probabilities


MAX_TOKENS = 1000


def _power(value: str | float) -> str | float:
    if value == "greedy":
        return value
    power = float(value)
    if not np.isfinite(power) or power <= 0:
        raise ValueError("prob-power は greedy または正の有限値です")
    return power


def add_top_n_option(
    parser: argparse.ArgumentParser, default: int | None = None
) -> None:
    """次の1トークンの表示候補数を指定する。"""
    parser.add_argument(
        "--top-n",
        type=_positive_int,
        default=default,
        help="次の1トークンだけを推定し、確率上位N件を表示",
    )


def add_generation_options(parser: argparse.ArgumentParser) -> None:
    """単体生成とパイプラインで共通の選択方法を登録する。"""
    parser.add_argument("--seed", type=int, help="生成時の乱数シード")
    parser.add_argument(
        "--num-sample", type=_positive_int, default=1, help="生成件数（既定1）"
    )
    parser.add_argument(
        "--prob-power",
        type=_power,
        metavar="greedy|POWER",
        help="greedy は最高確率の1件。正数なら確率をべき乗して抽選（省略時は1件ならgreedy、複数なら1.0）",
    )


def _sample_weights(probs: np.ndarray, power: float) -> np.ndarray:
    """最大値でスケールしてからべき乗し、総和を1にする。"""
    weights = probs.astype(np.float64)
    weights = (weights / weights.max()) ** power
    return weights / weights.sum()


def generate(
    input_model: Path,
    input_sp: Path,
    input_basis: Path,
    output_text: Path,
    prompt: str,
    num_sample: int = 1,
    prob_power: str | float | None = None,
    seed: int | None = None,
) -> dict:
    """同じ開始文から独立に生成し、各列を EOS または上限で打ち切る。"""
    num_sample = _positive_int(num_sample)
    if prob_power is None:
        prob_power = "greedy" if num_sample == 1 else 1.0
    power = _power(prob_power)
    if power == "greedy":
        num_sample = 1
    codec = sp.SentencePieceProcessor(model_file=str(input_sp))
    ids = encode_context(codec, prompt)
    count = len(ids) - WINDOW
    if count > MAX_TOKENS:
        raise ValueError(
            f"プロンプトは{MAX_TOKENS}トークン以内で指定してください（現在{count}）"
        )
    if count < MAX_TOKENS:
        new_context, probabilities = _inference(input_model, input_basis, codec, ids)
    rng = np.random.default_rng(seed)
    newline = codec.piece_to_id("<n>")
    texts, samples = [], []
    for index in range(1, num_sample + 1):
        generated = []
        reason = "max_tokens"
        if count < MAX_TOKENS:
            ctx = new_context()
            for _ in range(MAX_TOKENS - count):
                probs = probabilities(ctx)
                if power == "greedy":
                    token = int(np.argmax(probs))
                else:
                    token = int(rng.choice(len(probs), p=_sample_weights(probs, power)))
                if token == codec.eos_id():
                    reason = "eos"
                    break
                generated.append(token)
                ctx.add(token)

        # 先頭の空白を SentencePiece に除去されないよう、改行記号を仮置きする。
        suffix = codec.decode([newline, *generated])[len("<n>") :].replace("<n>", "\n")
        label = f"SAMPLE{index}" if reason == "eos" else f"SAMPLE {index}(no eos)"
        texts.append(f"{label}: {prompt}{suffix}")
        samples.append(
            dict(
                generated_tokens=len(generated),
                total_tokens=count + len(generated),
                stop_reason=reason,
            )
        )
    output_text.write_text("\n\n".join(texts), encoding="utf8")
    stats = dict(
        prompt_tokens=count,
        num_sample=num_sample,
        prob_power=power,
        samples=samples,
        seed=seed,
    )
    if num_sample == 1:
        stats.update(samples[0])
    return stats


def predict(
    input_model: Path,
    input_sp: Path,
    input_basis: Path,
    output_predictions: Path,
    prompt: str = "当連結会計年度における",
    top_n: int = 5,
) -> dict:
    top_n = _positive_int(top_n)
    codec = sp.SentencePieceProcessor(model_file=str(input_sp))
    new_context, probabilities = _inference(
        input_model, input_basis, codec, encode_context(codec, prompt)
    )
    probs = probabilities(new_context())
    top = [
        dict(id=int(i), piece=codec.id_to_piece(int(i)), probability=float(probs[i]))
        for i in probs.argsort()[::-1][:top_n]
    ]
    result = dict(prompt=prompt, top=top)
    output_predictions.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8"
    )
    return result


def _check_weights(path: Path) -> None:
    """保存中断で設定だけが残ったモデルを検出する。"""
    with zipfile.ZipFile(path) as archive:
        if not any(
            name.endswith((".weights.h5", ".weights.npz"))
            for name in archive.namelist()
        ):
            raise ValueError(
                f"{path} に学習済みの重みがありません。正常なバックアップを復元するか、--resume を外して再学習してください。"
            )


def _save_checkpoint(
    model, output_model: Path, output_metadata: Path, state: dict
) -> None:
    """同じファイルシステムで書き込みを完了してから保存先を置換する。"""
    with TemporaryDirectory(dir=output_model.parent) as model_dir, TemporaryDirectory(
        dir=output_metadata.parent
    ) as meta_dir:
        staged = Path(model_dir) / output_model.name
        metadata = Path(meta_dir) / output_metadata.name
        model.save(staged)
        _check_weights(staged)
        metadata.write_text(json.dumps(state, indent=2))
        staged.replace(output_model)
        metadata.replace(output_metadata)


def _lsuv(model, x):
    """隠れ層の活性化直後の分散を、後続の正規化や Dropout の前に調整する。"""
    import tensorflow as tf
    from tensorflow import keras

    indices = np.random.default_rng(42).choice(
        x.shape[0], min(256, x.shape[0]), replace=False
    )
    inputs = tf.convert_to_tensor(x[indices].toarray(), dtype=tf.float32)
    reports = []
    for layer in model.layers[:-1]:
        if not isinstance(layer, keras.layers.Dense):
            inputs = layer(inputs, training=False)
            continue
        for updates in range(11):
            outputs = layer(inputs)
            variance = float(tf.math.reduce_variance(outputs).numpy())
            if not np.isfinite(variance):
                raise ValueError(f"LSUV: {layer.name} の分散が非有限値です")
            if abs(variance - 1) <= 0.1 or variance < 1e-12 or updates == 10:
                break
            layer.kernel.assign(layer.kernel / np.sqrt(variance))
        converged = abs(variance - 1) <= 0.1
        reports.append(
            dict(
                layer=layer.name,
                variance=variance,
                updates=updates,
                converged=converged,
            )
        )
        print(
            f"LSUV {layer.name} 分散={variance:.5f} 更新={updates} 収束={converged}",
            flush=True,
        )
        inputs = outputs
    return reports


def _mixed_model(model):
    """既存のFP32モデルを変換し、Adamの反復数とモーメントを維持する。"""
    from tensorflow import keras

    if isinstance(model.optimizer, keras.optimizers.LossScaleOptimizer):
        return model
    layers = [keras.Input(model.input_shape[1:], dtype="float16")]
    for layer in model.layers:
        config = layer.get_config()
        config["dtype"] = "mixed_float16"
        if layer is model.layers[-1]:
            config["activation"] = "linear"
        layers.append(type(layer).from_config(config))
    layers.append(keras.layers.Activation("softmax", dtype="float32"))
    mixed = keras.Sequential(layers)
    mixed.set_weights(model.get_weights())
    adam = type(model.optimizer).from_config(model.optimizer.get_config())
    optimizer = keras.optimizers.LossScaleOptimizer(adam, initial_scale=1024)
    mixed.compile(optimizer, "sparse_categorical_crossentropy", metrics=["accuracy"])
    optimizer.build(mixed.trainable_variables)
    if model.optimizer.built:
        adam.set_weights(model.optimizer.variables)
    return mixed


def _sparse_dataset(x, y, order, batch_size):
    """CSRから非ゼロ位置と値だけを転送し、次のバッチをGPUに先読みする。"""
    import tensorflow as tf

    def batches():
        for start in range(0, len(order), batch_size):
            ids = order[start : start + batch_size]
            batch = x[ids].tocoo(copy=False)
            positions = batch.row * x.shape[1] + batch.col
            yield positions, batch.data, y[ids]

    dataset = tf.data.Dataset.from_generator(
        batches,
        output_signature=(
            tf.TensorSpec((None,), tf.int32),
            tf.TensorSpec((None,), tf.float32),
            tf.TensorSpec((None,), tf.int32),
        ),
    )
    return dataset.apply(
        tf.data.experimental.prefetch_to_device("/GPU:0", buffer_size=1)
    )


def _expand_batch(positions, values, labels, width, dtype="float16"):
    import tensorflow as tf

    flat = tf.scatter_nd(
        positions[:, None], tf.cast(values, dtype), [tf.size(labels) * width]
    )
    return tf.reshape(flat, (-1, width))


def _gpu_epoch(model, train_step, x, y, order, batch_size):
    import tensorflow as tf

    model.reset_metrics()
    for positions, values, labels in _sparse_dataset(x, y, order, batch_size):
        with tf.device("/GPU:0"):
            dense = _expand_batch(positions, values, labels, x.shape[1], model.inputs[0].dtype)
            logs = train_step((dense, labels))
    return {key: float(value.numpy()) for key, value in logs.items()}


def _evaluate_initial(model, x, y, batch_size):
    """重み更新前に全訓練行を推論し、端数も含む集計を返す。"""
    start = time.monotonic()
    model.reset_metrics()
    for offset in range(0, len(y), batch_size):
        rows = slice(offset, offset + batch_size)
        # test_step は各バッチの標本数で重み付けした累積指標を返す。
        logs = model.test_step((x[rows].toarray(), y[rows]))
    metrics = {key: float(value.numpy()) for key, value in logs.items()}
    model.reset_metrics()
    if not all(np.isfinite(v) for v in metrics.values()):
        raise FloatingPointError("初期化直後の評価指標が非有限値です")
    return dict(**metrics, samples=len(y), seconds=time.monotonic() - start)


def train(
    input_x: Path,
    input_y: Path,
    input_sp: Path,
    output_model: Path,
    output_metadata: Path,
    epochs: int = DEFAULT_EPOCHS,
    resume: bool = False,
    hidden_param: list[tuple[int, str]] | None = None,
    min_delta: float = DEFAULT_MIN_DELTA,
    patience: int = DEFAULT_PATIENCE,
    batch_size: int | None = None,
    learn_options: LearnOptions = LearnOptions(),
    learning_rate: float = 0.001,
    beta_1: float = 0.9,
    beta_2: float = 0.999,
    precision: str | None = None,
    log_optimizer_stats: bool = False,
) -> dict:
    import tensorflow as tf
    from tensorflow import keras

    if resume:
        state = json.loads(output_metadata.read_text())
        for key in ("start", "end", "seconds", "inputs", "outputs", "prediction"):
            state.pop(key, None)
        input_x, input_y, input_sp, output_model = map(Path, state["training_paths"])
        epochs = state["epochs"]
        completed = len(state["history"])
        print(f"再開先 {output_model}（{completed}/{epochs} エポック完了）", flush=True)
        _check_weights(output_model)
        if completed >= epochs or state["stale"] >= state["patience"]:
            reason = (
                "最大エポック数に到達" if completed >= epochs else "早期終了条件に到達"
            )
            print(f"{reason}したため追加学習は行いません。", flush=True)
            return state
        model = keras.models.load_model(output_model)
    else:
        if epochs < 1:
            raise ValueError("epochs は1以上です")
        state = dict(
            training_paths=[
                str(p.resolve()) for p in (input_x, input_y, input_sp, output_model)
            ],
            epochs=epochs,
            history=[],
            stale=0,
            min_delta=_min_delta(min_delta),
            patience=_positive_int(patience),
        )
    if batch_size is None:
        batch_size = state.get("batch_size", 256) if resume else DEFAULT_BATCH_SIZE
    batch_size = _positive_int(batch_size)
    state["batch_size"] = batch_size
    x, y = sparse.load_npz(input_x), np.load(input_y)
    state["samples"] = len(y)
    state["steps_per_epoch"] = (len(y) + batch_size - 1) // batch_size
    if not resume:
        keras.utils.set_random_seed(42)
        vocab = len(sp.SentencePieceProcessor(model_file=str(input_sp)))
        layers = [keras.Input((x.shape[1],))]
        init = {
            None: "glorot_uniform",
            "henormal": "he_normal",
            "orthogonal": "orthogonal",
            "lsuv": "orthogonal",
        }[learn_options.initializer]
        for units, activation in hidden_param or DEFAULT_HIDDEN:
            layers.append(
                keras.layers.Dense(
                    units, activation=activation, kernel_initializer=init
                )
            )
            if learn_options.layer_normalization:
                layers.append(keras.layers.LayerNormalization())
            if learn_options.dropout:
                layers.append(keras.layers.Dropout(learn_options.dropout))
        layers.append(keras.layers.Dense(vocab, activation="softmax"))
        model = keras.Sequential(layers)
        state["learn_options"] = learn_options._asdict()
        if learn_options.initializer == "lsuv":
            state["lsuv"] = _lsuv(model, x)
        if learn_options.elm:
            state["elm"] = elm.initialize(model, x, y, batch_size)
        if not (0 < learning_rate < float("inf") and 0 <= beta_1 < 1 and 0 <= beta_2 < 1):
            raise ValueError("学習率は正の有限値、β は0以上1未満で指定してください")
        adam = keras.optimizers.Adam(learning_rate, beta_1=beta_1, beta_2=beta_2)
        model.compile(adam, "sparse_categorical_crossentropy", metrics=["accuracy"])

    gpu = bool(tf.config.list_logical_devices("GPU"))
    if resume:
        precision = state.get("precision", precision)
        log_optimizer_stats = state.get("log_optimizer_stats", log_optimizer_stats)
    if not gpu and (precision == "mixed_float16" or log_optimizer_stats):
        raise ValueError("混合精度・Adam 統計記録には GPU が必要です")
    if gpu:
        if batch_size * x.shape[1] > np.iinfo(np.int32).max:
            raise ValueError(
                "GPU展開のインデックス範囲を超えます。バッチサイズを下げてください"
            )
        if precision != "float32":
            model = _mixed_model(model)
        elif precision == "float32":
            tf.config.experimental.enable_tensor_float_32_execution(False)
        if log_optimizer_stats:
            step, fields = optimizer_stats.instrument(model)
            compiled = tf.function(step, jit_compile=True, reduce_retracing=True)
            rows = []

            def train_step(data):
                logs, stats = compiled(data)
                rows.append(stats)
                return logs
        else:
            train_step = tf.function(model.train_step, jit_compile=True, reduce_retracing=True)
    opt = getattr(model.optimizer, "inner_optimizer", model.optimizer)
    state["adam"] = {k: opt.get_config()[k] for k in ("learning_rate", "beta_1", "beta_2", "epsilon")}
    state["precision"] = precision
    state["log_optimizer_stats"] = log_optimizer_stats
    settings = dict(
        batch_size=batch_size,
        mixed_precision=isinstance(
            model.optimizer, keras.optimizers.LossScaleOptimizer
        ),
        gpu_sparse=gpu,
        gpu_prefetch=gpu,
    )
    state.setdefault("training_runs", []).append(
        dict(start_epoch=len(state["history"]) + 1, **settings)
    )
    print(
        f"学習設定 {settings} Adam更新回数 {int(model.optimizer.iterations.numpy())}",
        flush=True,
    )

    if not resume:
        initial = _evaluate_initial(model, x, y, batch_size)
        state["epoch0"] = initial
        print(
            f"Epoch 0/{epochs} (初期化直後、訓練データ全件)\n"
            f"{state['steps_per_epoch']} steps - {initial['seconds']:.1f}s "
            f"- accuracy: {initial['accuracy']:.6f} - loss: {initial['loss']:.6f}",
            flush=True,
        )

    # 旧モデルの再開時も保存済みの実際の構成を記録する。
    state["hidden_layers"] = [
        dict(units=layer.units, activation=layer.get_config()["activation"])
        for layer in [l for l in model.layers if isinstance(l, keras.layers.Dense)][:-1]
    ]
    for epoch in range(len(state["history"]), epochs):
        if state["stale"] >= state["patience"]:
            break
        order = np.random.default_rng(epoch).permutation(len(y))

        print(f"Epoch {epoch + 1}/{epochs}", flush=True)
        start_time = time.monotonic()
        if gpu:
            metrics = _gpu_epoch(model, train_step, x, y, order, batch_size)
            print(
                f"{state['steps_per_epoch']} steps - {time.monotonic()-start_time:.1f}s "
                f"- accuracy: {metrics['accuracy']:.4f} - loss: {metrics['loss']:.4f}",
                flush=True,
            )
        else:

            def batches() -> Iterator[tuple[np.ndarray, np.ndarray]]:
                for start in range(0, len(y), batch_size):
                    ids = order[start : start + batch_size]
                    yield x[ids].toarray(), y[ids]

            dataset = tf.data.Dataset.from_generator(
                batches,
                output_signature=(
                    tf.TensorSpec((None, x.shape[1]), tf.float32),
                    tf.TensorSpec((None,), tf.int32),
                ),
            )
            dataset = dataset.apply(
                tf.data.experimental.assert_cardinality(state["steps_per_epoch"])
            )
            history = model.fit(
                dataset.prefetch(1), epochs=1, shuffle=False, verbose=2
            ).history
            metrics = {k: float(v[0]) for k, v in history.items()}
        if not all(np.isfinite(v) for v in metrics.values()):
            raise FloatingPointError(
                "学習指標が非有限値のため直前のチェックポイントを保持します"
            )
        if log_optimizer_stats:
            optimizer_stats.append_epoch(output_metadata.with_name("optimizer_stats.csv"),
                                         epoch + 1, fields, tf.stack(rows).numpy())
            rows.clear()
        improvement = state.get("last_loss", float("inf")) - metrics["loss"]
        state["stale"] = state["stale"] + 1 if improvement < state["min_delta"] else 0
        state["last_loss"] = metrics["loss"]
        state["history"].append(metrics)
        _save_checkpoint(model, output_model, output_metadata, state)
    return state
