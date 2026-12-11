"""hal_trainから学習し、配布hal_evaluate.py互換のhal_model.kerasを上書き保存。

VSCodeでこのファイルを開き「デバッグなしで実行」（Ctrl+F5）する。
コマンドライン引数は不要。下のRUN_MODE・DEVICE・BENCHMARK_REPEATSで動作を選ぶ。

GPUはLinux/WSL2のTensorFlow CUDA環境が必要（WindowsネイティブのTF2.21はCPUのみ）。
GPUを使う場合はVSCodeでWSL側のフォルダを開き、GPU対応のPythonを選択する。
このPCのGPU用Python: /home/ths30930/.venvs/hal-tf221/bin/python
計測は配布hal_evaluate.pyを変更せず別プロセスで実行する。
読み込み・描画処理・予測を含み、画面を閉じる待ち時間だけAggで除く。
"""

import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_FORCE_GPU_ALLOW_GROWTH', 'true')
os.environ.setdefault('KERAS_HOME', str(Path(__file__).resolve().parent / '.keras_cache'))

import cv2
import numpy as np
from PIL import Image, ImageOps

# --- 設定（VS Codeのデバッグなし実行時はここを変更） ---
RUN_MODE = 'train'          # 'train': 学習、'benchmark': 計測のみ、'train_and_benchmark': 学習後に計測
DEVICE = 'auto'             # 'auto': GPUがあれば使用、'cpu': CPU固定、'gpu': GPU必須
BENCHMARK_REPEATS = 3       # 配布hal_evaluate.pyの計測回数
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'hal_train'
TEST_DIR = BASE_DIR / 'hal_test'
MODEL_PATH = BASE_DIR / 'hal_model.keras'
BACKBONE = 'efficientnetv2'  # 'efficientnetv2' または 'mobilenet'
FEATURE_SIZE = 224           # 160 または 224
BATCH_SIZE = 16
VAL_SPLIT = 0.2
HASH_DISTANCE = 4
SEED = 42
STAGE1_EPOCHS = 20           # 拡張なし転移学習（ヘッドのみ）
STAGE2_EPOCHS = 20           # データ増強ありファインチューニング
FINE_TUNE_LAYERS = 30        # Stage2で解凍する末尾層数
REFIT_EPOCHS = 3             # 全データでの仕上げ学習（不要なら0）
# --------------------------------------------------------

CLASSES = ['oh', 'nh', 'th']
NAMES = ['HAL大阪', 'HAL名古屋', 'HAL東京']
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
SIZE = 64


def prepare_cuda_paths(device='auto'):
    if device == 'cpu' or not sys.platform.startswith('linux') or os.environ.get('HAL_CUDA_PATH_READY'):
        return
    packages = Path(sys.prefix) / 'lib' / f'python{sys.version_info.major}.{sys.version_info.minor}' / 'site-packages'
    libs = sorted((packages / 'nvidia').glob('*/lib'))
    if not libs:
        return
    libs += [packages / 'tensorflow', Path('/usr/lib/wsl/lib')]
    env = os.environ.copy()
    joined = ':'.join(str(p) for p in libs if p.is_dir())
    env['LD_LIBRARY_PATH'] = f"{joined}:{env.get('LD_LIBRARY_PATH', '')}".strip(':')
    env['PATH'] = str(Path(sys.prefix) / 'bin') + ':' + env.get('PATH', '')
    env['PYTHONUNBUFFERED'] = '1'
    env['HAL_CUDA_PATH_READY'] = '1'
    os.execve(sys.executable, [sys.executable, *sys.argv], env)


def read_bgr(path):
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f'読込失敗: {path}')
    return cv2.resize(img, (SIZE, SIZE)).astype(np.float32) / 255.0


def scan_and_dedup(folder):
    records = []
    for label, code in enumerate(CLASSES):
        paths = sorted(p for p in (folder / code).glob('*') if p.suffix.lower() in EXTENSIONS)
        if not paths:
            raise ValueError(f'{folder / code} に画像がありません')
        for p in paths:
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im).convert('RGB')
                pixels = im.width * im.height
                gray = np.asarray(im.convert('L').resize((9, 8)))
                dhash = int.from_bytes(np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes(), 'big')
            records.append((p, label, dhash, pixels))

    parents = list(range(len(records)))
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for i, (_, label, h, _) in enumerate(records):
        for j in range(i):
            if (h ^ records[j][2]).bit_count() <= HASH_DISTANCE:
                if label != records[j][1]:
                    raise ValueError(f'別クラスに類似画像: {records[i][0]} / {records[j][0]}')
                parents[root(i)] = root(j)

    groups = {}
    for i, r in enumerate(records):
        groups.setdefault(root(i), []).append(r)
    deduped = [max(g, key=lambda r: r[3]) for g in groups.values()]
    print(f'読込 {len(records)}枚 → 重複除去後 {len(deduped)}枚')
    return deduped


def make_dataset(tf, records, training=False):
    x = np.stack([read_bgr(r[0]) for r in records])
    y = np.array([r[1] for r in records], dtype=np.int32)
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if training:
        ds = ds.shuffle(len(records), seed=SEED, reshuffle_each_iteration=True)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def unfreeze_top(tf, base, top_n):
    frozen = (tf.keras.layers.BatchNormalization, tf.keras.layers.Normalization, tf.keras.layers.Rescaling)
    base.trainable = True
    for layer in base.layers:
        layer.trainable = False
    for layer in base.layers[-top_n:]:
        layer.trainable = not isinstance(layer, frozen)


def print_eval(title, model, records):
    x = np.stack([read_bgr(r[0]) for r in records])
    y = np.array([r[1] for r in records], dtype=np.int32)
    pred = model.predict(x, batch_size=BATCH_SIZE, verbose=0).argmax(axis=1)
    mat = np.zeros((3, 3), dtype=int)
    np.add.at(mat, (y, pred), 1)
    recalls = mat.diagonal() / np.maximum(mat.sum(axis=1), 1)
    print(f'\n[{title}]')
    for name, cnt, score in zip(NAMES, mat.sum(axis=1), recalls):
        print(f'  {name} ({cnt}枚): {score:.2%}')
    print(f'  平均認識率: {recalls.mean():.4f}\n混同行列:\n{mat}')


def benchmark_evaluator(repeats):
    """配布スクリプトの起動から終了までを同じPython環境で測る。"""
    evaluator = BASE_DIR / 'hal_evaluate.py'
    if not evaluator.is_file() or not MODEL_PATH.is_file():
        raise FileNotFoundError('計測にはhal_evaluate.pyとhal_model.kerasが必要です')
    env = dict(os.environ, MPLBACKEND='Agg', PYTHONIOENCODING='utf-8',
               TF_FORCE_GPU_ALLOW_GROWTH='true')
    durations = []
    for index in range(repeats):
        started = time.perf_counter()
        result = subprocess.run([sys.executable, str(evaluator)], cwd=BASE_DIR, env=env,
                                capture_output=True, text=True, encoding='utf-8', errors='replace')
        elapsed = time.perf_counter() - started
        print(f'\n--- 配布評価コード: {index + 1}/{repeats}回 ---')
        print(result.stdout.strip())
        if result.returncode:
            print(result.stderr, file=sys.stderr)
            raise RuntimeError(f'hal_evaluate.pyが終了コード{result.returncode}で失敗しました')
        durations.append(elapsed)
        print(f'起動から終了: {elapsed:.3f}秒')
    print(f'実行時間の中央値（{repeats}回）: {np.median(durations):.3f}秒')
    return durations


def main():
    if RUN_MODE not in ('train', 'benchmark', 'train_and_benchmark'):
        raise ValueError('RUN_MODEはtrain / benchmark / train_and_benchmarkから選んでください')
    if DEVICE not in ('auto', 'cpu', 'gpu'):
        raise ValueError('DEVICEはauto / cpu / gpuから選んでください')
    if not isinstance(BENCHMARK_REPEATS, int) or BENCHMARK_REPEATS < 1:
        raise ValueError('BENCHMARK_REPEATSは1以上の整数にしてください')
    if DEVICE == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    elif DEVICE == 'gpu' and sys.platform == 'win32':
        raise RuntimeError('Windows版TensorFlow 2.21はCUDA GPU非対応です。VSCodeをWSL側で開き、GPU対応Pythonを選んでCtrl+F5を実行してください。')
    prepare_cuda_paths(DEVICE)
    started = time.perf_counter()
    import tensorflow as tf

    gpus = tf.config.list_physical_devices('GPU')
    if DEVICE == 'gpu' and not gpus:
        raise RuntimeError('GPUが認識されません。Linux/WSL2のTensorFlow CUDA環境を確認してください。CPUへの自動切替は行いません。')
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)
    print(f'TensorFlow {tf.__version__} / device: {gpus if gpus else "CPU"}')
    print(f'実行モード: {RUN_MODE} / Python: {sys.executable}')
    if RUN_MODE == 'benchmark':
        benchmark_evaluator(BENCHMARK_REPEATS)
        return
    tf.keras.utils.set_random_seed(SEED)

    records = scan_and_dedup(DATA_DIR)
    rng = np.random.default_rng(SEED)
    train, val = [], []
    for label, name in enumerate(NAMES):
        items = [r for r in records if r[1] == label]
        rng.shuffle(items)
        n_val = min(len(items) - 1, max(1, round(len(items) * VAL_SPLIT)))
        val.extend(items[:n_val])
        train.extend(items[n_val:])
        print(f'  {name}: 学習 {len(items) - n_val} / 検証 {n_val}')

    train_ds = make_dataset(tf, train, training=True)
    val_ds = make_dataset(tf, val, training=False)
    counts = np.bincount([r[1] for r in train], minlength=3)
    class_weight = {i: len(train) / (3 * int(counts[i])) for i in range(3)}

    # --- 共有レイヤー構築（配布hal_evaluate.py互換: 64x64 BGR 0..1） ---
    if BACKBONE == 'efficientnetv2':
        base = tf.keras.applications.EfficientNetV2B0(
            include_top=False, weights='imagenet',
            input_shape=(FEATURE_SIZE, FEATURE_SIZE, 3), include_preprocessing=True)
        scaling = tf.keras.layers.Rescaling(255.0)
    else:
        base = tf.keras.applications.MobileNetV2(
            include_top=False, weights='imagenet',
            input_shape=(FEATURE_SIZE, FEATURE_SIZE, 3))
        scaling = tf.keras.layers.Rescaling(2.0, offset=-1.0)
    base.trainable = False

    bgr_to_rgb = tf.keras.layers.Conv2D(
        3, 1, use_bias=False, trainable=False, name='bgr_to_rgb',
        kernel_initializer=tf.keras.initializers.Constant(
            np.eye(3, dtype=np.float32)[::-1].reshape(1, 1, 3, 3)))
    resizing = tf.keras.layers.Resizing(FEATURE_SIZE, FEATURE_SIZE)
    pooling = tf.keras.layers.GlobalAveragePooling2D()
    dropout = tf.keras.layers.Dropout(0.35)
    classifier = tf.keras.layers.Dense(3, activation='softmax')
    augment = tf.keras.Sequential([
        tf.keras.layers.RandomRotation(0.03),
        tf.keras.layers.RandomTranslation(0.05, 0.05),
        tf.keras.layers.RandomZoom(0.12),
        tf.keras.layers.RandomBrightness(0.12, value_range=(0.0, 1.0)),
        tf.keras.layers.RandomContrast(0.15),
    ], name='augmentation')

    inp = tf.keras.Input((SIZE, SIZE, 3))
    def forward(x, use_dropout=True):
        x = base(scaling(resizing(bgr_to_rgb(x))), training=False)
        x = pooling(x)
        return classifier(dropout(x) if use_dropout else x)

    # Stage1(拡張なし) / Stage2(拡張あり) / 推論用 の3つで重みを共有
    stage1_model = tf.keras.Model(inp, forward(inp, use_dropout=True))
    stage2_model = tf.keras.Model(inp, forward(augment(inp), use_dropout=True))
    inference = tf.keras.Model(inp, forward(inp, use_dropout=False))

    def cbs():
        return [
            tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-7),
        ]

    # --- Stage 1: 拡張なし転移学習（ベース特徴の確立） ---
    print('\n--- Stage 1: 転移学習（データ拡張なし） ---')
    stage1_model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                         loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    stage1_model.fit(train_ds, validation_data=val_ds, epochs=STAGE1_EPOCHS,
                     class_weight=class_weight, callbacks=cbs())
    best_loss = stage1_model.evaluate(val_ds, verbose=0)[0]

    if MODEL_PATH.exists():
        backup = MODEL_PATH.with_name(f'{MODEL_PATH.stem}.backup_{datetime.now():%Y%m%d_%H%M%S}.keras')
        shutil.copy2(MODEL_PATH, backup)
        print(f'旧モデル退避: {backup}')
    inference.save(MODEL_PATH)

    # --- Stage 2: データ増強を追加してファインチューニング ---
    print('\n--- Stage 2: データ増強 + ファインチューニング ---')
    unfreeze_top(tf, base, FINE_TUNE_LAYERS)
    stage2_model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                         loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    stage2_model.fit(train_ds, validation_data=val_ds, epochs=STAGE2_EPOCHS,
                     class_weight=class_weight, callbacks=cbs())
    ft_loss = stage2_model.evaluate(val_ds, verbose=0)[0]
    used_stage2 = ft_loss < best_loss
    if used_stage2:
        inference.save(MODEL_PATH)
        print(f'Stage 2を採用 (val_loss: {best_loss:.4f} → {ft_loss:.4f})')
    else:
        print(f'Stage 1を保持 (val_loss: Stage1={best_loss:.4f} <= Stage2={ft_loss:.4f})')

    selected = tf.keras.models.load_model(MODEL_PATH, compile=False)
    print_eval('検証データ結果（仕上げ前）', selected, val)

    # --- 仕上げ学習（train + val 全データ、データ増強あり） ---
    if REFIT_EPOCHS > 0:
        inference.set_weights(selected.get_weights())
        if used_stage2:
            unfreeze_top(tf, base, FINE_TUNE_LAYERS)
        else:
            base.trainable = False
        all_counts = np.bincount([r[1] for r in records], minlength=3)
        all_weight = {i: len(records) / (3 * int(all_counts[i])) for i in range(3)}
        stage2_model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                             loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        stage2_model.fit(make_dataset(tf, records, training=True),
                         epochs=REFIT_EPOCHS, class_weight=all_weight)
        inference.save(MODEL_PATH)

    final_model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    print(f'\n保存完了: {MODEL_PATH.resolve()}')
    if TEST_DIR.exists():
        test_records = [(p, i, 0, 0) for i, c in enumerate(CLASSES)
                        for p in sorted((TEST_DIR / c).glob('*.jpg'))]
        print_eval('配布hal_test結果', final_model, test_records)
    print(f'学習・保存・評価の処理時間: {time.perf_counter() - started:.3f}秒')
    if RUN_MODE == 'train_and_benchmark':
        benchmark_evaluator(BENCHMARK_REPEATS)


if __name__ == '__main__':
    main()
