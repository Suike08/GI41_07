"""HAL校舎写真の収集・品質検査（Python 3.10）。

python -m pip install icrawler pillow numpy
python hal_crawl.py
枚数を変更して収集: python hal_crawl.py --max-per-query 40
既存画像のみ検査: python hal_crawl.py --source hal_train
目視除外リストも適用: python hal_crawl.py --source hal_train --exclude-list hal_data_review/exclusions.csv --output hal_curated

出力先のreview.htmlまたはoh/nh/thフォルダで別の建物・CG・室内・文字中心の画像を目視確認し、
不要なjpgを削除してから python hal_learn.py を実行。
検索キーワードや品質検査だけでは、正しい校舎かどうかを保証できない。
標準の保存先は、このスクリプトと同じ場所のhal_train/oh・nh・th。
既存のhal_trainは日時付きフォルダへ退避する。collection.csvに検査結果を記録。
参考: https://icrawler.readthedocs.io/en/latest/
"""

import argparse
import csv
import hashlib
import html
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

QUERIES = {
    'oh': [
        'HAL大阪 梅田 校舎 外観',
        '大阪モード学園 HAL大阪 総合校舎 外観',
        '大阪モード学園 ビル 外観 西梅田',
        '大阪モード学園 校舎 夜景',
        'HAL大阪 総合校舎 建物',
        '大阪モード学園 校舎 見上げ',
        'Osaka Mode Gakuen building exterior',
        'HAL Osaka campus building',
    ],
    'nh': [
        'モード学園スパイラルタワーズ 外観',
        'HAL名古屋 スパイラルタワーズ 建物',
        'スパイラルタワーズ 夜景 ライトアップ',
        'スパイラルタワーズ 見上げ 外観',
        'スパイラルタワーズ 名古屋駅 ビル',
        'スパイラルタワーズ 昼 外観',
        'Mode Gakuen Spiral Towers exterior',
        'Mode Gakuen Spiral Towers night',
    ],
    'th': [
        'モード学園コクーンタワー 外観',
        'HAL東京 コクーンタワー 建物',
        'コクーンタワー 新宿 夜景 ライトアップ',
        'コクーンタワー 見上げ 外観',
        'モード学園コクーンタワー 西新宿 ビル',
        'コクーンタワー 昼 青空 外観',
        'Mode Gakuen Cocoon Tower exterior',
        'Mode Gakuen Cocoon Tower night',
    ],
}
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
BASE_DIR = Path(__file__).resolve().parent


def fingerprint(image):
    """再圧縮・リサイズされた類似画像を検出する64bit dHash。"""
    pixels = np.asarray(image.convert('L').resize((9, 8)))
    return int.from_bytes(np.packbits(pixels[:, 1:] > pixels[:, :-1]).tobytes(), 'big')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='ネット収集せず既存フォルダを検査')
    parser.add_argument('--exclude-list', type=Path,
                        help='source_file,reason列のCSV。source_fileはsourceからの相対パス')
    parser.add_argument('--output', type=Path, default=BASE_DIR / 'hal_train')
    parser.add_argument('--max-per-query', type=int, default=35)
    parser.add_argument('--min-side', type=int, default=224)
    parser.add_argument('--hash-distance', type=int, default=4)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.source:
        args.source = args.source.resolve()
    if args.max_per_query < 1 or args.min_side < 1 or not 0 <= args.hash_distance <= 64:
        parser.error('枚数・最小辺は正数、hash-distance は0～64にしてください')
    if args.source and not all((args.source / c).is_dir() for c in QUERIES):
        parser.error('--source には oh, nh, th フォルダが必要です')
    exclusions = {}
    if args.exclude_list:
        if not args.source:
            parser.error('--exclude-list は --source と併用してください')
        with args.exclude_list.open(encoding='utf-8-sig', newline='') as f:
            exclusions = {row['source_file'].replace('\\', '/'): row['reason'] for row in csv.DictReader(f)}

    if args.output.exists():
        backup = args.output.with_name(
            f'{args.output.name}_backup_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}'
        )
        try:
            args.output.rename(backup)
            # --source hal_train の場合、退避後も元画像を読めるよう参照先を更新。
            if args.source and args.source.is_relative_to(args.output):
                args.source = backup / args.source.relative_to(args.output)
            print(f'既存の出力先を退避しました: {backup}')
        except PermissionError as exc:
            raise SystemExit(
                f'既存の {args.output} を退避できませんでした。'
                'エクスプローラーやブラウザで中のファイルを開いていれば閉じてから再実行してください。'
            ) from exc

    args.output.mkdir(parents=True)
    if args.source:
        sources = [(c, '', args.source / c) for c in QUERIES]
    else:
        from icrawler.builtin import BingImageCrawler
        sources = []
        raw = BASE_DIR / 'hal_raw' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        for label, queries in QUERIES.items():
            for index, query in enumerate(queries):
                folder = raw / label / str(index)
                folder.mkdir(parents=True, exist_ok=True)
                print(f'[{label}] 収集中 ({index + 1}/{len(queries)}): {query}')
                BingImageCrawler(downloader_threads=2, storage={'root_dir': str(folder)}).crawl(
                    keyword=query, filters={'type': 'photo'}, max_num=args.max_per_query,
                    min_size=(args.min_side, args.min_side))
                sources.append((label, query, folder))

    seen, records, cards, cross_duplicates = [], [], [], []
    for label in QUERIES:
        (args.output / label).mkdir()
    for label, query, folder in sources:
        for path in sorted(folder.rglob('*')):
            if path.suffix.lower() not in EXTENSIONS or not path.is_file():
                continue
            status, destination = 'accepted', ''
            relative = path.relative_to(args.source).as_posix() if args.source else ''
            if relative in exclusions:
                records.append([label, query, str(path), 'manual_reject: ' + exclusions[relative], ''])
                continue
            try:
                with Image.open(path) as source:
                    image = ImageOps.exif_transpose(source).convert('RGB')
                    image.load()
                w, h = image.size
                if min(w, h) < args.min_side:
                    status = 'small'
                elif max(w, h) / min(w, h) > 3:
                    status = 'extreme_aspect_ratio'
                elif np.asarray(image.convert('L')).std() < 8:
                    status = 'nearly_blank'
                else:
                    value = fingerprint(image)
                    match = next((item for item in seen
                                  if (item[1] ^ value).bit_count() <= args.hash_distance), None)
                    if match is not None:
                        matched_label, _, matched_dest, matched_src = match
                        if matched_label == label:
                            status = 'duplicate'
                        else:
                            status = f'cross_class_duplicate_review (matched {matched_label}: {matched_dest})'
                            cross_duplicates.append((label, str(path), matched_label, matched_dest, matched_src))
                    else:
                        digest = hashlib.sha256(image.tobytes()).hexdigest()[:24]
                        destination = f'{label}/{digest}.jpg'
                        seen.append((label, value, destination, str(path)))
                        image.save(args.output / destination, quality=95)
                        query_note = f'<br><span class="q">{html.escape(query)}</span>' if query else ''
                        cards.append(
                            f'<figure><img loading="lazy" src="{destination}" width="200">'
                            f'<figcaption>{label}: {digest}{query_note}</figcaption></figure>'
                        )
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                status = f'unreadable: {exc}'
            records.append([label, query, str(path), status, destination])

    with (args.output / 'collection.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['class', 'query', 'source_file', 'status', 'candidate'])
        writer.writerows(records)

    cross_section = ''
    if cross_duplicates:
        warning_cards = []
        for cur_label, cur_src, old_label, old_dest, _ in cross_duplicates:
            warning_cards.append(
                f'<figure class="warn"><img loading="lazy" src="{html.escape(old_dest)}" width="200">'
                f'<figcaption>保存済み: {html.escape(old_dest)} ({html.escape(old_label)})<br>'
                f'衝突した別クラス: {html.escape(cur_label)}<br>'
                f'元ファイル: {html.escape(cur_src)}</figcaption></figure>'
            )
        cross_section = (
            '<section class="alert"><h2>要目視確認: クラス間重複の疑い</h2>'
            '<p>以下の画像は先に採用されたクラスのフォルダに保存されています。'
            '誤ラベル側が残っている可能性があるため、正しい校舎か確認し、誤っていれば該当jpgを削除してください。</p>'
            '<div class="grid">' + ''.join(warning_cards) + '</div></section>'
        )

    (args.output / 'review.html').write_text(
        '<!doctype html><meta charset="utf-8"><title>HAL画像確認</title>'
        '<style>body{font-family:sans-serif}main,.grid{display:flex;flex-wrap:wrap}'
        'figure{margin:10px;max-width:220px}img{height:180px;object-fit:contain}'
        'figcaption{font-size:11px;word-break:break-all}.q{color:#666}'
        '.alert{border:2px solid #d93025;background:#fce8e6;padding:12px;margin-bottom:20px}'
        '.warn{background:#fff;padding:6px;border:1px solid #d93025}</style>'
        '<h1>学習前の目視確認</h1><p>oh=大阪 / nh=名古屋 / th=東京。'
        '別の校舎・CG・室内・文字中心の画像は該当jpgを削除してください。'
        '類似画像検出は近似的です。同じ写真の切り抜きも確認してください。</p>'
        + cross_section + '<main>' + ''.join(cards) + '</main>', encoding='utf-8')

    for label in QUERIES:
        print(f'{label}: {sum(r[0] == label and r[3] == "accepted" for r in records)} candidates')
    if cross_duplicates:
        print(f'\n[警告] 異なるクラス間で類似画像が {len(cross_duplicates)} 件検出されました。')
        print('先に採用された側が誤ラベルの可能性があるため、review.html先頭の赤枠セクションを必ず確認してください:')
        for cur_label, cur_src, old_label, old_dest, _ in cross_duplicates:
            print(f'  保存済み {old_label} ({old_dest}) <-> 除外 {cur_label} ({cur_src})')
    print(f'確認ページ: {(args.output / "review.html").resolve()}')
    if not cards:
        raise SystemExit('候補が0件です。検索結果・通信・ログを確認してください。')


if __name__ == '__main__':
    main()
