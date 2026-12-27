# 布の動きと厚み

[8本の見本と接写](preview/cloth-base-v1.zip)　[数値の根拠](sources.md)　[検査](checks/summary.csv)　[弱点](notes.md)　[直し方](直し方.md)

ZIP を展開して index.html を開くと、同じ風を受ける2枚を比べられる。ネット接続も外部プレーヤーも不要。各場面で「近くで見る」を押すと縁と織り目の接写に替わる。動画は無音の H.264、864 × 486、24 fps。各96コマ。

## 作る

Linux、Python 3.13、NumPy、Pillow、GNU Make、C++17 の g++、FFmpeg と ffprobe が必要。下記はこの README のあるフォルダに移動してから実行する。出力には毎回新しいパスを指定する。

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.5.5 scipy==1.18.1 Pillow==13.0.0
make -j2
python cloth.py drop --size 2.4 1.1 --weight linen --wind .3 --seed 2 --seconds 5 output/demo
python sequence.py output/demo
python render.py output/demo output/demo.mp4
python render.py output/demo output/close.jpg --detail
python render.py output/demo output/frame42.png --frame 42 --width 1920
```

最初のコマは 0。長さは 24 fps で最寄りのコマ数に丸める。既定は4秒、風の強さは 0.53、種は 2。wind は相対的な強さで 0〜1.5、size は布の基準幅と長さを m で指定する。寸法を変えると腕・寝台・支柱との位置関係も変わる。極端に短い動き、大きな布、異なる種では交差や急な移動の検査で止まることがある。検査を通らなかった形は確定しない。

|動作|幅 × 長さ m|既定の生地|内容|
|---|---:|---|---|
|drop|2.4 × 1.1|linen|指から離れ床に広がる|
|table|1.98 × 0.91|flax|台に掛かる、折る、広げる、巻く|
|curtain|2.56 × 2.10|wool|戸口に掛けた左右一対の間仕切り。幅は合計。通過に合わせて開閉|
|tent|4.4 × 2.85|goat|棟と側柱、張り綱のある天幕|
|sail|3.65 × 2.88|flax|横帆のふくらみ、風の抜け、巻き上げ|
|bed|2.02 × 1.35|quilt|掛け布と足元の羊毛の毛布|
|wash|1.05 × 1.05|silk|同じ色と寸法で山羊毛と比較。goat 指定時は比較用を silk にする|
|carry|0.245 × 1.36|wool|肩に掛けた毛織りと腕に掛けた亜麻。幅は折る前の基準幅|

生地名は silk 絹、linen 薄い亜麻、flax 厚い亜麻、wool 羊毛、goat 山羊毛、quilt 綿の掛け布。重さ、曲げと引張は [資料表](sources.md) に記載した。wind は主に風に当たる面で使う。台と寝台は動作のタイミングを優先する。

## 人物を使う2場面

curtain と carry は [Motion Base v1](https://github.com/proofgauge/morphstage/tree/04c5d26de57578b9077f57c6d362dd9416c1d42d) を別に用意する。ほかの6場面には不要。以下は Bash の例。

```bash
mkdir -p output
git clone --depth 1 --branch delivery-motion-base-v1 https://github.com/proofgauge/morphstage.git output/motion
export MOTION_BASE="$PWD/output/motion"
test "$(git -C "$MOTION_BASE" rev-parse HEAD)" = 04c5d26de57578b9077f57c6d362dd9416c1d42d
make -C "$MOTION_BASE"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

GNM Body 4.0 を初めて使う場合は、[利用条件](NOTICE.md) を確認し、[Motion Base の初回セットアップ](https://github.com/proofgauge/morphstage/blob/04c5d26de57578b9077f57c6d362dd9416c1d42d/README.md) の「最初の一回」で公式の重みを変換する。変換済みなら body.bin、body.json、parts.bin、rig.json のあるフォルダを GNM_DIR に指定する。人物は身長 1.70 m の歩行。Motion Base 側でも歩行を全コマ検査する。

```bash
export GNM_DIR="$MOTION_BASE/assets/gnm"
python cloth.py carry output/carry-test
python render.py output/carry-test output/walk.mp4
```

## 頂点の続きとして渡す

生成したフォルダごと渡す。X 右、Y 上、Z 手前のメートル座標。頂点の並びと三角形は最後まで同じ。NumPy のみで読み出せる。

```python
from sequence import Track
clip = Track('output/demo')
print(clip.layout)
p, faces, uv = clip.part('falling-linen')
print(p.shape, faces.shape, uv.shape)
at_one_second = p[24]
```

- vertices.npy は小端の float32、形は「コマ数、全部品の合計頂点数、3」。メモリーマップで一部分だけ読める。
- info.json の parts は名前、布かどうか、頂点の start と stop。stop を含めない。mesh.npz の f0、f1 などは部品内で0から始まる三角形。全体の添字にするときは start を加える。uv の最初の2列が素材の m 座標、3列目が縁までの距離。dye は線形 RGB、mat は面の種類。4 が縁、5 が飛び出した糸、10〜15 が織り。uv と dye は初期状態で固定する。
- view.npy は注視点 xyz、縦幅、方位角度、仰角ラジアンの順。checks.csv は各コマの検査値。
- 見本のカメラと織りの描画は render.py が受け持つ。Blender への変換は形状、動き、頂点色、UV と面種別を渡す。Blender 4.3.2 で確認。コマ1が配列の0。--whole を外すと布だけを取り込む。

```bash
blender -b -t 4 --factory-startup --offline-mode --python-exit-code 1 -P import_track.py -- output/demo output/demo.blend --whole
```

## 見本と試験を作り直す

同じシェルで実行。動画は libx264 を使う。実行時間と検査範囲は [検査メモ](notes.md) を参照。

```bash
set -e
python -m unittest -v test_cloth
actions=(drop table curtain tent sail bed wash carry)
for action in "${actions[@]}"; do
  python cloth.py "$action" "output/data/$action"
  python render.py "output/data/$action" "output/view/$action.mp4"
  python render.py "output/data/$action" "output/view/$action.jpg" --detail
done
python cloth.py drop --size 2.4 1.1 --weight linen --wind .3 --seed 2 --seconds 5 output/data/example
for mat in silk flax wool goat quilt; do
  python cloth.py drop --weight "$mat" "output/data/drop-$mat"
done
python report.py output/checks output/data/*
python pack.py output/view output/checks output/cloth-base-v1.zip
```
