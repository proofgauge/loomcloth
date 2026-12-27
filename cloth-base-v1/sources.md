# 生地の数値と出典

布はそれぞれ裁ち方・つり方を決めた手続き的なモデル。単位は m、kg、s。下の A〜C は既存研究の試料で、歴史上の織物を測ったものではない。実測と見立てを分けて記した。リンク先に試料・著者・ライセンスの原記録がある。

|記号|参照した研究と場所|使用条件と扱い|
|---|---|---|
|A|[Data-Driven Elastic Models for Cloth, ACM TOG 30(4), 71](https://doi.org/10.1145/1964921.1964966) の表1、図14と、同研究の補足資料 Estimated Material Parameters の 0°、b0 列|ACM 著作権表示あり。研究の数値を参照し、図14の実物写真とたわみを目視で比較。論文、図、写真、試料別データファイルの転載や配布はしていない|
|B|[Fabric Tactile Prediction Method Based on Spider Diagram](https://doi.org/10.3390/s25103187) の表1、引張試験の式3と曲げ試験の定義|[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。集計値を選択し、素材間の比や等価なばね係数に換算|
|C|[Effect of Weave and Weft Type on Mechanical and Comfort Properties of Hemp-Linen Fabrics](https://doi.org/10.3390/ma17071650) の表1、表2 の FLAX PLAIN|[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。平織の亜麻の面密度を換算。厚さの実測 0.51 mm は比較用|

## fabric.py の換算

面密度は kg/m²、曲げはモデル上の係数を 10⁻⁶ N m 単位で表示。引張には B の 20 N での K を数値の基準とし、一辺 1 m の試片を想定した実効係数として使う。材質固有のヤング率、破断伸び、曲げの実測値を意味しない。絹と毛の B は曲げやすさを表すので剛性の比には逆数を使った。織り密度、異方性、湿度や縫い合わせで値は変わる。

|設定|面密度|曲げ|引張の係数|選び方と推定|
|---|---:|---:|---:|---|
|silk 絹|0.113|14.293814|3149.61|K は B の silk。質量と曲げは A の軽いドレス地 Tango Red Jet Set を代用|
|linen 薄い亜麻|0.128|51.713814|7272.73|A のテーブル用 White Dots on Black を代用。K は B の cotton で近似|
|flax 厚い亜麻|0.1997|125.409805|12121.2|面密度は C の 199.7 g/m²。曲げは A の Royal target、K は B の canvas を代用|
|wool 羊毛|0.324|14.293814 × 105.94 / 7.63|4784.69|B の wool の K、silk と wool の曲げやすさの比。面密度は A の厚地 11oz Black Denim に合わせた仮定|
|goat 山羊毛|0.648|wool の2倍|9569.38|重い天幕用の近似。実物と対応する三つの測定値がそろわず、独立した毛織りを二層にした場合として合算|
|quilt 綿の掛け布|0.552|2 × 46.237591|14545.46|A の Ivory Rib Knit の 0.276 kg/m² と曲げ、B の cotton の K を二枚分にした。中綿と表地の合成を近似|

A のドレス地とテーブル用の試料はポリエステル。亜麻と絹で重さと初期の曲げを合わせるための比較対象にした。実際の歴史資料の材質だという主張はしない。画面での厚さ 0.33、0.49、0.67、1.65、3.4、22 mm はこの順に選んだ演出値。折り縁の厚みは weave.py で加算する。色、糸の間隔、擦れ、しわ、風の速さ、縫い代と小物の寸法も設計値。

落下は重力加速度 9.81 m/s² と面密度による速度抵抗を用いる。曲げの値からひだの鋭さを決める。風は fabric.modes で角振動数の二乗に gk + Bk⁴/面密度を使い、減衰を入れた4成分を 1/240 秒刻みで解く。k と減衰率は画面用に調整した。自重で下がる量は平均荷重を K で割った小変形の近似。台での折り返しや巻き取り、寝台のめくれは曲線の接線方向を積分した。自由形状の布を任意の物体に衝突させて解く汎用シミュレーターではない。

## 形と描画

|入手先|扱い|
|---|---|
|[loomcloth の幕](https://github.com/proofgauge/loomcloth/tree/5ec57d70f0ad11c0d49cab61b85556596248421a)、MIT|表裏を別々に作り縁を閉じる方法、素材座標での織りとほつれ、時間を通じて同じ位置に糸を生やす方法を引き継ぎ、寸法と形を作り直した。既存の動画や保存頂点は流用していない|
|[morphstage の三角形検査と描画](https://github.com/proofgauge/morphstage/tree/24ceb7374f07c72cd2e821e694d6f3d5b89c82cc/soldier-1c-v1)、MIT|部品ごとの交差検査と CPU 描画を移植。織り、糸、縫いしろ、光と背景を作り直した|
|[Motion Base v1](https://github.com/proofgauge/morphstage/tree/04c5d26de57578b9077f57c6d362dd9416c1d42d)、MIT|幕を通る walk と布を運ぶ load の全身をコードで生成。[歩行と関節角度の出典・換算](https://github.com/proofgauge/morphstage/blob/04c5d26de57578b9077f57c6d362dd9416c1d42d/SOURCES.md) を継承。外部の動作記録は使わない|
|[GNM Body 4.0](https://huggingface.co/google/gnm-v4)、Apache 2.0|上記の2場面のために指定した人体モデル。検査済みの歩行姿勢を読み込み、表示の服と色を付けた。重みは同梱しない。[告知](NOTICE.md) と [ライセンス](Apache-2.0.txt) を参照|
|そのほか|布、ひも、台、寝具、支柱、手、照明、材質、糸、地面はこのディレクトリのコードから生成。外部の画像や生成画像、録音、有料素材を使わない|
